"""Load GGUF checkpoints of more architectures through transformers' packed GGUF path.

transformers keeps a GGUF file's quantized weights packed (``GgufLinear``, the blocks as they
are in the file) only for the architectures in
``transformers.integrations.gguf.gguf_conversion_mapping.GGUF_ARCHS`` (Qwen3.5, Qwen3.5-MoE and
LFM2 in transformers 5.26); every other one is dequantized into a dense float model at load.
``register()`` adds builders for:

- ``llama`` (Llama 3.x): llama.cpp's names, and its permutation of the q and k rows (the rotary
  halves interleaved), undone as a row permutation, which is safe on packed rows;
- ``gemma3`` (Gemma 3 text): llama.cpp's names, and its norms stored as ``w + 1``.

A model whose LM head is tied to its token embedding (Gemma 3) gets the embedding dequantized
(an embedding is not a linear), and transformers ties the packed LM head to that dense weight;
``pack_tied_lm_head`` gives the LM head the file's blocks instead, as llama.cpp keeps it.

The mapping mirrors transformers' legacy (dequantizing) loader for these architectures
(``LlamaTensorProcessor``, ``Gemma2TensorProcessor``), so the loaded model computes the same
function, with its linears packed.
"""

from __future__ import annotations

import torch


def _builders():
    from transformers.core_model_loading import WeightConverter, WeightRenaming
    from transformers.integrations.gguf import gguf_conversion_mapping as gcm

    class ReversePermuteRows(gcm.PermuteRows):
        """Undo llama.cpp's q/k permutation: rows ``(head, half, i)`` were written as
        ``(head, i, half)``."""

        def __init__(self, n_head: int, rows: int):
            dim = rows // n_head // 2
            perm = torch.arange(rows, device="cpu").reshape(n_head, dim, 2).transpose(1, 2).reshape(-1)
            super().__init__(perm)

    def head_dim(tc) -> int:
        return getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads

    def llama(config):
        tc = config.get_text_config()
        nh, nkv, hd = tc.num_attention_heads, tc.num_key_value_heads, head_dim(tc)
        renamings = gcm.DENSE_DECODER_RENAMINGS + [
            WeightRenaming(r"\.attn_norm\.", ".input_layernorm."),
            WeightRenaming(r"\.ffn_norm\.", ".post_attention_layernorm."),
            WeightRenaming(r"^output_norm\.", "model.norm."),
        ]
        permutes = [
            WeightConverter(source_patterns="self_attn.q_proj.weight", target_patterns="self_attn.q_proj.weight",
                            operations=[ReversePermuteRows(nh, nh * hd)]),
            WeightConverter(source_patterns="self_attn.k_proj.weight", target_patterns="self_attn.k_proj.weight",
                            operations=[ReversePermuteRows(nkv, nkv * hd)]),
        ]
        return renamings + permutes

    def gemma3(config):
        offset = {
            r"^output_norm\.weight": "model.norm.weight",
            r"\.attn_norm\.weight": ".input_layernorm.weight",
            r"\.post_attention_norm\.weight": ".post_attention_layernorm.weight",
            r"\.ffn_norm\.weight": ".pre_feedforward_layernorm.weight",
            r"\.post_ffw_norm\.weight": ".post_feedforward_layernorm.weight",
            r"\.attn_q_norm\.weight": ".self_attn.q_norm.weight",
            r"\.attn_k_norm\.weight": ".self_attn.k_norm.weight",
        }
        norms = [WeightConverter(source_patterns=src, target_patterns=dst, operations=[gcm.SubtractOne()])
                 for src, dst in offset.items()]
        return list(gcm.DENSE_DECODER_RENAMINGS) + norms

    return {"llama": llama, "gemma3": gemma3}


def register() -> None:
    """Add the builders to transformers' packed-GGUF architectures (idempotent)."""
    from transformers.integrations.gguf import gguf_conversion_mapping as gcm

    for arch, builder in _builders().items():
        gcm.GGUF_ARCHS.setdefault(arch, builder)


def pack_tied_lm_head(model, gguf_path: str) -> bool:
    """When ``model.lm_head`` is a ``GgufLinear`` holding a tied dense weight, give it the token
    embedding's GGUF blocks (untied).  Returns whether it did."""
    import numpy as np
    from gguf import GGUFReader
    from transformers.integrations.gguf.utils import GgufLinear

    head = getattr(model, "lm_head", None)
    if not isinstance(head, GgufLinear) or head.weight.dtype == torch.uint8:
        return False
    tensor = next(t for t in GGUFReader(gguf_path).tensors if t.name == "token_embd.weight")
    blocks = torch.from_numpy(np.array(tensor.data)).view(torch.uint8).reshape(head.out_features, -1)
    head.weight = torch.nn.Parameter(blocks.to(head.weight.device), requires_grad=False)
    model.config.tie_word_embeddings = False
    if hasattr(model.config, "get_text_config"):
        model.config.get_text_config().tie_word_embeddings = False
    return True
