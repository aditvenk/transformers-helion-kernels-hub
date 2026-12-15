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

transformers keeps the weights packed only when it can load ggml's GGUF kernel from the Hub
(``ggml-org/ggml-quantization``), which is built per torch release; under a torch without a build
(a release candidate, say) it dequantizes the whole model at load.  ``register()`` then gives
transformers ``TorchGgufKernel``: the same interface in PyTorch ops (transformers' own unpacking),
reporting the quant types the published Metal builds do, so the same tensors stay packed.
Helion's layers compute the packed linears; the stand-in only serves what the stock kernel would
outside them: unpacking at load, the packed embedding's rows, and quant types without a Helion
kernel.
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


# The ggml types the published Metal builds of ggml-org/ggml-quantization report from
# ``gemv_types()`` (torch 2.15 build): the types transformers keeps packed.
METAL_GEMV_TYPES = frozenset({2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39})


class TorchGgufKernel:
    """transformers' GGUF kernel interface (``integrations.gguf.kernels.GgufKernel``) in PyTorch
    ops, for a torch that ggml-org/ggml-quantization publishes no build for."""

    def __init__(self) -> None:
        from transformers.integrations.gguf import dequant

        self._dequant = dequant.dequantize
        self.gemv_types = METAL_GEMV_TYPES & frozenset(dequant.GGML_BLOCK)

    def supports(self, ggml_type: int) -> bool:
        return ggml_type in self.gemv_types

    def dequantize(self, blocks: torch.Tensor, ggml_type: int, rows: int, cols: int, dtype: torch.dtype):
        return self._dequant(blocks, ggml_type, dtype).reshape(rows, cols)

    def get_rows(self, blocks: torch.Tensor, indices: torch.Tensor, ggml_type: int, cols: int, dtype: torch.dtype):
        return self._dequant(blocks.index_select(0, indices), ggml_type, dtype).reshape(-1, cols)

    def mul_mat_vec(self, blocks: torch.Tensor, x: torch.Tensor, ggml_type: int, out_features: int):
        w = self.dequantize(blocks, ggml_type, out_features, x.shape[1], torch.float32)
        return x.float() @ w.T

    def mul_mat_id(self, blocks, x, ids, ggml_type, out_features):
        raise NotImplementedError("routed experts need ggml-org/ggml-quantization's mul_mat_id")


def register() -> bool:
    """Add the builders to transformers' packed-GGUF architectures (idempotent), and give
    transformers ``TorchGgufKernel`` when no ggml-quantization build serves this torch.
    Returns whether the stand-in is in use."""
    from transformers.integrations.gguf import gguf_conversion_mapping as gcm
    from transformers.integrations.gguf import kernels

    for arch, builder in _builders().items():
        gcm.GGUF_ARCHS.setdefault(arch, builder)
    if kernels.get_gguf_kernel() is False:
        kernels._gguf_kernel = TorchGgufKernel()
    return isinstance(kernels._gguf_kernel, TorchGgufKernel)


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
