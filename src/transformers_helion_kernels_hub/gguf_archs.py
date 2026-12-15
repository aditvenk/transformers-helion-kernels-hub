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

A GGUF file of a model with scaled RoPE frequencies (Llama 3.1's llama3 scaling) stores the
scaling as per-frequency divisors, the ``rope_freqs.weight`` tensor, and no scaling parameters;
transformers loads such a file with plain RoPE and drops the tensor.  ``apply_rope_freqs``
divides the model's RoPE frequencies by it, as llama.cpp does.  Linear RoPE scaling stated in
the file's metadata (Gemma 3's global layers: factor 8) transformers also loads as plain RoPE;
``apply_rope_scaling`` applies it to the layers llama.cpp scales.  ``complete`` runs all three
fixes on a model loaded from a GGUF file.

The mapping mirrors transformers' legacy (dequantizing) loader for these architectures
(``LlamaTensorProcessor``, ``Gemma2TensorProcessor``), so the loaded model computes the same
function, with its linears packed.

transformers keeps the weights packed only when it can load ggml's GGUF kernel from the Hub
(``ggml-org/ggml-quantization``), which is built per torch release; under a torch without a build
(a release candidate, say) it dequantizes the whole model at load.  ``register()`` then gives
transformers ``TorchGgufKernel``: the same interface in PyTorch ops (transformers' own unpacking),
reporting the quant types the published Metal builds do, so the same tensors stay packed.
Helion's layers compute the packed linears; the stand-in only serves what the stock kernel would
outside them: unpacking at load, the packed embedding's rows (on MPS, Helion's row kernels for
Q4_K and Q6_K: one launch per lookup where transformers' unpacking takes dozens of ops), and quant
types without a Helion kernel.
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
        self._rows = None
        self.gemv_types = METAL_GEMV_TYPES & frozenset(dequant.GGML_BLOCK)

    def supports(self, ggml_type: int) -> bool:
        return ggml_type in self.gemv_types

    def dequantize(self, blocks: torch.Tensor, ggml_type: int, rows: int, cols: int, dtype: torch.dtype):
        return self._dequant(blocks, ggml_type, dtype).reshape(rows, cols)

    def get_rows(self, blocks: torch.Tensor, indices: torch.Tensor, ggml_type: int, cols: int, dtype: torch.dtype):
        if self._rows is None:
            from . import load_kernel

            self._rows = load_kernel("helion-gguf-linear").gguf_rows
        rows = self._rows(blocks, indices, ggml_type)
        if rows is not None:
            return rows.to(dtype)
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


def apply_rope_freqs(model, gguf_path: str) -> bool:
    """Divide the inverse frequencies of the model's rotary embeddings by the GGUF file's
    ``rope_freqs.weight`` (the per-frequency factors llama.cpp divides its RoPE angles by: Llama
    3.1's llama3 scaling), when the file has it.  Returns whether it did."""
    import numpy as np
    from gguf import GGUFReader

    tensor = next((t for t in GGUFReader(gguf_path).tensors if t.name == "rope_freqs.weight"), None)
    if tensor is None:
        return False
    factors = torch.from_numpy(np.array(tensor.data, dtype=np.float32)).reshape(-1)
    rotary = [m for m in model.modules() if isinstance(getattr(m, "inv_freq", None), torch.Tensor)]
    if not rotary:
        raise ValueError(f"{gguf_path} has rope_freqs.weight but the model has no rotary embedding")
    for m in rotary:
        if m.inv_freq.shape != factors.shape:
            raise ValueError(f"rope_freqs.weight {tuple(factors.shape)} does not match inv_freq "
                             f"{tuple(m.inv_freq.shape)} of {type(m).__name__}")
        scaled = m.inv_freq / factors.to(m.inv_freq.device, m.inv_freq.dtype)
        m.inv_freq = scaled
        if isinstance(getattr(m, "original_inv_freq", None), torch.Tensor):
            m.original_inv_freq = scaled.clone()
    return True


def apply_rope_scaling(model, gguf_path: str) -> bool:
    """Apply the linear RoPE scaling the GGUF file's metadata states (``<arch>.rope.scaling.type``
    ``linear``, ``<arch>.rope.scaling.factor``), which transformers 5.27 drops from Gemma 3's
    global layers, to the layers llama.cpp scales: the global (``full_attention``) layers of a
    model whose rotary embedding is per layer type, else every layer.  The inverse frequencies are
    divided by the factor, as transformers' "linear" RoPE computes them, and the config states the
    scaling.  Nothing changes when the file states none, or when transformers built the layers
    with a scaling of their own.  Returns whether it applied the scaling."""
    from gguf import GGUFReader

    fields = GGUFReader(gguf_path).fields

    def value(name: str):
        f = fields.get(name)
        if f is None:
            return None
        part = f.parts[f.data[0]]
        return part.tobytes().decode() if part.dtype == "uint8" else part.tolist()[0]

    arch = value("general.architecture")
    kind, factor = value(f"{arch}.rope.scaling.type"), value(f"{arch}.rope.scaling.factor")
    if kind != "linear" or not factor or factor == 1.0:
        return False
    params = model.config.get_text_config().rope_parameters
    layered = isinstance(params.get("full_attention"), dict)
    scaled = params["full_attention"] if layered else params
    if scaled.get("rope_type", "default") != "default":
        return False
    name = "full_attention_inv_freq" if layered else "inv_freq"
    rotary = [m for m in model.modules() if isinstance(getattr(m, name, None), torch.Tensor)]
    if not rotary:
        raise ValueError(f"{gguf_path} states linear RoPE scaling but the model has no {name}")
    for m in rotary:
        setattr(m, name, getattr(m, name) / factor)
        original = name.replace("inv_freq", "original_inv_freq")
        if isinstance(getattr(m, original, None), torch.Tensor):
            setattr(m, original, getattr(m, name).clone())
    scaled.update(rope_type="linear", factor=float(factor))
    return True


def complete(model, gguf_path: str) -> dict[str, bool]:
    """What transformers' GGUF loading leaves out, as llama.cpp computes it, on a model loaded from
    ``gguf_path``: ``apply_rope_freqs``, ``apply_rope_scaling`` and ``pack_tied_lm_head``.  Returns
    which of them changed the model."""
    return {
        "rope_freqs": apply_rope_freqs(model, gguf_path),
        "rope_scaling": apply_rope_scaling(model, gguf_path),
        "tied_lm_head": pack_tied_lm_head(model, gguf_path),
    }

