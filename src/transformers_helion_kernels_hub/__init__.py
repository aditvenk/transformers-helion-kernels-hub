"""Helion kernels for 🤗 transformers, packaged as Hugging Face Hub kernels.

    from transformers import AutoModelForCausalLM
    from transformers_helion_kernels_hub import helionize

    model = AutoModelForCausalLM.from_pretrained("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
                                                 gguf_file="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
                                                 device_map="mps")
    helionize(model)

Each kernel lives in ``kernels/<name>/`` as a Hub kernel repository does (``build.toml``,
``torch-ext/<package>/``, ``build/torch-metal/`` with ``metadata.json``).  ``helionize``
builds them, makes the model's covered classes kernelizable, and runs ``kernels.kernelize``
with a mapping that sends each one to its Helion layer (``kernels.LocalLayerRepository``; the
same mapping with ``kernels.LayerRepository`` loads them from the Hub once published), then
switches attention to the Helion kernel.  See ``helionize`` for the knobs and ``_runtime.py``
in any kernel for configs and runtime autotuning (``HELION_HUB_AUTOTUNE_EFFORT``).
"""

from __future__ import annotations

from pathlib import Path

import torch

from .build import KERNELS_DIR, build_kernel

__all__ = ["helionize", "helion_mapping", "load_kernel", "COVERED_NORMS", "cache"]

#: transformers norm classes -> the helion-rmsnorm layer with their exact semantics
COVERED_NORMS = {
    "LlamaRMSNorm": "RMSNorm",
    "MistralRMSNorm": "RMSNorm",
    "Qwen2RMSNorm": "RMSNorm",
    "Qwen3RMSNorm": "RMSNorm",
    "Gemma3RMSNorm": "RMSNormZeroCentered",
    "Qwen3_5RMSNorm": "RMSNormZeroCentered",
    "MuseGlimmerTextCenteredRMSNorm": "RMSNormZeroCentered",
    "MuseGlimmerRMSNorm": "RMSNormFloatWeight",
}
#: transformers gated-MLP classes (gate_proj, up_proj, down_proj, act_fn) -> GatedMLP
COVERED_MLPS = ("LlamaMLP", "MistralMLP", "Qwen2MLP", "Qwen3MLP", "Gemma3MLP", "Qwen3_5MLP", "MuseGlimmerTextMLP")
_loaded: dict = {}


def load_kernel(name: str):
    """A kernel of this repository as the ``kernels`` library loads it (built first)."""
    if name not in _loaded:
        from kernels import get_local_kernel

        _loaded[name] = get_local_kernel(build_kernel(name), trust_remote_code=True)
    return _loaded[name]


def _format(model) -> str:
    """``gguf`` (transformers' packed GGUF linears), ``metal`` (Metal affine linears) or
    ``dense``."""
    from transformers.integrations.gguf.utils import GgufLinear
    from transformers.integrations.metal_quantization import MetalLinear

    kinds = {type(m) for m in model.modules()}
    if GgufLinear in kinds:
        return "gguf"
    if MetalLinear in kinds:
        return "metal"
    return "dense"


#: transformers' hub layer names whose Helion layer class has another name: layer name -> (kernel, class)
NAMED_LAYERS = {"rotary_pos_emb": ("helion-rope", "RotaryPosEmb")}


def helion_mapping(layers: dict[str, str], device: str = "mps") -> dict:
    """``kernels`` layer mapping: layer name -> the kernel repository holding it (the layer's class
    of the same name, or ``NAMED_LAYERS``' class)."""
    from kernels import LocalLayerRepository, Mode

    def repo(layer: str, kernel: str):
        cls = NAMED_LAYERS[layer][1] if layer in NAMED_LAYERS else layer
        return LocalLayerRepository(repo_path=build_kernel(kernel), layer_name=cls)

    return {layer: {device: {Mode.INFERENCE: repo(layer, kernel)}} for layer, kernel in layers.items()}


def add_pipeline_flush(model, every: int = 4) -> None:
    """Record an MPS event after every ``every``-th decoder layer.  Recording commits the queued
    command buffer, so the GPU starts on a forward's first layers while Python still issues the
    rest; without it a forward followed by a host sync (a verify step, a sampled token) waits for
    its whole CPU issue time before the GPU starts."""
    import torch

    for name in ("model.layers", "model.language_model.layers", "language_model.model.layers"):
        obj = model
        try:
            for part in name.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        event = torch.mps.Event()

        def hook(module, args, output):
            event.record()

        for i, layer in enumerate(obj):
            if i % every == every - 1:
                layer.register_forward_hook(hook)
        return


def _kv_dtype(value, kv) -> torch.dtype | None:
    """``helionize``'s ``kv_cache_dtype`` as the storage dtype for a float32 model (None: float32)."""
    if isinstance(value, str):
        if value == "auto":
            return kv.default_dtype()
        if value not in kv.DTYPES:
            raise ValueError(f"kv_cache_dtype={value!r}: expected 'auto' or one of {sorted(kv.DTYPES)}")
        return kv.DTYPES[value]
    return None if value in (None, torch.float32) else value


def helionize(model, *, linears: bool = True, mlp: bool = True, norms: bool = True, attention: bool = True,
              rope: bool = True, gated_delta_net: bool = True, split: bool = True, keep_ggml: bool | None = None,
              flush_every: int = 4, inplace_cache: bool = True, kv_cache_dtype: str | torch.dtype | None = "auto",
              last_layer: bool = True, device: str = "mps"):
    """Kernelize ``model`` with Helion's layers and attention, in place; returns the model.

    - ``linears``: transformers' packed GGUF linears (``GgufLinear``: Q4_K, Q5_K, Q6_K) or Metal
      affine ones (``MetalLinear``: mlx-lm's 4-bit format).  ``split`` repacks the K-quant
      weights into the split layout first (exact; the faster kernels).
    - ``mlp``: gated MLPs with quantized projections (gate and up in one launch, one activation
      kernel).
    - ``norms``: the RMSNorm classes in ``COVERED_NORMS``.
    - ``attention``: ``attn_implementation="helion"`` (GQA, causal, sliding windows).
    - ``rope``: transformers' ``apply_rotary_pos_emb`` (the ``rotary_pos_emb`` hub layer: Llama, Mistral,
      Qwen2/3, Gemma 3 and most models since) on helion-rope's kernel: queries and keys in one launch, each
      element rotated in float32 and rounded once.
    - ``gated_delta_net``: Qwen3.5's linear-attention layers.
    - ``keep_ggml``: a GGUF model's other layers keep transformers' ggml kernels (default: yes;
      kernelize would otherwise reset them to the model's PyTorch code).
    - ``flush_every``: commit the GPU's queue every N decoder layers (0: never).
    - ``inplace_cache``: ``DynamicCache`` keeps full and sliding-window layers in buffers that grow in place
      (helion-attention's ``kv_cache.install``, process-wide) instead of concatenating, which copies the whole
      cache every forward.  Logits are bitwise unchanged.
    - ``kv_cache_dtype``: with Helion's attention and the in-place cache, the dtype a float32 model's cache
      stores keys and values in: ``"float16"`` (half the bytes attention reads, as llama.cpp's default cache;
      keys and values are rounded once, when written), ``"float32"`` (as computed), or ``"auto"`` (the
      default): ``HELION_HUB_KV_CACHE_DTYPE``, float16 unless it says float32.  For this model only; models
      that compute in bfloat16 or float16 keep their dtype.
    - ``last_layer``: a forward with ``logits_to_keep=k`` (a positive int: generate's prefill) runs the last
      decoder layer's residual add, post-attention norm and MLP on the last k positions only, as llama.cpp
      skips the last layer's FFN for positions without output (``last_layer``; Llama, Mistral, Qwen2/3 layers).
      The KV cache and the kept logits are the full forward's (up to the kernels a k-row MLP takes); the
      model's last hidden state then holds the kept positions only.
    """
    from kernels import Mode, kernelize, replace_kernel_forward_from_hub, use_kernel_mapping

    fmt = _format(model)
    layers: dict[str, str] = {}
    linear_kernel = {"gguf": "helion-gguf-linear", "metal": "helion-mlx-linear"}.get(fmt)
    classes = {type(m) for m in model.modules()}
    by_name = {cls.__name__: cls for cls in classes}

    if linears and fmt == "gguf":
        from transformers.integrations.gguf.utils import GgufLinear

        if split:
            load_kernel("helion-gguf-linear").repack_weights(model)
        replace_kernel_forward_from_hub(GgufLinear, "GgufLinear")
        layers["GgufLinear"] = "helion-gguf-linear"
    elif linears and fmt == "metal":
        from transformers.integrations.metal_quantization import MetalLinear

        replace_kernel_forward_from_hub(MetalLinear, "MetalLinear")
        layers["MetalLinear"] = "helion-mlx-linear"
    if mlp and linear_kernel is not None:
        for name in COVERED_MLPS:
            if name in by_name:
                replace_kernel_forward_from_hub(by_name[name], "GatedMLP")
                layers["GatedMLP"] = linear_kernel
    if norms:
        for name, layer in COVERED_NORMS.items():
            if name in by_name:
                replace_kernel_forward_from_hub(by_name[name], layer)
                layers[layer] = "helion-rmsnorm"
    if rope:
        layers["rotary_pos_emb"] = "helion-rope"
    if gated_delta_net and "Qwen3_5GatedDeltaNet" in by_name:
        replace_kernel_forward_from_hub(by_name["Qwen3_5GatedDeltaNet"], "Qwen3_5GatedDeltaNet")
        layers["Qwen3_5GatedDeltaNet"] = "helion-gated-delta-net"
        if linear_kernel is not None:
            mod = load_kernel(linear_kernel)
            fused = mod.gdn_input if fmt == "gguf" else mod.affine_gdn_input
            for m in model.modules():
                if type(m).__name__ == "Qwen3_5GatedDeltaNet":
                    m.helion_fused_input = fused

    if keep_ggml is None:
        keep_ggml = fmt == "gguf"
    mapping = {}
    if keep_ggml:
        from transformers.integrations.gguf.kernels import get_ggml_layer_mapping

        mapping.update(get_ggml_layer_mapping())
    mapping.update(helion_mapping(layers, device))
    with use_kernel_mapping(mapping, inherit_mapping=False):
        kernelize(model, mode=Mode.INFERENCE, device=device)
    if attention:
        load_kernel("helion-attention").register("helion")
        model.set_attn_implementation("helion")
    if flush_every:
        add_pipeline_flush(model, flush_every)
    if inplace_cache:
        kv = load_kernel("helion-attention").kv_cache
        kv.install()
        kv.store_as(model, _kv_dtype(kv_cache_dtype, kv) if attention else None)
    if last_layer:
        from . import last_layer as last

        if last.install(model):
            layers["last_layer"] = "kept positions only"
    model._helion_layers = dict(layers)
    return model
