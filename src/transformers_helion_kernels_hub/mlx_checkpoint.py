"""Load an mlx-lm / mlx-vlm 4-bit checkpoint (``mlx-community/<model>-4bit``) into transformers'
Metal affine quantization (``MetalConfig``): the model's linears become transformers' own
``MetalLinear`` modules holding the checkpoint's packed weights, scales and biases as they are.

transformers cannot load these checkpoints itself: their ``quantization_config`` has no
``quant_method``, the tensors carry mlx's names (``language_model.model.*``, ``*.biases``), and
mlx converts some weights on the way in.  ``load_mlx`` undoes that, for:

- Llama (``model_type: llama``): names as transformers', ``.biases`` -> ``.qbiases``;
- Muse Glimmer (``model_type: muse_glimmer``, text only): ``language_model.model.X`` ->
  ``model.X``, ``language_model.lm_head`` -> ``lm_head``; the vision tower is skipped.  The model
  is ``MuseGlimmerTextForCausalLM`` below (the multimodal model's text path: its decoder, LM head
  and logit softcap);
- Qwen3.5 (``model_type: qwen3_5``): as Muse Glimmer, plus its zero-centered norms (mlx stores
  ``1 + w``) and conv weight layout.

The token embedding, quantized like the linears, is dequantized to the model's dtype
(transformers' Metal quantization converts linears only).  The model's dtype is by default the
one the checkpoint stores its scales in, which mlx-lm computes in (float16 for the
mlx-community checkpoints, whatever their config.json says).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import torch
import torch.nn as nn


def resolve(repo_or_path: str) -> Path:
    path = Path(repo_or_path)
    if path.exists():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_or_path, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"]))


def dequantize(w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """mlx's 4-bit affine weights (uint32 words of 8 codes, low bits first) to ``dtype``."""
    words = w.view(torch.int32) if w.dtype != torch.int32 else w
    shifts = torch.arange(0, 32, 4, device=w.device, dtype=torch.int32)
    codes = (words.unsqueeze(-1) >> shifts) & 15
    codes = codes.reshape(w.shape[0], -1).to(torch.float32)
    group = codes.shape[1] // scales.shape[1]
    out = codes.view(w.shape[0], -1, group) * scales.float()[:, :, None] + biases.float()[:, :, None]
    return out.reshape(w.shape[0], -1).to(dtype)


def _muse_glimmer_causal_lm():
    from transformers import GenerationMixin
    from transformers.modeling_outputs import CausalLMOutputWithPast
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerPreTrainedModel, MuseGlimmerTextModel

    class MuseGlimmerTextForCausalLM(MuseGlimmerPreTrainedModel, GenerationMixin):
        """Muse Glimmer's text path: ``MuseGlimmerForConditionalGeneration`` without the vision
        tower (decoder, LM head, ``T * tanh(logits * output_multiplier / T)``)."""

        config_class = MuseGlimmerTextConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = MuseGlimmerTextModel(config)
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            self.post_init()

        def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                    use_cache=None, logits_to_keep=0, past_key_values=None, **kwargs):
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                 cache=cache if cache is not None else past_key_values, inputs_embeds=inputs_embeds,
                                 use_cache=use_cache, **kwargs)
            hidden = outputs.last_hidden_state
            if isinstance(logits_to_keep, int) and logits_to_keep > 0:
                hidden = hidden[:, -logits_to_keep:, :]
            logits = self.lm_head(hidden)
            cap = self.config.final_logit_softcapping
            logits = torch.tanh(logits * (self.config.output_multiplier / cap)) * cap
            return CausalLMOutputWithPast(logits=logits, cache=getattr(outputs, "cache", None))

    return MuseGlimmerTextForCausalLM, MuseGlimmerTextConfig


def _build(model_type: str, text: dict, dtype: torch.dtype):
    if model_type == "llama":
        from transformers import LlamaConfig, LlamaForCausalLM

        return LlamaForCausalLM, LlamaConfig(**text)
    if model_type == "muse_glimmer":
        cls, cfg = _muse_glimmer_causal_lm()
        return cls, cfg(**text)
    if model_type == "qwen3_5":
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

        return Qwen3_5ForCausalLM, Qwen3_5TextConfig(**text)
    raise NotImplementedError(f"mlx checkpoint of model_type {model_type!r}")


_QWEN35_OFFSET_NORMS = (".input_layernorm.weight", ".post_attention_layernorm.weight", "model.norm.weight",
                        ".q_norm.weight", ".k_norm.weight")


def _hf_name(key: str) -> str | None:
    if key.startswith(("vision_tower.", "vision_adapter.", "vision_projection.", "model.visual.", "multi_modal")):
        return None
    if key.startswith("language_model.model."):
        key = "model." + key.removeprefix("language_model.model.")
    elif key.startswith("language_model."):
        key = key.removeprefix("language_model.")
    if key.endswith(".biases"):
        key = key.removesuffix(".biases") + ".qbiases"
    return key


def stored_dtype(path: Path) -> torch.dtype:
    """The dtype an mlx checkpoint stores its quantization scales in: the dtype mlx-lm computes it in."""
    shard = min(path.glob("*.safetensors"))
    with shard.open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    kind = next(v["dtype"] for k, v in header.items() if k.endswith(".scales"))
    return {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}[kind]


def load_mlx(repo_or_path: str, device: str = "mps", dtype: torch.dtype | None = None):
    """A transformers causal LM with ``MetalLinear`` linears from an mlx 4-bit checkpoint, in ``dtype``
    (by default ``stored_dtype``: what mlx-lm computes in).  Returns ``(model, path)``."""
    from safetensors import safe_open
    from transformers import GenerationConfig
    from transformers.integrations.metal_quantization import replace_with_metal_linear
    from transformers.utils.quantization_config import MetalConfig

    path = resolve(repo_or_path)
    dtype = dtype or stored_dtype(path)
    raw = json.loads((path / "config.json").read_text())
    model_type = raw.get("model_type")
    text = dict(raw.get("text_config", raw))
    quant = raw.get("quantization") or raw.get("quantization_config")
    if not quant or quant.get("mode", "affine") != "affine":
        raise ValueError(f"{path}: not an mlx affine-quantized checkpoint ({quant})")
    for key in ("dtype", "torch_dtype", "model_type", "quantization", "quantization_config", "architectures",
                "transformers_version"):
        text.pop(key, None)
    cls, config = _build(model_type, text, dtype)
    config.dtype = dtype
    qc = MetalConfig(bits=quant["bits"], group_size=quant["group_size"], modules_to_not_convert=[])
    config.quantization_config = qc.to_dict()
    with torch.device("meta"):
        model = cls(config)
        replace_with_metal_linear(model, modules_to_not_convert=[], quantization_config=qc, pre_quantized=True)

    state: dict[str, torch.Tensor] = {}
    embed: dict[str, torch.Tensor] = {}
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(str(file), framework="pt", device="cpu") as f:
            for key in f.keys():
                name = _hf_name(key)
                if name is None:
                    continue
                t = f.get_tensor(key)
                if name.startswith("model.embed_tokens."):
                    embed[name.rsplit(".", 1)[1]] = t.to(device)
                    continue
                if model_type == "qwen3_5":
                    if name.endswith(_QWEN35_OFFSET_NORMS):
                        t = t.to(torch.float32) - 1.0
                    elif name.endswith("conv1d.weight") and t.dim() == 3 and t.shape[-1] == 1:
                        t = t.transpose(1, 2).contiguous()
                state[name] = t.to(device)
    if embed:
        if "qbiases" in embed:
            weight = dequantize(embed["weight"], embed["scales"], embed["qbiases"], dtype)
        else:
            weight = embed["weight"].to(dtype)
        state["model.embed_tokens.weight"] = weight

    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if unexpected:
        raise ValueError(f"unexpected tensors: {unexpected[:8]} ({len(unexpected)})")
    if missing:
        raise ValueError(f"missing tensors: {missing[:8]} ({len(missing)})")
    # non-persistent buffers (rotary frequencies) are still on the meta device: rebuild them
    for name, mod in list(model.named_modules()):
        if any(b.is_meta for b in mod.buffers(recurse=False)):
            parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
            with torch.device(device):
                setattr(parent, name.rsplit(".", 1)[-1], type(mod)(config))
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if left:
        raise ValueError(f"tensors left on the meta device: {left[:8]}")
    model.requires_grad_(False)
    model.config._attn_implementation = "sdpa"
    try:
        model.generation_config = GenerationConfig.from_pretrained(path)
    except Exception:  # noqa: BLE001 - a checkpoint without one keeps the default
        pass
    model.eval()
    return model, path
