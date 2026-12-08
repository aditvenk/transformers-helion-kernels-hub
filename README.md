# transformers-helion-kernels-hub

[Helion](https://github.com/pytorch/helion) kernels for 🤗 transformers on Apple GPUs, packaged the
way [Hugging Face Hub kernels](https://huggingface.co/docs/kernels) are: one kernel repository per
layer family, loaded by the [`kernels`](https://github.com/huggingface/kernels) library's layer
mapping, plus `helionize(model)`, which swaps them into a model in one call.

```python
from transformers import AutoModelForCausalLM
from transformers_helion_kernels_hub import gguf_archs, helionize

gguf_archs.register()   # keep Llama / Gemma 3 GGUF weights packed (transformers 5.26: Qwen3.5, LFM2 only)
model = AutoModelForCausalLM.from_pretrained("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
                                             gguf_file="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
                                             device_map="mps")
helionize(model)        # quantized linears, gated MLP, RMSNorm, attention -> Helion
```

mlx 4-bit checkpoints (transformers' `MetalConfig`) work the same way:

```python
from transformers_helion_kernels_hub.mlx_checkpoint import load_mlx

model, path = load_mlx("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit")   # or Muse-Glimmer-30B-4bit
helionize(model)
```

## Kernels

Each directory under `kernels/` is a Hub kernel repository, laid out as kernel-builder lays out a
noarch (Python-only) kernel: `build.toml`, `torch-ext/<package>/`, `tests/`, a model card
(`README.md`), and, once built, `build/torch-metal/` with the package and a `metadata.json`
(name, id, version, license, `python-depends = ["helion"]`, backend, file digests). The
`kernels` library loads a built directory as it loads a Hub download
(`kernels.get_local_kernel`, `kernels.LocalLayerRepository`); `scripts/upload_to_hub.py` pushes
`build/` and the model card to `<org>/<kernel>` on the Hub, after which
`kernels.LayerRepository("<org>/<kernel>", layer_name=...)` loads it from there.
Helion compiles the Metal kernels at run time, so one noarch variant serves every Torch version.

| kernel | layers / functions | covers |
|---|---|---|
| `helion-gguf-linear` | `GgufLinear`, `GatedMLP` | transformers' packed GGUF linears (Q4_K, Q5_K, Q6_K) at every row count: one-row and two-row GEMV, matrix-unit tiles above; gate+up in one launch |
| `helion-mlx-linear` | `MetalLinear`, `GatedMLP` | transformers' Metal affine 4-bit linears (mlx-lm's format, group 32/64/128) |
| `helion-attention` | `helion_attention_forward`, `register` | attention interface: GQA rows, causal, sliding windows, split-KV for decode/verify |
| `helion-rmsnorm` | `RMSNorm`, `RMSNormZeroCentered`, `RMSNormFloatWeight` | Llama-style, zero-centered (Gemma 3, Qwen3.5) and float32-weight norms, each matching its class to the rounding |
| `helion-gated-delta-net` | `Qwen3_5GatedDeltaNet` | Qwen3.5's linear-attention layers |

`helionize` maps model classes to these layers: `GgufLinear` / `MetalLinear`, the gated MLPs of
Llama, Mistral, Qwen2/3, Gemma 3, Qwen3.5 and Muse Glimmer (`GatedMLP`), their RMSNorms, and
`attn_implementation="helion"`. A layer or shape a kernel does not cover keeps transformers' own
path.

## Configs and runtime autotuning

Each kernel ships tuned configs per device (`torch-ext/<package>/configs/<device>.json`, e.g.
`apple-m4-max.json`), keyed by kernel and shape. For a shape without one:

| variable | effect |
|---|---|
| `HELION_HUB_AUTOTUNE_EFFORT=none` (default) | the kernel's default config |
| `HELION_HUB_AUTOTUNE_EFFORT=quick` / `full` | Helion's autotuner runs on the call's own arguments, at that effort, the first time the shape is seen; the pick is cached |
| `HELION_HUB_AUTOTUNE_BUDGET_SECONDS=N` | wall-clock cap per autotune |
| `HELION_HUB_CACHE` | where tuned configs are kept (default `~/.cache/helion-hub/<kernel>/<device>.json`) |
| `HELION_HUB_LOG=1` | log each autotune and its time |

Kernels that update a tensor in place (the Gated DeltaNet's states) are never tuned on live
arguments.

## Results

RESULTS_PLACEHOLDER

## Requirements

- torch 2.15 with MPS, transformers 5.26, kernels 0.19, `gguf` (GGUF models), safetensors.
- Helion with the Metal backend, including the fixes on
  [`aditvenk/metal-tfx-compiler-fixes`](https://github.com/pytorch/helion/tree/aditvenk/metal-tfx-compiler-fixes)
  (pytorch/helion).

## Layout

```
kernels/<kernel>/build.toml          kernel-builder style manifest (noarch, backends = ["metal"])
kernels/<kernel>/torch-ext/<pkg>/    the kernel package (layers, Helion kernels, configs/<device>.json)
kernels/<kernel>/tests/              pytest, on MPS
kernels/<kernel>/build/torch-metal/  built variant + metadata.json (python -m transformers_helion_kernels_hub.build)
common/                              modules shared by the kernels (_runtime.py: configs + autotuning, _act.py),
                                     copied into each package by scripts/sync_common.py
src/transformers_helion_kernels_hub/ helionize, build, gguf_archs (packed GGUF for Llama / Gemma 3),
                                     mlx_checkpoint (mlx 4-bit checkpoints into MetalConfig)
bench/                               run_model.py (one model x mode), check_logits.py, llama_cpp.py, mlx_lm_bench.py
```

Tests: `pytest kernels/` (needs an Apple GPU).
