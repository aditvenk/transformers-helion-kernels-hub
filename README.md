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

Mac Studio, M4 Max (40-core GPU), torch 2.15, transformers 5.26, kernels 0.19; batch 1; one process
per row, each after a warm-up (compiles, and any autotuning, happen there). **decode**: ms per generated
token (greedy, 64 tokens, chat prompt); **verify T**: one forward of T new tokens over a 1024-token
cache (speculative decoding's verify step; T = 1 is a decode step at depth 1024); **prefill**: tokens/s.
Every cell is a speedup over **stock transformers** on the same checkpoint (above 1 = faster):
transformers' packed GGUF path with llama.cpp's Metal kernels from the Hub (Llama and Gemma 3 kept
packed by `gguf_archs.register()`), or its Metal affine path (`MetalConfig`) with MLX's kernels from
the Hub. llama.cpp (`llama-bench`, same GGUF file) and mlx-lm (same checkpoint) are shown on the
same scale for reference.

"Default configs" is what a new model gets with `HELION_HUB_AUTOTUNE_EFFORT=none`: the shipped
tables were tuned on Qwen3.5-27B, whose shapes none of these models share, so every kernel ran its
default config.

**Llama 3.1 8B Instruct, GGUF Q4_K_M** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|
| Helion, default configs | 1.07x | 1.22x | 1.64x | 1.76x | 3.72x | 5.73x | 1.20x | 1.01x |
| llama.cpp | 1.12x | 1.52x | 1.68x | 1.68x | 3.83x | 6.07x | 1.26x | 1.14x |

**Llama 3.1 8B Instruct, mlx 4-bit** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|
| Helion, default configs | 1.28x | 1.53x | 1.92x | 2.33x | 3.97x | 2.27x | 1.26x | 1.26x |
| mlx-lm | 1.36x | 1.74x | 2.32x | 2.85x | 4.55x | 2.33x | 1.13x | 1.14x |

**Gemma 3 12B it, GGUF Q4_K_M** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|
| Helion, default configs | 1.13x | 1.24x | 1.80x | 2.27x | 3.91x | 5.74x | 1.25x | 1.02x |
| llama.cpp | 1.27x | 1.73x | 1.39x | 2.49x | 3.97x | 5.95x | 1.35x | 1.19x |

**Muse Glimmer 30B, mlx 4-bit** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|
| Helion, default configs | 1.13x | 1.38x | 1.43x | 1.32x | 2.17x | 2.14x | 1.11x | 1.14x |
| mlx-lm | 1.11x | 1.39x | 1.48x | 1.53x | 2.51x | 2.30x | 1.08x | 1.03x |

Raw: decode and verify in ms, prefill in tokens/s.

| model | engine | decode | T=1 | T=2 | T=4 | T=8 | T=16 | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|---|
| Llama 3.1 8B Instruct, GGUF Q4_K_M | stock transformers | 12.9 | 18.7 | 28.7 | 43.6 | 79.3 | 185.1 | 717 | 769 |
| Llama 3.1 8B Instruct, GGUF Q4_K_M | Helion, default configs | 12.1 | 15.3 | 17.4 | 24.8 | 21.3 | 32.3 | 864 | 775 |
| Llama 3.1 8B Instruct, GGUF Q4_K_M | llama.cpp | 11.5 | 12.3 | 17.1 | 26.0 | 20.7 | 30.5 | 906 | 877 |
| Llama 3.1 8B Instruct, mlx 4-bit | stock transformers | 14.1 | 20.1 | 29.0 | 44.1 | 75.9 | 65.3 | 776 | 761 |
| Llama 3.1 8B Instruct, mlx 4-bit | Helion, default configs | 11.0 | 13.1 | 15.1 | 18.9 | 19.1 | 28.8 | 976 | 957 |
| Llama 3.1 8B Instruct, mlx 4-bit | mlx-lm | 10.3 | 11.5 | 12.5 | 15.5 | 16.7 | 28.0 | 874 | 864 |
| Gemma 3 12B it, GGUF Q4_K_M | stock transformers | 23.3 | 35.2 | 52.5 | 81.1 | 139.0 | 306.6 | 430 | 475 |
| Gemma 3 12B it, GGUF Q4_K_M | Helion, default configs | 20.6 | 28.2 | 29.1 | 35.7 | 35.6 | 53.4 | 539 | 483 |
| Gemma 3 12B it, GGUF Q4_K_M | llama.cpp | 18.3 | 20.4 | 37.7 | 32.6 | 35.0 | 51.5 | 580 | 566 |
| Muse Glimmer 30B, mlx 4-bit | stock transformers | 40.0 | 51.7 | 56.9 | 68.5 | 116.8 | 185.1 | 229 | 238 |
| Muse Glimmer 30B, mlx 4-bit | Helion, default configs | 35.4 | 37.6 | 39.9 | 52.0 | 53.8 | 86.4 | 255 | 272 |
| Muse Glimmer 30B, mlx 4-bit | mlx-lm | 35.9 | 37.1 | 38.5 | 44.8 | 46.5 | 80.5 | 247 | 246 |

Correctness (`bench/check_logits.py`: 1100-token prefill, past every sliding window, then 32
teacher-forced decode steps): Helion's top-1 matches the reference at every one of the 1132
positions for all four models. Against transformers' own dequantized float32 model, Helion's decode
logits are closer than the stock kernels' (KL 2.4e-6 vs 9.2e-5 for Llama 3.1 GGUF, 5e-11 vs 1.2e-5
max for Gemma 3; llama.cpp's Metal kernels dequantize slightly off). The mlx models are bfloat16,
compared against the stock kernels (KL ≤ 5e-5 mean).

Without `gguf_archs.register()` transformers 5.26 loads these GGUF files dequantized into a dense
float32 model: Llama 3.1 8B then decodes at 62.1 ms per token, 5.1x slower than with Helion's
kernels on the packed weights (12.1 ms).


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
