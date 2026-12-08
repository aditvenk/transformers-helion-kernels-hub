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

Mac Studio, M4 Max (40-core GPU, 128 GB), torch 2.15, transformers 5.26, kernels 0.19; batch 1. All rows of a
model come from one session (`bench/run_model.py`), each process after a warm-up. **decode**: ms per
generated token (greedy, 64 tokens, chat prompt); **verify T**: one forward of T new tokens over a
1024-token cache (speculative decoding's verify step); **prefill**: tokens/s. Every cell is a speedup over
**stock transformers** on the same checkpoint (above 1 = faster): transformers' packed GGUF path with
llama.cpp's Metal kernels from the Hub (Llama and Gemma 3 kept packed by `gguf_archs.register()`), or its
Metal affine path (`MetalConfig`) with MLX's kernels from the Hub. llama.cpp (`llama-bench`, same GGUF file)
and mlx-lm (same checkpoint) are on the same scale for reference.

- **kernel defaults**: `HELION_HUB_AUTOTUNE_EFFORT=none` with an empty config cache: what a new model got
  before its configs shipped (none of these shapes were in the tables, which were tuned on Qwen3.5-27B).
- **autotuned configs**: the configs runtime autotuning (`quick`) picked for these models. They now ship in
  `configs/apple-m4-max.json`.

**Llama 3.1 8B Instruct, GGUF Q4_K_M** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|
| Helion, kernel defaults | 1.07x | 1.20x | 1.33x | 1.92x | 3.53x | 5.72x | 1.21x | 1.00x |
| Helion, autotuned configs (quick) | 1.07x | 1.25x | 1.54x | 2.15x | 3.68x | 6.36x | 1.21x | 1.13x |
| llama.cpp | 1.16x | 1.55x | 1.61x | 2.07x | 3.77x | 6.19x | 1.27x | 1.14x |

**Llama 3.1 8B Instruct, mlx 4-bit** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|
| Helion, kernel defaults | 1.25x | 1.58x | 1.91x | 2.35x | 4.01x | 2.23x | 1.26x | 1.26x |
| Helion, autotuned configs (quick) | 1.28x | 1.53x | 1.89x | 2.46x | 4.23x | 2.36x | 1.29x | 1.29x |
| mlx-lm | 1.33x | 1.75x | 2.34x | 2.87x | 4.61x | 2.29x | 1.13x | 1.14x |

**Gemma 3 12B it, GGUF Q4_K_M** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|
| Helion, kernel defaults | 1.13x | 1.41x | 1.80x | 2.30x | 3.83x | 5.42x | 1.25x | 1.02x |
| Helion, autotuned configs (quick) | 1.14x | 1.39x | 1.82x | 2.29x | 3.96x | 5.56x | 1.27x | 1.16x |
| llama.cpp | 1.28x | 1.88x | 1.66x | 2.43x | 3.84x | 5.69x | 1.34x | 1.19x |

**Muse Glimmer 30B, mlx 4-bit** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|
| Helion, kernel defaults | 1.12x | 1.37x | 1.47x | 1.36x | 2.14x | 2.12x | 1.11x | 1.15x |
| Helion, autotuned configs (quick) | 1.16x | 1.43x | 1.48x | 1.43x | 2.19x | 2.21x | 1.13x | 1.18x |
| mlx-lm | 1.10x | 1.41x | 1.49x | 1.54x | 2.47x | 2.27x | 1.08x | 1.04x |

Raw: decode and verify in ms, prefill in tokens/s.

| model | engine | decode | T=1 | T=2 | T=4 | T=8 | T=16 | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|---|
| Llama 3.1 8B Instruct, GGUF Q4_K_M | stock transformers | 12.9 | 18.5 | 26.3 | 44.4 | 77.1 | 188.9 | 715 | 769 |
| Llama 3.1 8B Instruct, GGUF Q4_K_M | Helion, kernel defaults | 12.0 | 15.4 | 19.7 | 23.2 | 21.8 | 33.0 | 863 | 772 |
| Llama 3.1 8B Instruct, GGUF Q4_K_M | Helion, autotuned (quick) | 12.1 | 14.7 | 17.1 | 20.7 | 21.0 | 29.7 | 863 | 867 |
| Llama 3.1 8B Instruct, GGUF Q4_K_M | llama.cpp | 11.1 | 11.9 | 16.3 | 21.5 | 20.4 | 30.5 | 907 | 877 |
| Llama 3.1 8B Instruct, mlx 4-bit | stock transformers | 13.7 | 20.5 | 29.3 | 44.7 | 77.1 | 64.0 | 775 | 761 |
| Llama 3.1 8B Instruct, mlx 4-bit | Helion, kernel defaults | 10.9 | 13.0 | 15.3 | 19.0 | 19.2 | 28.8 | 976 | 956 |
| Llama 3.1 8B Instruct, mlx 4-bit | Helion, autotuned (quick) | 10.7 | 13.4 | 15.4 | 18.2 | 18.2 | 27.1 | 999 | 983 |
| Llama 3.1 8B Instruct, mlx 4-bit | mlx-lm | 10.3 | 11.7 | 12.5 | 15.6 | 16.7 | 28.0 | 875 | 864 |
| Gemma 3 12B it, GGUF Q4_K_M | stock transformers | 23.3 | 37.0 | 52.0 | 80.2 | 136.3 | 290.0 | 431 | 475 |
| Gemma 3 12B it, GGUF Q4_K_M | Helion, kernel defaults | 20.7 | 26.1 | 28.9 | 34.9 | 35.6 | 53.5 | 539 | 484 |
| Gemma 3 12B it, GGUF Q4_K_M | Helion, autotuned (quick) | 20.4 | 26.5 | 28.5 | 35.0 | 34.4 | 52.2 | 547 | 551 |
| Gemma 3 12B it, GGUF Q4_K_M | llama.cpp | 18.2 | 19.6 | 31.4 | 33.1 | 35.5 | 50.9 | 580 | 565 |
| Muse Glimmer 30B, mlx 4-bit | stock transformers | 39.6 | 51.8 | 58.1 | 69.7 | 114.6 | 182.7 | 229 | 237 |
| Muse Glimmer 30B, mlx 4-bit | Helion, kernel defaults | 35.3 | 37.8 | 39.5 | 51.4 | 53.5 | 86.2 | 255 | 272 |
| Muse Glimmer 30B, mlx 4-bit | Helion, autotuned (quick) | 34.1 | 36.1 | 39.2 | 48.7 | 52.2 | 82.6 | 258 | 280 |
| Muse Glimmer 30B, mlx 4-bit | mlx-lm | 35.9 | 36.8 | 39.1 | 45.4 | 46.3 | 80.4 | 247 | 246 |

First-use cost of runtime autotuning (`quick`, M4 Max; `bench/autotune_cost.py`):

| model | kernel shapes tuned | time |
|---|---|---|
| Llama 3.1 8B GGUF | 71 | 94 min |
| Llama 3.1 8B mlx 4-bit | 54 | 60 min |
| Gemma 3 12B GGUF | 80 | 105 min |
| Muse Glimmer 30B mlx 4-bit | 66 | 78 min |

Correctness (`bench/check_logits.py`: 1100-token prefill, past every sliding window, then 32 teacher-forced
decode steps): Helion's top-1 matches the reference at every one of the 1132 positions for all four models,
with kernel defaults and with autotuned configs. Against transformers' own dequantized float32 model,
Helion's decode logits are closer than the stock kernels' (KL per step 2.4e-6 vs 9.2e-5 for Llama 3.1 GGUF,
4.2e-10 vs 4.2e-7 for Gemma 3; llama.cpp's Metal kernels dequantize slightly off). The mlx models are bfloat16,
compared against the stock kernels (KL per step at most 4e-5).

Without `gguf_archs.register()` transformers 5.26 loads these GGUF files dequantized into a dense float32
model: Llama 3.1 8B then decodes at 63.0 ms per token, against 12.9 ms on the packed path with the stock
kernels and 12.1 ms with Helion's.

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
