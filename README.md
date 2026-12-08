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

## KV cache

transformers' `DynamicCache` concatenates each layer's new keys and values onto its cache, so every
forward copies the whole cache (Llama 3.1 8B GGUF in float32: 256 KB per cached token). `helionize`
installs cache layers that write into buffers with spare room instead (`transformers_helion_kernels_hub.cache`:
`InPlaceLayer`, `InPlaceSlidingWindowLayer`; process-wide, `helionize(..., inplace_cache=False)` opts out),
and `helion-attention` reads the buffers' views in place. Logits are bitwise identical. One new token over
4096 cached tokens, the same helionized model with either cache (`bench/cache_swap.py`): 1.24x for Llama 3.1
GGUF, 1.17x for Gemma 3, 1.13x for Llama 3.1 mlx, 1.02x for Muse Glimmer (two KV heads, bfloat16). An
attention function that copies its keys and values to contiguous tensors gains nothing: the Hub's
`ggml-attn`, stock's attention on GGUF models, does (`bench/attn_strided.py`; the stock + in-place cache
rows below); torch SDPA reads the views in place.

## Configs and runtime autotuning

Each kernel ships tuned configs per device (`torch-ext/<package>/configs/<device>.json`, e.g.
`apple-m4-max.json`), keyed by kernel and shape. For a shape without one:

| variable | effect |
|---|---|
| `HELION_HUB_AUTOTUNE_EFFORT=none` (default) | the kernel's default config |
| `HELION_HUB_AUTOTUNE_EFFORT=quick` / `full` | Helion's autotuner runs on the call's own arguments, at that effort, the first time the shape is seen; the pick is cached |
| `HELION_HUB_AUTOTUNE_BUDGET_SECONDS=N` | wall-clock cap per autotune |
| `HELION_HUB_CACHE` | where tuned configs are kept (default `~/.cache/helion-hub/<kernel>/<device>.json`) |
| `HELION_HUB_SHIPPED_CONFIGS=0` | ignore the shipped tables (with an empty cache: the kernels' default configs) |
| `HELION_HUB_LOG=1` | log each autotune and its time |

Kernels that update a tensor in place (the Gated DeltaNet's states) are never tuned on live
arguments.

## Results

Mac Studio, M4 Max (40-core GPU, 128 GB), torch 2.15, transformers 5.26, kernels 0.19; batch 1. All rows of a
model come from one session (`bench/run_model.py`), each process after a warm-up. **decode**: ms per
generated token (greedy, 64 tokens, chat prompt); **verify T**: one forward of T new tokens over a
1024-token cache (speculative decoding's verify step), and T = 1, 4 over a 4096-token cache; **prefill**: tokens/s. Every cell is a speedup over
**stock transformers** on the same checkpoint (above 1 = faster): transformers' packed GGUF path with
llama.cpp's Metal kernels from the Hub (Llama and Gemma 3 kept packed by `gguf_archs.register()`), or its
Metal affine path (`MetalConfig`) with MLX's kernels from the Hub. llama.cpp (`llama-bench`, same GGUF file)
and mlx-lm (same checkpoint) are on the same scale for reference.

- **stock + in-place KV cache**: stock transformers with only `cache.install()` (see KV cache): the cache's
  share. The Helion rows include it (`helionize` installs it).
- **kernel defaults**: `HELION_HUB_AUTOTUNE_EFFORT=none`, an empty config cache and
  `HELION_HUB_SHIPPED_CONFIGS=0`: what a model whose shapes are in no table gets.
- **autotuned configs**: the configs runtime autotuning (`quick`) picked for these models. They now ship in
  `configs/apple-m4-max.json`.

**Llama 3.1 8B Instruct, GGUF Q4_K_M** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | T=1, 4096 cached | T=4, 4096 cached | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock + in-place KV cache | 0.99x | 0.96x | 1.06x | 1.01x | 1.03x | 0.98x | 0.96x | 1.03x | 1.00x | 1.00x |
| Helion, kernel defaults | 1.07x | 1.25x | 1.77x | 2.24x | 3.90x | 6.02x | 1.52x | 2.58x | 1.21x | 1.01x |
| Helion, autotuned configs (quick) | 1.07x | 1.26x | 1.81x | 2.29x | 4.03x | 6.70x | 1.48x | 2.53x | 1.20x | 1.13x |
| llama.cpp | 1.12x | 1.43x | 1.62x | 1.99x | 3.69x | 6.09x | 1.36x | 2.28x | 1.27x | 1.14x |

**Llama 3.1 8B Instruct, mlx 4-bit** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | T=1, 4096 cached | T=4, 4096 cached | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock + in-place KV cache | 1.02x | 1.02x | 0.99x | 0.99x | 0.96x | 1.03x | 1.23x | 1.08x | 1.00x | 1.00x |
| Helion, kernel defaults | 1.30x | 1.60x | 2.14x | 2.53x | 4.29x | 2.38x | 2.00x | 2.83x | 1.26x | 1.26x |
| Helion, autotuned configs (quick) | 1.34x | 1.50x | 2.14x | 2.61x | 4.53x | 2.51x | 1.99x | 3.00x | 1.28x | 1.29x |
| mlx-lm | 1.34x | 1.63x | 2.24x | 2.78x | 4.33x | 2.29x | 1.89x | 2.87x | 1.13x | 1.13x |

**Gemma 3 12B it, GGUF Q4_K_M** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | T=1, 4096 cached | T=4, 4096 cached | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock + in-place KV cache | 0.99x | 1.06x | 1.03x | 1.02x | 1.01x | 1.04x | 1.05x | 1.02x | 0.99x | 0.99x |
| Helion, kernel defaults | 1.13x | 1.55x | 2.05x | 2.56x | 4.19x | 6.20x | 1.66x | 2.59x | 1.23x | 1.02x |
| Helion, autotuned configs (quick) | 1.14x | 1.47x | 2.01x | 2.50x | 4.43x | 6.34x | 1.61x | 2.59x | 1.25x | 1.15x |
| llama.cpp | 1.26x | 1.80x | 1.64x | 2.46x | 3.87x | 6.20x | 1.40x | 1.98x | 1.32x | 1.19x |

**Muse Glimmer 30B, mlx 4-bit** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | T=1, 4096 cached | T=4, 4096 cached | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock + in-place KV cache | 1.01x | 1.02x | 1.04x | 1.01x | 1.03x | 0.99x | 1.01x | 1.02x | 1.00x | 1.00x |
| Helion, kernel defaults | 1.14x | 1.39x | 1.49x | 1.38x | 2.17x | 2.13x | 1.43x | 1.39x | 1.13x | 1.14x |
| Helion, autotuned configs (quick) | 1.19x | 1.46x | 1.54x | 1.49x | 2.19x | 2.18x | 1.50x | 1.50x | 1.12x | 1.17x |
| mlx-lm | 1.12x | 1.38x | 1.48x | 1.57x | 2.52x | 2.30x | 1.40x | 1.34x | 1.07x | 1.04x |

Raw: decode and verify in ms, prefill in tokens/s.

| model | engine | decode | T=1 | T=2 | T=4 | T=8 | T=16 | T=1, 4096 | T=4, 4096 | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama 3.1 8B Instruct, GGUF Q4_K_M | stock transformers | 12.7 | 17.7 | 27.4 | 43.8 | 77.5 | 186.8 | 23.4 | 54.9 | 715 | 768 |
| Llama 3.1 8B Instruct, GGUF Q4_K_M | stock + in-place KV cache | 12.8 | 18.3 | 25.8 | 43.5 | 75.3 | 190.2 | 24.3 | 53.1 | 714 | 770 |
| Llama 3.1 8B Instruct, GGUF Q4_K_M | Helion, kernel defaults | 11.9 | 14.1 | 15.5 | 19.5 | 19.9 | 31.0 | 15.4 | 21.3 | 863 | 773 |
| Llama 3.1 8B Instruct, GGUF Q4_K_M | Helion, autotuned configs (quick) | 11.9 | 14.0 | 15.2 | 19.1 | 19.2 | 27.9 | 15.8 | 21.7 | 861 | 868 |
| Llama 3.1 8B Instruct, GGUF Q4_K_M | llama.cpp | 11.3 | 12.3 | 16.9 | 22.0 | 21.0 | 30.7 | 17.1 | 24.1 | 906 | 877 |
| Llama 3.1 8B Instruct, mlx 4-bit | stock transformers | 13.9 | 19.6 | 29.1 | 44.7 | 74.8 | 64.6 | 26.5 | 53.7 | 777 | 762 |
| Llama 3.1 8B Instruct, mlx 4-bit | stock + in-place KV cache | 13.7 | 19.2 | 29.3 | 45.0 | 77.6 | 63.0 | 21.5 | 49.7 | 775 | 762 |
| Llama 3.1 8B Instruct, mlx 4-bit | Helion, kernel defaults | 10.7 | 12.3 | 13.6 | 17.7 | 17.4 | 27.2 | 13.2 | 19.0 | 978 | 958 |
| Llama 3.1 8B Instruct, mlx 4-bit | Helion, autotuned configs (quick) | 10.4 | 13.1 | 13.6 | 17.2 | 16.5 | 25.8 | 13.3 | 17.9 | 998 | 986 |
| Llama 3.1 8B Instruct, mlx 4-bit | mlx-lm | 10.4 | 12.1 | 13.0 | 16.1 | 17.3 | 28.3 | 14.0 | 18.7 | 875 | 864 |
| Gemma 3 12B it, GGUF Q4_K_M | stock transformers | 23.0 | 37.0 | 52.4 | 81.6 | 137.3 | 312.5 | 40.1 | 84.9 | 438 | 476 |
| Gemma 3 12B it, GGUF Q4_K_M | stock + in-place KV cache | 23.2 | 35.1 | 50.8 | 80.0 | 136.1 | 301.9 | 38.4 | 83.4 | 433 | 473 |
| Gemma 3 12B it, GGUF Q4_K_M | Helion, kernel defaults | 20.4 | 24.0 | 25.5 | 31.9 | 32.7 | 50.4 | 24.2 | 32.8 | 539 | 484 |
| Gemma 3 12B it, GGUF Q4_K_M | Helion, autotuned configs (quick) | 20.1 | 25.2 | 26.0 | 32.7 | 31.0 | 49.3 | 25.0 | 32.8 | 546 | 546 |
| Gemma 3 12B it, GGUF Q4_K_M | llama.cpp | 18.3 | 20.5 | 32.0 | 33.2 | 35.5 | 50.4 | 28.7 | 42.9 | 580 | 566 |
| Muse Glimmer 30B, mlx 4-bit | stock transformers | 40.0 | 51.6 | 58.2 | 70.4 | 115.4 | 183.1 | 53.3 | 72.7 | 231 | 237 |
| Muse Glimmer 30B, mlx 4-bit | stock + in-place KV cache | 39.5 | 50.5 | 56.0 | 69.5 | 111.9 | 184.8 | 52.9 | 71.2 | 231 | 237 |
| Muse Glimmer 30B, mlx 4-bit | Helion, kernel defaults | 35.1 | 37.1 | 39.1 | 51.0 | 53.1 | 85.8 | 37.3 | 52.2 | 260 | 271 |
| Muse Glimmer 30B, mlx 4-bit | Helion, autotuned configs (quick) | 33.8 | 35.3 | 37.9 | 47.4 | 52.7 | 84.1 | 35.6 | 48.3 | 259 | 277 |
| Muse Glimmer 30B, mlx 4-bit | mlx-lm | 35.8 | 37.3 | 39.2 | 44.7 | 45.8 | 79.8 | 37.9 | 54.4 | 247 | 246 |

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
model: Llama 3.1 8B then decodes at 63.0 ms per token, against 12.7 ms on the packed path with the stock
kernels and 11.9 ms with Helion's.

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
