# transformers-helion-kernels-hub

[Helion](https://github.com/pytorch/helion) kernels for 🤗 transformers on Apple GPUs, packaged the
way [Hugging Face Hub kernels](https://huggingface.co/docs/kernels) are: one kernel repository per
layer family, loaded by the [`kernels`](https://github.com/huggingface/kernels) library's layer
mapping, plus `helionize(model)`, which swaps them into a model in one call.

```python
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM
from transformers_helion_kernels_hub import gguf_archs, helionize

gguf_archs.register()   # keep Llama / Gemma 3 GGUF weights packed (transformers 5.26: Qwen3.5, LFM2 only)
model = AutoModelForCausalLM.from_pretrained("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
                                             gguf_file="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
                                             device_map="mps")
path = hf_hub_download("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf")
gguf_archs.complete(model, path)  # what transformers' GGUF loading drops: Llama 3.1's and Gemma 3's
                                  # RoPE scaling; a tied LM head (Gemma 3) packed, as llama.cpp keeps it
helionize(model)        # quantized linears, gated MLP, RMSNorm, attention -> Helion
```

mlx 4-bit checkpoints (transformers' `MetalConfig`) work the same way:

```python
from transformers_helion_kernels_hub.mlx_checkpoint import load_mlx

model, path = load_mlx("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit")   # or Muse-Glimmer-30B-4bit
helionize(model)
```

`load_mlx` builds the model in the dtype the checkpoint stores its scales in (float16 for the
mlx-community checkpoints, whatever their config.json says), which is what mlx-lm computes in;
`load_mlx(..., dtype=torch.bfloat16)` picks another.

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
| `helion-attention` | `helion_attention_forward`, `register`, `kv_cache` | attention interface: GQA rows, causal, sliding windows, split-KV for decode/verify; 1-4 rows (one token, up to 4 query heads per KV head) on a vector kernel, a SIMD group per row; float16 keys and values beside float32 queries. `kv_cache`: in-place cache layers, float16 storage for float32 models |
| `helion-rmsnorm` | `RMSNorm`, `RMSNormZeroCentered`, `RMSNormFloatWeight` | Llama-style, zero-centered (Gemma 3, Qwen3.5) and float32-weight norms, each matching its class to the rounding |
| `helion-gated-delta-net` | `Qwen3_5GatedDeltaNet` | Qwen3.5's linear-attention layers |
| `helion-rope` | `RotaryPosEmb`, `apply_rotary` | transformers' `apply_rotary_pos_emb` (the `rotary_pos_emb` hub layer): queries and keys rotated in one launch, in float32, rounded once |

`helionize` maps model classes to these layers: `GgufLinear` / `MetalLinear`, the gated MLPs of
Llama, Mistral, Qwen2/3, Gemma 3, Qwen3.5 and Muse Glimmer (`GatedMLP`), their RMSNorms, the rotary
embedding of the models whose attention calls transformers' `apply_rotary_pos_emb` hub layer (Llama,
Mistral, Qwen2/3, Gemma 3 and most others), and `attn_implementation="helion"`. A forward that keeps the
logits of its last positions only (`logits_to_keep=k`, as `generate`'s prefill and llama-bench's `pp` run it)
computes the last decoder layer past its attention on those k positions alone, as llama.cpp skips the last
layer's FFN for positions without output (`last_layer`; Llama-style layers); the KV cache is unchanged. A layer or shape a kernel does not cover keeps transformers' own
path.

## KV cache

transformers' `DynamicCache` concatenates each layer's new keys and values onto its cache, so every
forward copies the whole cache (Llama 3.1 8B GGUF in float32: 256 KB per cached token). `helionize`
installs cache layers that write into buffers with spare room instead (helion-attention's `kv_cache`:
`InPlaceLayer`, `InPlaceSlidingWindowLayer`; process-wide, `helionize(..., inplace_cache=False)` opts out),
and `helion-attention` reads the buffers' views in place. Logits are bitwise identical. One new token over
4096 cached tokens, the same helionized model with either cache (`bench/cache_swap.py`): 1.24x for Llama 3.1
GGUF, 1.17x for Gemma 3, 1.13x for Llama 3.1 mlx, 1.02x for Muse Glimmer (two KV heads, bfloat16). An
attention function that copies its keys and values to contiguous tensors gains nothing: the Hub's
`ggml-attn`, stock's attention on GGUF models, does (`bench/attn_strided.py`; the stock + in-place cache
rows below); torch SDPA reads the views in place.

**Float16 KV cache (default for float32 models).** transformers runs GGUF models in float32 and keeps their
cache in float32; llama.cpp keeps its cache in float16 by default. `helionize` stores a float32 model's keys
and values as float16: half the bytes attention reads and half the cache's memory (Llama 3.1 8B at 32K tokens:
4.3 GB instead of 8.6 GB). Keys and values are rounded once, when written; `helion-attention` reads float16 keys
and values beside float32 queries. Only for the helionized model (its forwards set the storage dtype; other
models' caches keep theirs) and only for float32 models (mlx checkpoints keep their float16 or bfloat16).
`helionize(model, kv_cache_dtype="float32")` or `HELION_HUB_KV_CACHE_DTYPE=float32` keeps float32. Without
`helionize`: `kv = kernels.get_kernel(...).kv_cache; kv.install(); kv.store_as(model, torch.float16)`.

## Matmul precision

Each quantized linear computes, at every row count, what the engine of its checkpoint's format computes
(the baseline a Helion result is compared with):

- **GGUF**, as llama.cpp's Metal kernels (release b13311): up to 16 rows (its mat-vec and few-row matrix
  kernels) float32 activations times the weight dequantized to float32; past 16 rows (its matrix-matrix
  kernels) the weight dequantized to float16 times the activations at a 10-bit mantissa, accumulated in
  float32. On an M5, llama.cpp hands its float32 activations to `matmul2d` with relaxed precision, which
  truncates them to TF32 (measured): a 10-bit mantissa with float32's exponent range. On GPUs without the
  tensor API it rounds them to float16. Helion rounds them to float16 on every GPU: on an M5 that is the
  same mantissa, rounded to nearest instead of truncated, within float16's range (largest finite value
  65504) instead of float32's (Helion's Metal matmuls have no relaxed-precision mode that takes float32
  operands). Over Track 4's check text no linear input comes near that range:
  `bench/linear_input_range.py` measured at most 478 (Llama 3.1 8B), 7460 (Gemma 3 12B) and 559
  (Qwen3.5 27B), and fails at 3e4. `HELION_HUB_GGUF_PRECISION=float32` keeps float32 operands at every
  row count (the GGUF blocks' kernels, `helionize(split=False)`, always do).
- **mlx 4-bit**, as MLX's `quantized_matmul` on an M5 (MLX 0.32.5): where it takes its
  neural-accelerator kernels the dequantized weight rounded to the activations' dtype, accumulated in
  float32; where it takes its mat-vec kernels float32 weights. `mlx_rounds` follows its routing per row
  count and shape: these checkpoints' linears round from 4 rows; a layer narrower than 512 outputs (Qwen3.5's
  beta and alpha projections) keeps float32 weights up to MLX's matrix kernels' row limit (13 rows at
  K 5120). `HELION_HUB_MLX_PRECISION=float32` keeps float32 weights.

An M5's neural accelerators run matmuls on float16 and bfloat16 operands, and on float32 ones no faster
than the 8x8 simdgroup MMAs: on an M5 Max, Llama 3.1 8B Q4_K_M prefilled 512 tokens 3.0x as fast with
float16 operands past 16 rows as with float32 ones (2859 against 959 tokens/s, each with its quick-tuned
tiles).

## Configs and runtime autotuning

Each kernel ships tuned configs per device (`torch-ext/<package>/configs/<device>.json`, e.g.
`apple-m4-max.json`), keyed by kernel and shape. For a shape without one:

| variable | effect |
|---|---|
| `HELION_HUB_AUTOTUNE_EFFORT=none` (default) | the kernel's default config |
| `HELION_HUB_AUTOTUNE_EFFORT=quick` / `full` | Helion's autotuner runs on the call's own arguments, at that effort, the first time the shape is seen, its search seeded with the kernel's default configs; the pick is cached |
| `HELION_HUB_AUTOTUNE_BUDGET_SECONDS=N` | wall-clock cap per autotune |
| `HELION_HUB_CACHE` | where tuned configs are kept (default `~/.cache/helion-hub/<kernel>/<device>.json`) |
| `HELION_HUB_SHIPPED_CONFIGS=0` | ignore the shipped tables (with an empty cache: the kernels' default configs) |
| `HELION_HUB_KV_CACHE_DTYPE=float16` (default) / `float32` | the dtype `helionize` keeps a float32 model's KV cache in |
| `HELION_HUB_GGUF_PRECISION=llamacpp` (default) / `float32` | GGUF linears' operands past 16 rows: float16, as llama.cpp's; or float32 (see Matmul precision) |
| `HELION_HUB_MLX_PRECISION=mlx` (default) / `float32` | mlx 4-bit linears' weights: rounded to the activations' dtype where MLX rounds them; or float32 (see Matmul precision) |
| `HELION_HUB_LOG=1` | log each autotune and its time |

Kernels that update a tensor in place (the Gated DeltaNet's states) are never tuned on live
arguments.

## Results

Mac Studio, M4 Max (40-core GPU, 128 GB), torch 2.15, transformers 5.26, kernels 0.19; batch 1. All rows of a
model come from one session (`bench/run_model.py`), each process after a warm-up: the GGUF models from the round
with the float16 KV cache, the mlx-lm checkpoints (bfloat16, unaffected) from the round before. **decode**: ms per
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
| stock + in-place KV cache | 1.00x | 1.03x | 1.07x | 1.03x | 1.01x | 0.99x | 1.01x | 1.04x | 1.00x | 1.00x |
| Helion, kernel defaults | 1.07x | 1.33x | 1.75x | 2.14x | 3.93x | 5.98x | 1.62x | 2.62x | 1.21x | 1.01x |
| Helion, autotuned configs (quick) | 1.04x | 1.30x | 1.72x | 2.24x | 3.95x | 6.56x | 1.60x | 2.62x | 1.21x | 1.13x |
| llama.cpp | 1.14x | 1.56x | 1.68x | 2.01x | 3.77x | 6.06x | 1.43x | 2.27x | 1.27x | 1.14x |

**Llama 3.1 8B Instruct, mlx 4-bit** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | T=1, 4096 cached | T=4, 4096 cached | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock + in-place KV cache | 1.02x | 1.10x | 1.09x | 1.01x | 1.03x | 1.02x | 1.18x | 1.09x | 1.00x | 1.00x |
| Helion, kernel defaults | 1.31x | 1.64x | 2.25x | 2.54x | 4.41x | 2.38x | 1.89x | 2.83x | 1.26x | 1.26x |
| Helion, autotuned configs (quick) | 1.32x | 1.69x | 2.27x | 2.73x | 4.82x | 2.53x | 1.87x | 2.86x | 1.29x | 1.29x |
| mlx-lm | 1.34x | 1.75x | 2.38x | 2.83x | 4.61x | 2.31x | 1.79x | 2.82x | 1.13x | 1.13x |

**Gemma 3 12B it, GGUF Q4_K_M** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | T=1, 4096 cached | T=4, 4096 cached | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock + in-place KV cache | 1.02x | 1.00x | 1.06x | 1.01x | 1.02x | 1.02x | 0.99x | 1.01x | 0.97x | 1.00x |
| Helion, kernel defaults | 1.15x | 1.58x | 2.07x | 2.59x | 4.34x | 6.39x | 1.67x | 2.68x | 1.24x | 1.02x |
| Helion, autotuned configs (quick) | 1.16x | 1.58x | 2.13x | 2.53x | 4.40x | 6.51x | 1.67x | 2.63x | 1.26x | 1.15x |
| llama.cpp | 1.27x | 1.74x | 1.65x | 2.51x | 3.95x | 6.13x | 1.52x | 2.30x | 1.33x | 1.19x |

**Muse Glimmer 30B, mlx 4-bit** (1.00x = stock transformers)

| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | T=1, 4096 cached | T=4, 4096 cached | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock + in-place KV cache | 1.00x | 1.01x | 1.04x | 0.97x | 1.01x | 1.00x | 1.02x | 1.02x | 0.99x | 1.00x |
| Helion, kernel defaults | 1.13x | 1.40x | 1.53x | 1.36x | 2.18x | 2.13x | 1.45x | 1.45x | 1.07x | 1.13x |
| Helion, autotuned configs (quick) | 1.18x | 1.48x | 1.54x | 1.46x | 2.19x | 2.17x | 1.50x | 1.51x | 1.14x | 1.17x |
| mlx-lm | 1.11x | 1.39x | 1.51x | 1.52x | 2.54x | 2.30x | 1.43x | 1.37x | 1.07x | 1.04x |

Raw: decode and verify in ms, prefill in tokens/s.

| model | engine | decode | T=1 | T=2 | T=4 | T=8 | T=16 | T=1, 4096 | T=4, 4096 | prefill 512 | prefill 2048 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama 3.1 8B Instruct, GGUF Q4_K_M | stock transformers | 12.9 | 18.6 | 27.8 | 43.8 | 77.2 | 185.8 | 24.4 | 54.7 | 715 | 768 |
| Llama 3.1 8B Instruct, GGUF Q4_K_M | stock + in-place KV cache | 12.9 | 18.1 | 25.9 | 42.6 | 76.4 | 188.3 | 24.2 | 52.8 | 714 | 767 |
| Llama 3.1 8B Instruct, GGUF Q4_K_M | Helion, kernel defaults | 12.1 | 14.0 | 15.9 | 20.5 | 19.6 | 31.1 | 15.0 | 20.9 | 864 | 777 |
| Llama 3.1 8B Instruct, GGUF Q4_K_M | Helion, autotuned configs (quick) | 12.4 | 14.3 | 16.1 | 19.6 | 19.5 | 28.3 | 15.2 | 20.8 | 863 | 870 |
| Llama 3.1 8B Instruct, GGUF Q4_K_M | llama.cpp | 11.4 | 12.0 | 16.5 | 21.8 | 20.5 | 30.7 | 17.1 | 24.0 | 906 | 876 |
| Llama 3.1 8B Instruct, mlx 4-bit | stock transformers | 14.0 | 20.8 | 30.7 | 45.2 | 79.2 | 65.3 | 25.0 | 53.1 | 775 | 762 |
| Llama 3.1 8B Instruct, mlx 4-bit | stock + in-place KV cache | 13.7 | 18.9 | 28.1 | 44.6 | 77.0 | 63.9 | 21.1 | 48.6 | 775 | 763 |
| Llama 3.1 8B Instruct, mlx 4-bit | Helion, kernel defaults | 10.7 | 12.7 | 13.6 | 17.7 | 18.0 | 27.4 | 13.2 | 18.7 | 975 | 958 |
| Llama 3.1 8B Instruct, mlx 4-bit | Helion, autotuned configs (quick) | 10.6 | 12.3 | 13.5 | 16.5 | 16.4 | 25.9 | 13.3 | 18.6 | 1000 | 986 |
| Llama 3.1 8B Instruct, mlx 4-bit | mlx-lm | 10.4 | 11.9 | 12.9 | 16.0 | 17.2 | 28.3 | 14.0 | 18.8 | 875 | 864 |
| Gemma 3 12B it, GGUF Q4_K_M | stock transformers | 23.4 | 35.3 | 51.7 | 80.6 | 136.9 | 314.1 | 38.2 | 85.1 | 435 | 475 |
| Gemma 3 12B it, GGUF Q4_K_M | stock + in-place KV cache | 22.9 | 35.4 | 48.8 | 79.5 | 134.8 | 308.7 | 38.7 | 84.3 | 421 | 473 |
| Gemma 3 12B it, GGUF Q4_K_M | Helion, kernel defaults | 20.3 | 22.4 | 25.0 | 31.1 | 31.5 | 49.2 | 22.9 | 31.8 | 539 | 485 |
| Gemma 3 12B it, GGUF Q4_K_M | Helion, autotuned configs (quick) | 20.2 | 22.4 | 24.3 | 31.9 | 31.1 | 48.3 | 22.9 | 32.4 | 546 | 547 |
| Gemma 3 12B it, GGUF Q4_K_M | llama.cpp | 18.4 | 20.3 | 31.3 | 32.1 | 34.7 | 51.2 | 25.1 | 37.0 | 580 | 565 |
| Muse Glimmer 30B, mlx 4-bit | stock transformers | 39.8 | 52.5 | 58.9 | 68.9 | 116.5 | 183.4 | 53.8 | 74.0 | 231 | 237 |
| Muse Glimmer 30B, mlx 4-bit | stock + in-place KV cache | 39.7 | 52.2 | 56.6 | 71.2 | 115.5 | 184.3 | 52.6 | 72.8 | 228 | 237 |
| Muse Glimmer 30B, mlx 4-bit | Helion, kernel defaults | 35.4 | 37.4 | 38.6 | 50.8 | 53.4 | 85.9 | 37.1 | 51.1 | 247 | 268 |
| Muse Glimmer 30B, mlx 4-bit | Helion, autotuned configs (quick) | 33.8 | 35.5 | 38.1 | 47.3 | 53.1 | 84.4 | 35.9 | 49.0 | 263 | 278 |
| Muse Glimmer 30B, mlx 4-bit | mlx-lm | 35.7 | 37.8 | 39.0 | 45.2 | 45.8 | 79.7 | 37.6 | 54.1 | 247 | 246 |

First-use cost of runtime autotuning (`quick`, M4 Max; `bench/autotune_cost.py`):

| model | kernel shapes tuned | time |
|---|---|---|
| Llama 3.1 8B GGUF | 71 | 94 min |
| Llama 3.1 8B mlx 4-bit | 54 | 60 min |
| Gemma 3 12B GGUF | 80 | 105 min |
| Muse Glimmer 30B mlx 4-bit | 66 | 78 min |

Correctness (`bench/check_logits.py`: 1100-token prefill, past every sliding window, then 32 teacher-forced
decode steps): Helion's top-1 matches the reference at every one of the 1132 positions for all four models.
Against transformers' own dequantized float32 model, Helion's decode logits are closer than the stock kernels'
(KL per step 2.1e-6 vs 9.2e-5 for Llama 3.1 GGUF, 3.0e-8 vs 4.2e-7 for Gemma 3, with the default float16 KV cache;
2.4e-6 and 3.9e-10 with a float32 one; llama.cpp's Metal kernels dequantize slightly off). The mlx models are
bfloat16, compared against the stock kernels (KL per step at most 4e-5). The float16 KV cache against a float32 one,
paired on 512 WikiText-2 windows of 1024 tokens (`bench/nll_kv_dtype.py`): next-token NLL -0.000005 nats
[-0.000008, -0.000001] for Llama 3.1 and -0.000010 [-0.000017, -0.000003] for Gemma 3 (perplexity 8.579 and 10.983
with either cache), KL 5e-7 and 1.5e-6 nats per token.

Without `gguf_archs.register()` transformers 5.26 loads these GGUF files dequantized into a dense float32
model: Llama 3.1 8B then decodes at 63.0 ms per token, against 12.9 ms on the packed path with the stock
kernels and 12.4 ms with Helion's.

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
