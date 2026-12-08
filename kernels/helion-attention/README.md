---
license: bsd-3-clause
tags:
- kernels
- helion
- metal
---

# helion-attention

Flash attention for transformers' attention interface: GQA rows, causal, optional sliding window; split-KV for decode and verify; one token on the vector units; float16 KV cache.

Written in [Helion](https://github.com/pytorch/helion) and compiled for the Apple GPU (Metal)
at run time. Part of [transformers-helion-kernels-hub](https://github.com/aditvenk/transformers-helion-kernels-hub):
use it through `transformers_helion_kernels_hub.helionize(model)`, or load it with the
`kernels` library's layer mapping.

KV cache (`kv_cache`): `DynamicCache` layers that write new keys and values into a buffer with
spare room instead of concatenating (transformers' layers copy the whole cache every forward), and
can store a float32 model's keys and values as float16, as llama.cpp's cache does by default
(`kv_cache.install()`, then `kv_cache.store_as(model, torch.float16)`; `HELION_HUB_KV_CACHE_DTYPE`
names the dtype `helionize` uses: `float16` by default, or `float32`). The attention kernels read
float16 keys and values beside float32 queries.

Configs: `configs/<device>.json` ships tuned configs per device; with
`HELION_HUB_AUTOTUNE_EFFORT=quick` (or `full`) a shape without one is autotuned on first use
and kept in `~/.cache/helion-hub`.
