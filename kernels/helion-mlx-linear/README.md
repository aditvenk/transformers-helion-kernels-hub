---
license: bsd-3-clause
tags:
- kernels
- helion
- metal
---

# helion-mlx-linear

4-bit affine matmuls on transformers' Metal quantization (MetalLinear: mlx-lm's 4-bit checkpoints), and a gated MLP with gate and up in one launch.

Written in [Helion](https://github.com/pytorch/helion) and compiled for the Apple GPU (Metal)
at run time. Part of [transformers-helion-kernels-hub](https://github.com/aditvenk/transformers-helion-kernels-hub):
use it through `transformers_helion_kernels_hub.helionize(model)`, or load it with the
`kernels` library's layer mapping.

Configs: `configs/<device>.json` ships tuned configs per device; with
`HELION_HUB_AUTOTUNE_EFFORT=quick` (or `full`) a shape without one is autotuned on first use
and kept in `~/.cache/helion-hub`.
