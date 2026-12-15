# helion-rope

Transformers' rotary position embedding (`apply_rotary_pos_emb`, the `rotary_pos_emb` hub layer) as one
Helion kernel: the queries and the keys of a step are rotated in one launch, each element computed in
float32 from the inputs (`x * cos + rotate_half(x) * sin`) and rounded once to their dtype. Transformers'
torch ops take about ten kernels per layer for it (multiplies, negations, concatenations, adds) and round
after each in a float16 or bfloat16 model.

`RotaryPosEmb` (the layer `helionize` maps) runs the kernel for batch 1, queries and keys of the same
dtype as `cos` and `sin`, full-width rotation and `unsqueeze_dim=1`; other calls take transformers' torch
ops. `apply_rotary(q, k, cos, sin)` returns the rotated pair (contiguous) or None.

Configs: `configs/<device>.json` ships tuned configs per device; with
`HELION_HUB_AUTOTUNE_EFFORT=quick` (or `full`) a shape without one is autotuned on first use
and kept in `~/.cache/helion-hub`.
