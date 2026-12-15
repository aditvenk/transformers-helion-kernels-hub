"""Dispatch for transformers' Metal affine linears (``MetalLinear``, the format of mlx-lm's
4-bit checkpoints) to the kernels in ``affine_kernels``: a kernel and a config per row count,
compiled once per shape.

- one or two rows: ``aff_gemvw`` (a lane per code word);
- three rows and more: ``aff_mm_h`` (operands in x's dtype, float32 accumulation) where MLX rounds
  the weight (``mlx_rounds``), else ``aff_mm`` (float32 operands); exact row counts up to 16,
  buckets above.

Operand precision (``HELION_HUB_MLX_PRECISION``): ``mlx`` (the default) computes what MLX's
``quantized_matmul`` computes on an M5 (MLX 0.32.5): its mat-vec kernels multiply in float32, its
neural-accelerator kernels round the dequantized weight to x's dtype and accumulate in float32, and
``mlx_rounds`` routes each row count and shape as its ``dispatch_qmm_t`` does (from 4 rows for these
checkpoints' linears; a layer narrower than 512 outputs, such as Qwen3.5's beta and alpha
projections, keeps float32 up to MLX's matrix kernels' row limit).  On a GPU without neural
accelerators (an M4) MLX routes differently (its 4-16-row kernel keeps float32 weights); the M5's
routing is mirrored there too.  ``float32`` keeps float32 weights at every row count.

``affine_matmul_pair`` and ``affine_gdn_input`` run two or four weights that read one input in
one launch.  Each returns None where it does not apply (another bit width or group size), and
the caller keeps transformers' own forward.  Configs come from ``_runtime`` (this device's
tables, runtime autotuning, else the defaults below), keyed ``"<kernel>|<row bucket>|<N>|<K>"``.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn.functional as F

import helion

from . import affine_kernels as ak
from ._runtime import Compiler, ConfigTables

F32 = torch.float32
GROUPS = (32, 64, 128)
PRECISIONS = ("mlx", "float32")
PRECISION = os.environ.get("HELION_HUB_MLX_PRECISION", "mlx").strip().lower() or "mlx"
if PRECISION not in PRECISIONS:
    raise ValueError(f"HELION_HUB_MLX_PRECISION={PRECISION!r}: expected one of {PRECISIONS}")
PAIR_MAX_ROWS = 64
TABLES = ConfigTables("helion-mlx-linear", Path(__file__).resolve().parent)
COMPILER = Compiler(TABLES)


def bucket(m: int) -> int:
    if m <= 2:
        return m
    if m <= 8:
        return 4 if m <= 4 else 8
    if m <= 64:
        return (m + 15) // 16 * 16
    return 1 << (m - 1).bit_length()


def _words(mod) -> torch.Tensor:
    """A MetalLinear's packed weight as int32 words (transformers keeps uint32; a view)."""
    w = mod.weight
    return w if w.dtype == torch.int32 else w.view(torch.int32)


def supports(mod) -> bool:
    """Whether a MetalLinear has a Helion kernel: 4-bit codes, a group size of 32, 64 or 128,
    the packed weight (not a dequantized one)."""
    return (getattr(mod, "bits", None) == 4 and getattr(mod, "group_size", None) in GROUPS
            and mod.weight.dtype in (torch.uint32, torch.int32) and mod.weight.dim() == 2)


def qmv_batch_limit(k: int, n: int) -> int:
    """MLX 0.32.5's ``get_qmv_batch_limit`` on an M5 (GPU generation 17, not an Ultra): the fewest
    rows of x its quantized matmul gives its matrix kernels."""
    if k <= 2048 and n <= 2048:
        return 33
    if k <= 4096 and n <= 4096:
        return 25
    return 13


def mlx_rounds(m: int, n: int, k: int, group: int) -> bool:
    """Whether MLX 0.32.5's ``quantized_matmul`` of ``m`` rows of float16 or bfloat16 x by a 4-bit
    affine [n, k] weight (transposed, group ``group``) on an M5 rounds the dequantized weight to x's
    dtype: its ``dispatch_qmm_t`` gives

    - up to 16 rows, from 4, to ``affine_qmv_nax`` where k % 128 == 0, n >= 512, k >= 1024 and
      n % 32 == 0 (rounds);
    - from 8 rows below the batch limit (``qmv_batch_limit``), with m * n >= 16384, to the split-K
      NAX kernel where n % 64 == 0, k % 64 == 0, k % group == 0, a two-way split fits 256
      threadgroups ((n / 64) * ceil(m / bm) * 2 <= 256, bm 32 up to 32 rows, else 64) and
      k % (2 * max(64, group)) == 0 (rounds);
    - from the batch limit to its matrix kernels (round, NAX or not);
    - every other case to its mat-vec kernels (``affine_qmv_fast``, ``affine_qmv``,
      ``affine_qmv_wide``: float32)."""
    if 4 <= m <= 16 and k % 128 == 0 and n >= 512 and k >= 1024 and n % 32 == 0:
        return True
    limit = qmv_batch_limit(k, n)
    if 8 <= m < limit and m * n >= 16384 and n % 64 == 0 and k % 64 == 0 and k % group == 0:
        bm = 32 if m <= 32 else 64
        if (n // 64) * -(-m // bm) * 2 <= 256 and k % (2 * max(64, group)) == 0:
            return True
    return m >= limit


def rounds(m: int, n: int, k: int, group: int, dtype: torch.dtype) -> bool:
    """Whether ``m`` rows of ``dtype`` multiply this weight rounded to ``dtype`` (``PRECISION``)."""
    return PRECISION == "mlx" and dtype in (torch.bfloat16, torch.float16) and mlx_rounds(m, n, k, group)


def kernel_for(m: int, n: int, k: int, group: int, dtype: torch.dtype):
    """The kernel for ``m`` rows of x (the exact count, not its bucket) by a [n, k] weight."""
    if m <= 2:
        return ak.aff_gemvw
    return ak.aff_mm_h if rounds(m, n, k, group, dtype) else ak.aff_mm


#: ``aff_mm_h``'s first default past 64 rows: 128 rows over 4 SIMD groups (32 each) by 32 columns, 64
#: deep, the column tiles walked first, each K tile of the dequantized weight built once into a
#: threadgroup tile all 4 SIMD groups read (``metal_fragment_share``), as MLX's ``affine_qmm_t_nax``
#: builds it once per threadgroup (on an M5 Max 1.04-1.12x the unshared 32 x 32 tile at 512 and 2048
#: x 14336 x 4096).
SHARED_TILE = helion.Config(block_sizes=[128, 32, 64], loop_orders=[[1, 0]], metal_matmul="fragment",
                            metal_fragment_row_split=4, metal_fragment_share=True)


def default_config(kernel, mb: int) -> helion.Config:
    if kernel.name.endswith("gemvw"):
        # a lane per word: 64 lanes along K, 2 rows of W per thread at one row of x, 8 at two
        return helion.Config(block_sizes=[64, mb, 2 if mb == 1 else 8], num_threads=[64, 1, 2], num_warps=4)
    if mb <= 64:
        return helion.Config(block_sizes=[16, 32, 128], num_threads=[1, 1, 32], num_warps=8, metal_matmul="fragment")
    return helion.Config(block_sizes=[32, 32, 32], num_warps=4, metal_matmul="fragment")


# the split-layout Q4_K kernel of the same structure, whose tuned tiles serve as a start
_SPLIT_EQUIV = {"aff_gemvw": "q4s_gemvw", "aff_mm": "q4s_mm", "aff_mm_h": "q4s_mm_h"}


def _defaults(kernel, mb: int, n: int, k: int) -> list:
    """Fallback configs after this kernel's own table entry: the shipped tiles of the split
    Q4_K kernel of the same structure and shape, then the default."""
    out = []
    equiv = _SPLIT_EQUIV.get(kernel.name)
    if equiv is not None and (tuned := TABLES.shipped().get(f"{equiv}|{mb}|{n}|{k}")) is not None:
        out.append(tuned)
    if kernel is ak.aff_mm_h and mb > 64:
        out.append(SHARED_TILE)
    return out + [default_config(kernel, mb)]


def _rows(x: torch.Tensor):
    """x as the kernel takes it: contiguous, padded to its row bucket above 16 rows."""
    m = x.shape[0]
    mb = bucket(m)
    rows = m if m <= 16 else mb
    if rows != m:
        x = F.pad(x, (0, 0, 0, rows - m))
    return x.contiguous(), m, mb, rows


def _key(kernel, mb: int, n: int, k: int, dtype: torch.dtype) -> str:
    # one activation dtype per model (the shipped tables were tuned in the checkpoints' bfloat16)
    return f"{kernel.name}|{mb}|{n}|{k}"


def affine_matmul(mod, x: torch.Tensor, memo: dict | None = None) -> torch.Tensor | None:
    """``x [M, K] @ W.T`` for a MetalLinear ``mod``; None if no kernel covers it.  ``memo`` (the
    caller's, one per weight) keeps what a row count's dispatch found (the compiled kernel, its
    arguments), so that a repeated call (a decode step's) goes straight to the kernel."""
    m = x.shape[0]
    if memo is not None and (hit := memo.get((m, x.dtype, x.device, PRECISION))) is not None:
        fn, tail, rows = hit
        xf = x if rows == m else F.pad(x, (0, 0, 0, rows - m))
        out = fn(xf.contiguous(), *tail)
        return out[:m] if rows != m else out
    if not supports(mod):
        return None
    xf, m, mb, rows = _rows(x)
    n, k = mod.out_features, mod.in_features
    kernel = kernel_for(m, n, k, mod.group_size, xf.dtype)
    args = (xf, _words(mod), mod.scales, mod.qbiases)
    fn = COMPILER.compiled(kernel, args, _key(kernel, mb, n, k, xf.dtype), lambda: _defaults(kernel, mb, n, k),
                           memo=(rows, xf.dtype))
    if fn is None:
        return None
    out = fn(*args)
    if memo is not None:
        memo[(m, x.dtype, x.device, PRECISION)] = (fn, args[1:], rows)
    return out[:m] if rows != m else out


def pair_configs(kernel, config) -> list[helion.Config]:
    """Configs for a two-root kernel from one root's config, most faithful first."""
    c = dict(config)
    bs, nt = list(c["block_sizes"]), c.get("num_threads")
    if kernel.name.endswith("gemvw_pair"):
        lanes = nt[0] if nt is not None and nt[0] else bs[0]
        tn = nt[2] if nt is not None and nt[2] else 2
        c = {key: v for key, v in c.items() if key not in ("loop_orders", "pid_type")}
        c["block_sizes"] = [bs[0], bs[0], bs[1], bs[2], bs[1], bs[2]]
        c["num_threads"] = [lanes, lanes, 1, tn, 1, tn]
        return [helion.Config(**c), helion.Config(block_sizes=c["block_sizes"],
                                                  num_threads=[64, 64, 1, 2, 1, 2], num_warps=4)]
    c["block_sizes"] = bs * 2
    if "loop_orders" in c:
        c["loop_orders"] = list(c["loop_orders"]) * 2
    if "range_num_stages" in c:
        c["range_num_stages"] = list(c["range_num_stages"]) * 2
    variants = []
    if nt is not None:
        # each root's automatic counts planned as the one root's were (Helion plans each root's
        # threads apart); then, for a compiler that plans them jointly, the fragment run's K
        # count written out (an automatic one can resolve to one thread beside another root)
        variants.append(list(nt) * 2)
        if c.get("metal_matmul") == "fragment" and nt[-1] == 0:
            variants.append([*nt[:-1], 32] * 2)
    else:
        variants.append(None)
    out = []
    for threads in variants:
        cfg = dict(c) if threads is None else dict(c, num_threads=threads)
        out.append(helion.Config(**cfg))
        if "range_num_stages" in cfg:
            out.append(helion.Config(**{key: v for key, v in cfg.items() if key != "range_num_stages"}))
    return out


def affine_matmul_pair(m1, m2, x: torch.Tensor, memo: dict | None = None):
    """``(x @ W1.T, x @ W2.T)`` for two MetalLinears of one format on one input, in one launch;
    None where it does not apply (a prefill keeps each matmul's own tiles).  ``memo``: as
    ``affine_matmul``'s, one per pair of weights."""
    if x.shape[0] > PAIR_MAX_ROWS:
        return None
    if memo is not None and (hit := memo.get((x.shape[0], x.dtype, x.device, PRECISION))) is not None:
        if hit is False:
            return None
        fn, tail, rows = hit
        m = x.shape[0]
        xf = x if rows == m else F.pad(x, (0, 0, 0, rows - m))
        y1, y2 = fn(xf.contiguous(), *tail)
        return (y1[:m], y2[:m]) if rows != m else (y1, y2)
    if not (supports(m1) and supports(m2)) or m1.group_size != m2.group_size or m1.in_features != m2.in_features:
        if memo is not None:
            memo[(x.shape[0], x.dtype, x.device, PRECISION)] = False
        return None
    xf, m, mb, rows = _rows(x)
    n1, n2, k = m1.out_features, m2.out_features, m1.in_features
    single = kernel_for(m, n1, k, m1.group_size, xf.dtype)
    if kernel_for(m, n2, k, m2.group_size, xf.dtype) is not single:
        if memo is not None:
            memo[(m, x.dtype, x.device, PRECISION)] = False
        return None  # MLX rounds one weight and not the other: two launches
    kernel = {ak.aff_gemvw: ak.aff_gemvw_pair, ak.aff_mm: ak.aff_mm_pair, ak.aff_mm_h: ak.aff_mm_h_pair}[single]
    wide = m1 if n1 >= n2 else m2
    base = COMPILER.tune_pair_base(single, (xf, _words(wide), wide.scales, wide.qbiases),
                                   _key(single, mb, max(n1, n2), k, xf.dtype))
    candidates = [] if base is None else pair_configs(kernel, base)
    for cfg in _defaults(single, mb, max(n1, n2), k):
        candidates += pair_configs(kernel, cfg)
    args = (xf, _words(m1), m1.scales, m1.qbiases, _words(m2), m2.scales, m2.qbiases)
    fn = COMPILER.compiled(kernel, args, f"{kernel.name}|{rows}|{n1}|{n2}|{k}|{str(xf.dtype)[6:]}", candidates,
                           tunable=False)
    if fn is None:
        if memo is not None:
            memo[(m, x.dtype, x.device, PRECISION)] = False
        return None
    y1, y2 = fn(*args)
    if memo is not None:
        memo[(m, x.dtype, x.device, PRECISION)] = (fn, args[1:], rows)
    return (y1[:m], y2[:m]) if rows != m else (y1, y2)


def _gdn_configs(kernel, m: int) -> list[helion.Config]:
    if kernel.name.endswith("gemvw"):
        tn = 2 if m == 1 else 8
        return [helion.Config(block_sizes=[64] * 4 + [m, tn] * 4, num_threads=[64] * 4 + [1, 2] * 4, num_warps=4)]
    return [helion.Config(block_sizes=[16, 16, 128, 16, 32, 128, 16, 16, 128, 16, 16, 128],
                          num_threads=[1, 1, 32] * 4, num_warps=nw, metal_matmul="fragment") for nw in (8, 16)]


def affine_gdn_input(qkv, z, b, a, x: torch.Tensor):
    """Qwen3.5's Gated DeltaNet input projections of ``x`` in one launch; None where the four
    are not MetalLinears of one format or the row count is a prefill's."""
    mods = (qkv, z, b, a)
    if not all(supports(mod) for mod in mods) or len({mod.group_size for mod in mods}) != 1:
        return None
    if any(mod.bias is not None for mod in mods) or x.shape[0] > 16:
        return None
    m = x.shape[0]
    xf = x.contiguous()
    args = (xf, *[t for mod in mods for t in (_words(mod), mod.scales, mod.qbiases)])
    if m <= 2:
        kernel = ak.aff_gdn_in_gemvw
        tag = ""
    else:
        # each projection rounded as MLX rounds it (the beta and alpha projections, 48 outputs, not below 13 rows)
        kernel = ak.aff_gdn_in_mm
        flags = [int(rounds(m, mod.out_features, mod.in_features, mod.group_size, xf.dtype)) for mod in mods]
        args = (*args, *flags)
        tag = "|r" + "".join(map(str, flags))
    key = (f"{kernel.name}|{m}|{'x'.join(str(mod.out_features) for mod in mods)}|{xf.shape[1]}|{str(xf.dtype)[6:]}"
           f"{tag}")
    fn = COMPILER.compiled(kernel, args, key, _gdn_configs(kernel, m), tunable=False)
    return None if fn is None else fn(*args)
