"""Dispatch for transformers' Metal affine linears (``MetalLinear``, the format of mlx-lm's
4-bit checkpoints) to the kernels in ``affine_kernels``: a kernel and a config per row count,
compiled once per shape.

- one or two rows: ``aff_gemvw`` (a lane per code word);
- 3 to 127 rows: ``aff_mm`` (matrix units, float32 operands), exact row counts up to 16;
- 128 rows and more (prefill): ``aff_mm_h`` (operands in x's dtype, float32 accumulation).

``affine_matmul_pair`` and ``affine_gdn_input`` run two or four weights that read one input in
one launch.  Each returns None where it does not apply (another bit width or group size), and
the caller keeps transformers' own forward.  Configs come from ``_runtime`` (this device's
tables, runtime autotuning, else the defaults below), keyed ``"<kernel>|<row bucket>|<N>|<K>"``.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

import helion

from . import affine_kernels as ak
from ._runtime import Compiler, ConfigTables

F32 = torch.float32
GROUPS = (32, 64, 128)
PREFILL_MIN_ROWS = 128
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


def kernel_for(rows: int, dtype: torch.dtype):
    if rows <= 2:
        return ak.aff_gemvw
    if rows >= PREFILL_MIN_ROWS and dtype in (torch.bfloat16, torch.float16):
        return ak.aff_mm_h
    return ak.aff_mm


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


def affine_matmul(mod, x: torch.Tensor) -> torch.Tensor | None:
    """``x [M, K] @ W.T`` for a MetalLinear ``mod``; None if no kernel covers it."""
    if not supports(mod):
        return None
    xf, m, mb, rows = _rows(x)
    kernel = kernel_for(mb, xf.dtype)
    args = (xf, _words(mod), mod.scales, mod.qbiases)
    n, k = mod.out_features, mod.in_features
    fn = COMPILER.compiled(kernel, args, _key(kernel, mb, n, k, xf.dtype), _defaults(kernel, mb, n, k),
                           memo=(rows, xf.dtype))
    if fn is None:
        return None
    out = fn(*args)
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


def affine_matmul_pair(m1, m2, x: torch.Tensor):
    """``(x @ W1.T, x @ W2.T)`` for two MetalLinears of one format on one input, in one launch;
    None where it does not apply (a prefill keeps each matmul's own tiles)."""
    if not (supports(m1) and supports(m2)) or m1.group_size != m2.group_size or m1.in_features != m2.in_features:
        return None
    if x.shape[0] > PAIR_MAX_ROWS:
        return None
    xf, m, mb, rows = _rows(x)
    single = kernel_for(mb, xf.dtype)
    kernel = ak.aff_gemvw_pair if single is ak.aff_gemvw else ak.aff_mm_pair
    n1, n2, k = m1.out_features, m2.out_features, m1.in_features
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
        return None
    y1, y2 = fn(*args)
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
    kernel = ak.aff_gdn_in_gemvw if m <= 2 else ak.aff_gdn_in_mm
    xf = x.contiguous()
    args = (xf, *[t for mod in mods for t in (_words(mod), mod.scales, mod.qbiases)])
    key = f"{kernel.name}|{m}|{'x'.join(str(mod.out_features) for mod in mods)}|{xf.shape[1]}|{str(xf.dtype)[6:]}"
    fn = COMPILER.compiled(kernel, args, key, _gdn_configs(kernel, m), tunable=False)
    return None if fn is None else fn(*args)
