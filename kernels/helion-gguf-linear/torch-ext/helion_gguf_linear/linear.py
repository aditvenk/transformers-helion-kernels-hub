"""Dispatch a GGUF matmul to the Helion kernel for its quant type and row count.

Two layouts of the K-quant weights:

- the GGUF blocks as transformers keeps them (``gguf_matmul``, kernels in ``gguf_kernels``);
- the split layout (``split_matmul``, kernels in ``split_kernels``): the blocks repacked once,
  exactly, into planes of codes and of decoded scales (``split_kernels.repack``), which the
  kernels read with wide, aligned loads.  ``repack_weights`` repacks a model's weights.

Kernels are compiled per shape (static shapes).  Row counts up to 16 compile for their exact
count; more rows are padded up to a bucket (multiples of 16 up to 64, then powers of two) and
the padded rows' outputs dropped.  Configs come from ``_runtime`` (this device's tables, runtime
autotuning, else the defaults below), keyed ``"<kernel>|<row bucket>|<N>|<K>"``.

Operand precision of the split layout's kernels (``HELION_HUB_GGUF_PRECISION``): ``llamacpp``
(the default) computes what llama.cpp's Metal kernels compute for these types (release b13311):
up to 16 rows its mat-vec and few-row matrix kernels multiply float32 activations by the weight
dequantized to float32; past 16 rows its matrix-matrix kernels dequantize the weight to float16
and multiply it by activations held to a 10-bit mantissa, accumulating in float32
(``split_kernels.MM_H``).  On an M5 that kernel hands its float32 activations to matmul2d with
relaxed precision, which truncates them to TF32 (10-bit mantissa, rounded toward zero, float32's
exponent range: measured); on GPUs without the tensor API it stages them as float16.  Here they
are rounded to float16 on every GPU: on an M5 the same mantissa, rounded to nearest, within
float16's range (``bench/linear_input_range.py`` checks real models' inputs against it).
``float32``: float32 operands at every row count.  The GGUF blocks' kernels (``split=False``)
keep float32 operands.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn.functional as F

import helion

from . import gguf_kernels as gk
from . import split_kernels as sk
from ._runtime import Compiler, ConfigTables

F32 = torch.float32
TABLES = ConfigTables("helion-gguf-linear", Path(__file__).resolve().parent)
COMPILER = Compiler(TABLES)

#: per quant type: one-row GEMV and its default (block_n, threads_n, warps), two-row GEMV,
#: matrix-unit kernel, and the word dtype the blocks are viewed as.
_KERNELS = {
    gk.Q4_K: (gk.q4k_gemv2, (4, 2, 2), gk.q4k_gemv, gk.q4k_mm2, torch.int32),
    gk.Q5_K: (gk.q5k_gemv2, (8, 8, 8), gk.q5k_gemv, gk.q5k_mm, torch.int32),
    gk.Q6_K: (gk.q6k_gemv2, (4, 2, 2), gk.q6k_gemv, gk.q6k_mm, torch.int16),
}
GEMV_MAX = 2
#: rows up to which the split layout's SIMT GEMV runs (above: the matrix-unit kernel)
SPLIT_GEMV_MAX = 2
PRECISIONS = ("llamacpp", "float32")
PRECISION = os.environ.get("HELION_HUB_GGUF_PRECISION", "llamacpp").strip().lower() or "llamacpp"
if PRECISION not in PRECISIONS:
    raise ValueError(f"HELION_HUB_GGUF_PRECISION={PRECISION!r}: expected one of {PRECISIONS}")
#: the fewest rows llama.cpp multiplies in float16 (its matrix-matrix kernels; fewer rows take its
#: mat-vec and few-row kernels, in float32)
F16_MIN_ROWS = 17
PAIR_MAX_ROWS = 64


def bucket(m: int) -> int:
    if m <= 2:
        return m
    if m <= 8:
        return 4 if m <= 4 else 8
    if m <= 64:
        return (m + 15) // 16 * 16
    return 1 << (m - 1).bit_length()


def supports(ggml_type: int) -> bool:
    return ggml_type in _KERNELS


def _pad_rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    if rows != x.shape[0]:
        x = F.pad(x, (0, 0, 0, rows - x.shape[0]))
    return x.contiguous()


# ------------------------------------------------------------------------------- GGUF blocks
def _pick(ggml_type: int, mb: int):
    """The kernel for a row bucket and its default config."""
    gemv1, (bn, tn, nw), gemv2, mm_kernel, _ = _KERNELS[ggml_type]
    if mb == 1:
        return gemv1, helion.Config(block_sizes=[32, 1, bn], num_threads=[32, 1, tn], num_warps=nw)
    if mb <= GEMV_MAX:
        return gemv2, helion.Config(block_sizes=[32, mb, 8], num_threads=[32, 1, 8], num_warps=8)
    bm = 8 if mb <= 8 else (16 if mb <= 64 else 32)
    if mm_kernel is gk.q4k_mm2:
        return mm_kernel, helion.Config(block_sizes=[bm, 32], num_warps=4, metal_matmul="fragment")
    return mm_kernel, helion.Config(block_sizes=[bm, 32, 32], num_warps=4, metal_matmul="fragment")


def gguf_matmul(blocks: torch.Tensor, x: torch.Tensor, ggml_type: int, out_features: int):
    """x [M, K] @ W.T for W the GGUF blocks [N, bytes] uint8 -> [M, N] float32; None for a
    quant type without a kernel."""
    if ggml_type not in _KERNELS:
        return None
    m = x.shape[0]
    mb = bucket(m)
    w = blocks.view(_KERNELS[ggml_type][4])
    xf = _pad_rows(x if x.dtype == F32 else x.to(F32), mb)
    kernel, default = _pick(ggml_type, mb)
    key = f"{kernel.name}|{mb}|{w.shape[0]}|{xf.shape[1]}"
    fn = COMPILER.compiled(kernel, (xf, w), key, [default])
    out = fn(xf, w)
    return out[:m] if mb != m else out


# ------------------------------------------------------------------------------ split layout
def split_kernel(ggml_type: int, mb: int):
    """The split-layout kernel for a row bucket: GEMV at one row, the two-row GEMV at two,
    matrix-unit tiles above, with float16 operands past 16 rows (``PRECISION``; a bucket is
    past 16 exactly when its rows are)."""
    gemv_k, mm_k, _ = sk.KERNELS[ggml_type]
    if mb == 1:
        return gemv_k
    if mb <= SPLIT_GEMV_MAX:
        return sk.GEMV2[ggml_type]
    if PRECISION == "llamacpp" and mb >= F16_MIN_ROWS:
        return sk.MM_H[ggml_type]
    return mm_k


#: The float16 kernels' tile past 64 rows: 128 rows over 4 SIMD groups (32 each) by 32 columns, 64
#: deep, the column tiles walked first, each K tile of the dequantized weight built once into a
#: threadgroup tile all 4 SIMD groups read (``metal_fragment_share``), as llama.cpp's and MLX's
#: neural-accelerator kernels build theirs once per threadgroup.  On an M5 Max it ran q4s_mm_h at
#: 55-60 TFLOP/s and q6s_mm_h at 49-54 (512 and 2048 rows of Llama 3.1 8B's MLP), where quick runtime
#: autotuning, which does not seed shared tiles, had picked unshared tiles at 32-50.
SHARED_TILE = helion.Config(block_sizes=[128, 32, 64], loop_orders=[[1, 0]], metal_matmul="fragment",
                            metal_fragment_row_split=4, metal_fragment_share=True)


def split_configs(kernel, mb: int) -> list:
    """The default configs for a row bucket, in order (the shared tile first past 64 rows)."""
    if kernel.name.endswith("_mm_h") and mb > 64:
        return [SHARED_TILE, split_config(kernel, mb)]
    return [split_config(kernel, mb)]


def split_config(kernel, mb: int) -> helion.Config:
    if kernel.name.endswith("_gemvw"):
        # a lane per code word: 64 lanes along K, 2 rows of W per thread at one row of x, 8 at two
        return helion.Config(block_sizes=[64, mb, 2 if mb == 1 else 8], num_threads=[64, 1, 2], num_warps=4)
    if kernel.name.endswith("_gemv"):
        return helion.Config(block_sizes=[32, mb, 4], num_threads=[32, 1, 2], num_warps=2)
    if mb <= 64:
        return helion.Config(block_sizes=[16, 32 if mb > 16 else 16, 128], num_warps=8, metal_matmul="fragment")
    return helion.Config(block_sizes=[32, 32, 32], num_warps=4, metal_matmul="fragment")


def _split_args(split: dict, x: torch.Tensor, ggml_type: int):
    names = sk.KERNELS[ggml_type][2]
    ts = [split[nm] for nm in names]
    m = x.shape[0]
    mb = bucket(m)
    kernel = split_kernel(ggml_type, mb)
    want = torch.float16 if kernel.name.endswith("_mm_h") else F32
    # few rows compile for their exact count (the bucket's config; tiles mask the rest)
    rows = m if m <= 16 else mb
    xf = _pad_rows(x if x.dtype == want else x.to(want), rows)
    return kernel, xf, ts, m, mb, rows


def split_matmul(split: dict, x: torch.Tensor, ggml_type: int, memo: dict | None = None) -> torch.Tensor:
    """x [M, K] @ W.T for W repacked into the split layout (``split_kernels.repack``).  ``memo``
    (the caller's, one per weight) keeps what a row count's dispatch found (the compiled kernel,
    its arguments), so that a repeated call (a decode step's) goes straight to the kernel."""
    m = x.shape[0]
    if memo is not None and (hit := memo.get((m, x.dtype, x.device, PRECISION))) is not None:
        fn, ts, want, rows = hit
        out = fn(_pad_rows(x if x.dtype == want else x.to(want), rows), *ts)
        return out[:m] if rows != m else out
    kernel, xf, ts, m, mb, rows = _split_args(split, x, ggml_type)
    n = ts[0].shape[0]
    key = f"{kernel.name}|{mb}|{n}|{xf.shape[1]}"
    fn = COMPILER.compiled(kernel, (xf, *ts), key, lambda: split_configs(kernel, mb), memo=rows)
    out = fn(xf, *ts)
    if memo is not None:
        memo[(m, x.dtype, x.device, PRECISION)] = (fn, tuple(ts), xf.dtype, rows)
    return out[:m] if rows != m else out


def dense_matmul(mod, x: torch.Tensor, memo: dict | None = None) -> torch.Tensor:
    """x [M, K] @ W.T for a GgufLinear kept dense (``helion_dense``: the small Q8_0 projections,
    float32) on ``split_kernels.dense_mm``, at llama.cpp's precision for Q8_0 (``PRECISION``): float32
    operands up to 16 rows (its mat-vec kernels), the weight and x rounded to float16 past 16 rows
    (its matrix-matrix kernel dequantizes Q8_0 to half).  ``memo``: as ``split_matmul``'s."""
    m = x.shape[0]
    if memo is not None and (hit := memo.get((m, x.dtype, x.device, PRECISION))) is not None:
        fn, w, want, rows = hit
        out = fn(_pad_rows(x if x.dtype == want else x.to(want), rows), w)
        return out[:m] if rows != m else out
    mb = bucket(m)
    rows = m if m <= 16 else mb
    want = torch.float16 if PRECISION == "llamacpp" and mb >= F16_MIN_ROWS else F32
    w = mod.helion_dense
    if want == torch.float16:
        w = mod.__dict__.get("helion_dense16")
        if w is None:
            w = mod.helion_dense16 = mod.helion_dense.half()
    xf = _pad_rows(x if x.dtype == want else x.to(want), rows)
    kernel = sk.dense_mm
    key = f"{kernel.name}|{mb}|{w.shape[0]}|{w.shape[1]}|{str(want)[6:]}"
    fn = COMPILER.compiled(kernel, (xf, w), key, lambda: [split_config(sk.q4s_mm, mb)], memo=rows)
    out = fn(xf, w)
    if memo is not None:
        memo[(m, x.dtype, x.device, PRECISION)] = (fn, w, want, rows)
    return out[:m] if rows != m else out


ROWS = {gk.Q4_K: (gk.q4k_rows, torch.int32), gk.Q6_K: (gk.q6k_rows, torch.int16)}
ROWS_CONFIG = helion.Config(block_sizes=[1, 256], num_warps=8)


def gguf_rows(blocks: torch.Tensor, indices: torch.Tensor, ggml_type: int) -> torch.Tensor | None:
    """Rows ``indices`` of GGUF blocks [N, bytes per row] (uint8, MPS) of ``ggml_type``,
    dequantized as llama.cpp does: float32 [len(indices), K]; ``None`` for a type without a rows
    kernel or a call outside the kernel's domain (CPU, other index shapes, an unaligned row)."""
    entry = ROWS.get(ggml_type)
    if entry is None or blocks.device.type != "mps" or indices.dim() != 1 or not blocks.is_contiguous():
        return None
    kernel, word = entry
    if blocks.size(1) % word.itemsize:
        return None
    w = blocks.view(word)
    idx = indices.to(torch.int64)
    fn = COMPILER.compiled(kernel, (w, idx), f"{kernel.name}|{w.size(1)}", [ROWS_CONFIG], tunable=False)
    return fn(w, idx) if fn else None


def pair_config(kernel, config: dict | helion.Config) -> list[helion.Config]:
    """Configs for a two-root kernel (``split_kernels.PAIRS``) from one root's config, most
    faithful first: each root takes the config's tiles.  A word-lane kernel declares its two
    ``register_block_size`` blocks before the roots' tiles."""
    c = dict(config)
    bs, nt = list(c["block_sizes"]), c.get("num_threads")
    if kernel.name.endswith("_gemvw_pair"):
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


def split_matmul_pair(s1: dict, s2: dict, x: torch.Tensor, ggml_type: int, memo: dict | None = None):
    """``(x @ W1.T, x @ W2.T)`` for two split-layout weights of one type, in one launch
    (``split_kernels.PAIRS``); None when the type has no pair kernel or the row count takes
    another path (a prompt keeps each matmul's own tiles).  ``memo``: as ``split_matmul``'s, one
    per pair of weights."""
    kernels = sk.PAIRS.get(ggml_type)
    m = x.shape[0]
    if kernels is None or m > PAIR_MAX_ROWS:
        return None
    if memo is not None and (hit := memo.get((m, x.dtype, x.device, PRECISION))) is not None:
        if hit is False:
            return None
        fn, tail, want, rows = hit
        y1, y2 = fn(_pad_rows(x if x.dtype == want else x.to(want), rows), *tail)
        return (y1[:m], y2[:m]) if rows != m else (y1, y2)
    single, xf, ts1, m, mb, rows = _split_args(s1, x, ggml_type)
    if single.name.endswith("_mm_h") or single.name.endswith("_gemv"):
        if memo is not None:
            memo[(m, x.dtype, x.device, PRECISION)] = False
        return None
    kernel = kernels[0] if single.name.endswith("_gemvw") else kernels[1]
    names = sk.KERNELS[ggml_type][2]
    ts2 = [s2[nm] for nm in names]
    n1, n2, k = ts1[0].shape[0], ts2[0].shape[0], xf.shape[1]
    # the pair takes the tiles of its wider root: tuned (or autotuned now) on that root alone
    wide = (ts1 if n1 >= n2 else ts2)
    base = COMPILER.tune_pair_base(single, (xf, *wide), f"{single.name}|{mb}|{max(n1, n2)}|{k}")
    candidates = (pair_config(kernel, base) if base is not None else []) + pair_config(kernel, split_config(single, mb))
    args = (xf, *ts1, *ts2)
    fn = COMPILER.compiled(kernel, args, f"{kernel.name}|{rows}|{n1}|{n2}|{k}", candidates, tunable=False)
    if fn is None:
        if memo is not None:
            memo[(m, x.dtype, x.device, PRECISION)] = False
        return None
    y1, y2 = fn(*args)
    if memo is not None:
        memo[(m, x.dtype, x.device, PRECISION)] = (fn, args[1:], xf.dtype, rows)
    return (y1[:m], y2[:m]) if rows != m else (y1, y2)


def _gdn_configs(kernel, m: int) -> list[helion.Config]:
    """Configs for ``split_kernels.gdn_in_*``: word-lane roots share a lane layout, matrix-unit
    roots run their SIMD groups along K."""
    if kernel.name == "gdn_in_gemvw":
        tn = 2 if m == 1 else 8
        return [helion.Config(block_sizes=[64] * 4 + [m, tn] * 4, num_threads=[64] * 4 + [1, 2] * 4, num_warps=4)]
    return [helion.Config(block_sizes=[16, 16, 128, 16, 32, 128, 16, 16, 128, 16, 16, 128],
                          num_threads=[1, 1, 32] * 4, num_warps=nw, metal_matmul="fragment") for nw in (8, 16)]


def gdn_input(qkv, z, b, a, x: torch.Tensor):
    """Qwen3.5's Gated DeltaNet input projections of ``x`` (``qkv`` Q5_K, ``z`` Q4_K, ``b`` and
    ``a`` with float32 ``helion_dense`` weights) in one launch; None where they don't fit it."""
    s1, s2 = getattr(qkv, "helion_split", None), getattr(z, "helion_split", None)
    wb, wa = getattr(b, "helion_dense", None), getattr(a, "helion_dense", None)
    if s1 is None or s2 is None or wb is None or wa is None or qkv.ggml_type != sk.Q5_K or z.ggml_type != sk.Q4_K:
        return None
    if any(getattr(mod, "input_permutation", None) is not None or getattr(mod, "bias", None) is not None
           for mod in (qkv, z, b, a)):
        return None
    m = x.shape[0]
    if m > 16:
        return None
    kernel = sk.gdn_in_gemvw if m <= SPLIT_GEMV_MAX else sk.gdn_in_mm
    xf = (x if x.dtype == F32 else x.to(F32)).contiguous()
    args = (xf, s1["lo"], s1["hi"], s1["sm"], s1["dd"], s2["lo"], s2["sm"], s2["dd"], wb, wa)
    key = f"{kernel.name}|{m}|{'x'.join(str(t.shape[0]) for t in (s1['lo'], s2['lo'], wb, wa))}|{xf.shape[1]}"
    fn = COMPILER.compiled(kernel, args, key, _gdn_configs(kernel, m), tunable=False)
    return None if fn is None else fn(*args)


def repack_weights(model) -> int:
    """Repack every Q4_K/Q5_K/Q6_K ``GgufLinear`` weight of ``model`` into the split layout,
    one module at a time, freeing the GGUF blocks; small Q8_0 projections (Qwen3.5's Gated
    DeltaNet's beta and alpha) are kept as float32 too.  Returns the count repacked."""
    from transformers.integrations.gguf.utils import GgufLinear as HFGgufLinear

    count = 0
    for mod in model.modules():
        if not isinstance(mod, HFGgufLinear):
            continue
        if mod.ggml_type == 8 and mod.out_features <= 64 and getattr(mod, "helion_dense", None) is None:
            mod.helion_dense = sk.q8_0_dense(mod.weight.data.view(mod.out_features, -1))
        if mod.ggml_type in sk.KERNELS and getattr(mod, "helion_split", None) is None:
            mod.helion_split = sk.repack(mod.weight.data, mod.ggml_type)
            mod.weight.data = torch.empty(0, dtype=mod.weight.dtype, device=mod.weight.device)
            count += 1
            if count % 32 == 0:
                torch.mps.synchronize()
                torch.mps.empty_cache()
    torch.mps.synchronize()
    torch.mps.empty_cache()
    return count
