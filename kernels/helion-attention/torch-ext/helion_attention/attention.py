"""Helion flash attention for transformers' attention interface.

GQA is folded into the rows: the ``G = H / HKV`` query heads sharing a key/value head are
stacked with the tokens into one row axis, token-major (row ``r`` is token ``r // G``), so one
tile of rows reads each key/value tile once for all of them.  Causality comes from positions:
the queries are the last ``T`` of the ``S`` keys, so row ``r`` sees keys
``S - T + r // G - window < j <= S - T + r // G`` (``window`` a sliding window's length, or
all earlier keys without one).  The kernels are compiled for dynamic sizes: one compile serves
every row count and key length; the rows' positions and the softmax scale are computed in the
kernels, so a call launches no host-side preparation.  The strides of the operands' matrix
dims are fixed with ``hl.specialize`` so MPP reads K and V as device views.  Keys and values may
be float16 beside float32 queries (a float16 KV cache, ``kv_cache``): ``attn_decode`` reads them
into float32; ``attn_split`` and ``attn_rows`` round the queries to float16 for the matrix units'
float16 products, accumulated in float32, as llama.cpp's attention does over a float16 cache
(float32 key and value tiles would not fit the matrix-unit staging in threadgroup memory).

- ``attn_rows``: one pass over the keys per tile of rows (prefill: many rows).
- ``attn_split`` + ``attn_combine``: the keys split in chunks across threadgroups, each keeping
  its own running max, sum and accumulator, merged afterwards (verify: few rows, long context).
- ``attn_decode`` + ``attn_merge``: the same split for up to ``DECODE_MAX_ROWS`` rows (one token
  of a GQA group of up to 4 heads), on the vector units: a SIMD group per row, the head dim across
  its lanes, so a row costs no matrix-unit tile rows it does not fill.  Its 64-key chunks are many
  over a long cache; ``attn_merge`` reads a block of chunks at once where ``attn_combine`` (faster
  for ``attn_split``'s fewer, larger chunks) reads one chunk after another.

``helion_attention_forward`` has transformers' attention-interface signature; register it with
``register()`` (``attn_implementation="helion"``) or load this kernel from the Hub with
``attn_implementation="<repo>:helion_attention_forward"``.
"""

from __future__ import annotations

import bisect

import math
from pathlib import Path

import torch

import helion
import helion.language as hl

from ._runtime import Compiler, ConfigTables

F32 = torch.float32
LOG2E = 1.4426950408889634
NO_WINDOW = 1 << 30
TABLES = ConfigTables("helion-attention", Path(__file__).resolve().parent)
COMPILER = Compiler(TABLES)


@helion.kernel(backend="metal", static_shapes=False)
def attn_rows(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, group: int, scale: float, window: int) -> torch.Tensor:
    """q [HKV, R, D]; k, v [HKV, S, D]; ``scale`` the softmax scale times log2(e); ``window`` the
    sliding window (``NO_WINDOW`` for none) -> out [HKV, R, D].  A tile of rows reads only the
    keys its rows see (rounded out to 64-key tiles): causal prefill reads half the keys."""
    hkv, rows, d = q.size()
    s = k.size(1)
    d = hl.specialize(d)
    hkv = hl.specialize(hkv)
    group = hl.specialize(group)
    hl.specialize(q.stride(1))
    hl.specialize(q.stride(2))
    hl.specialize(k.stride(1))
    hl.specialize(k.stride(2))
    hl.specialize(v.stride(1))
    hl.specialize(v.stride(2))
    t = rows // group
    out = torch.empty_like(q)
    for tile_b, tile_m in hl.tile([hkv, rows]):
        m_i = hl.full([tile_b, tile_m], -1e30, dtype=F32)
        l_i = hl.zeros([tile_b, tile_m], dtype=F32)
        acc = hl.zeros([tile_b, tile_m, d], dtype=F32)
        qq = q[tile_b, tile_m, :].to(k.dtype)  # a no-op unless the cache stores another dtype
        qpos = (s - t) + tile_m.index // group  # the last key each row sees
        last = (s - t) + (tile_m.end - 1) // group
        first = (s - t) + tile_m.begin // group
        stop = torch.sym_min(s, (last + 64) // 64 * 64)
        start = torch.sym_max(0, (first - window + 1) // 64 * 64)
        for tile_n in hl.tile(start, stop):
            qk = torch.bmm(qq, k[tile_b, tile_n, :].transpose(1, 2), torch.float32) * scale
            seen = (tile_n.index[None, None, :] <= qpos[None, :, None]) & (
                tile_n.index[None, None, :] > qpos[None, :, None] - window
            )
            qk = torch.where(seen, qk, float("-inf"))
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_b, tile_n, :])
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=False)
def attn_split(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, chunk: int, group: int, scale: float,
               window: int):
    """q [HKV, R, D]; k, v [HKV, S, D]; ``scale`` the softmax scale times log2(e) -> partial acc
    [C, HKV, R, D], max and sum [C, HKV, R] (log2 domain) for the C = ceil(S / chunk) key
    chunks.  A chunk past every row's window leaves its rows at max -1e30 and sum 0."""
    hkv, rows, d = q.size()
    s = k.size(1)
    d = hl.specialize(d)
    hkv = hl.specialize(hkv)
    chunk = hl.specialize(chunk)
    group = hl.specialize(group)
    hl.specialize(q.stride(1))
    hl.specialize(q.stride(2))
    hl.specialize(k.stride(1))
    hl.specialize(k.stride(2))
    hl.specialize(v.stride(1))
    hl.specialize(v.stride(2))
    t = rows // group
    nchunks = (s + chunk - 1) // chunk
    acc_out = torch.empty([nchunks, hkv, rows, d], dtype=F32, device=q.device)
    m_out = torch.empty([nchunks, hkv, rows], dtype=F32, device=q.device)
    l_out = torch.empty([nchunks, hkv, rows], dtype=F32, device=q.device)
    for tile_c, tile_b, tile_m in hl.tile([nchunks, hkv, rows], block_size=[1, None, None]):
        m_i = hl.full([tile_b, tile_m], -1e30, dtype=F32)
        l_i = hl.zeros([tile_b, tile_m], dtype=F32)
        acc = hl.zeros([tile_b, tile_m, d], dtype=F32)
        qq = q[tile_b, tile_m, :].to(k.dtype)  # a no-op unless the cache stores another dtype
        qpos = (s - t) + tile_m.index // group  # the last key each row sees
        for tile_n in hl.tile(tile_c.begin * chunk, torch.sym_min(s, (tile_c.begin + 1) * chunk)):
            qk = torch.bmm(qq, k[tile_b, tile_n, :].transpose(1, 2), torch.float32) * scale
            seen = (tile_n.index[None, None, :] <= qpos[None, :, None]) & (
                tile_n.index[None, None, :] > qpos[None, :, None] - window
            )
            qk = torch.where(seen, qk, float("-inf"))
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_b, tile_n, :])
            m_i = m_ij
        acc_out[tile_c, tile_b, tile_m, :] = acc[None, :, :, :]
        m_out[tile_c, tile_b, tile_m] = m_i[None, :, :]
        l_out[tile_c, tile_b, tile_m] = l_i[None, :, :]
    return acc_out, m_out, l_out


@helion.kernel(backend="metal", static_shapes=False)
def attn_combine(acc: torch.Tensor, m: torch.Tensor, l: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Merge the chunks' partials, one chunk at a time with a running max:
    [C, HKV, R, D], [C, HKV, R] x 2 -> [HKV, R, D], in q's dtype (q is not read)."""
    c, hkv, rows, d = acc.size()
    d = hl.specialize(d)
    hkv = hl.specialize(hkv)
    out = torch.empty_like(q)
    for tile_b, tile_m in hl.tile([hkv, rows]):
        mx = hl.full([tile_b, tile_m], -1e30, dtype=F32)
        den = hl.zeros([tile_b, tile_m], dtype=F32)
        num = hl.zeros([tile_b, tile_m, d], dtype=F32)
        for i in hl.grid(c):
            mc = m[i, tile_b, tile_m]
            new = torch.maximum(mx, mc)
            a = torch.exp2(mx - new)
            wc = torch.exp2(mc - new)
            den = den * a + wc * l[i, tile_b, tile_m]
            num = num * a[:, :, None] + wc[:, :, None] * acc[i, tile_b, tile_m, :]
            mx = new
        out[tile_b, tile_m, :] = (num / den[:, :, None]).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=False)
def attn_decode(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, chunk: int, group: int, scale: float,
                window: int):
    """``attn_split`` for few rows, on the vector units: same arguments and partial results.

    The keys of a chunk are dealt to ``block_w`` slots, each keeping its own running max, sum
    and accumulator, merged at the chunk's end; a key's score reduces over the head dim, which
    the config lays across a SIMD group's lanes.  The default config gives each row its own SIMD
    group and puts the slots in one thread, which the compiler then walks one key after another
    over one set of registers: per key, a dot product across the lanes and one update of the
    row's softmax (MLX's ``sdpa_vector`` in Helion)."""
    hkv, rows, d = q.size()
    s = k.size(1)
    d = hl.specialize(d)
    hkv = hl.specialize(hkv)
    rows = hl.specialize(rows)
    chunk = hl.specialize(chunk)
    group = hl.specialize(group)
    hl.specialize(q.stride(1))
    hl.specialize(q.stride(2))
    hl.specialize(k.stride(1))
    hl.specialize(k.stride(2))
    hl.specialize(v.stride(1))
    hl.specialize(v.stride(2))
    t = rows // group
    nchunks = (s + chunk - 1) // chunk
    acc_out = torch.empty([nchunks, hkv, rows, d], dtype=F32, device=q.device)
    m_out = torch.empty([nchunks, hkv, rows], dtype=F32, device=q.device)
    l_out = torch.empty([nchunks, hkv, rows], dtype=F32, device=q.device)
    block_w = hl.register_block_size(1, 64)
    for tile_c, tile_b, tile_m in hl.tile([nchunks, hkv, rows], block_size=[1, 1, None]):
        qq = q[tile_b, tile_m, :].to(F32) * scale
        qpos = (s - t) + tile_m.index // group  # the last key each row sees
        m_i = hl.full([tile_b, tile_m, block_w], -1e30, dtype=F32)
        l_i = hl.zeros([tile_b, tile_m, block_w], dtype=F32)
        acc = hl.zeros([tile_b, tile_m, block_w, d], dtype=F32)
        for tile_n in hl.tile(tile_c.begin * chunk, torch.sym_min(s, (tile_c.begin + 1) * chunk), block_size=block_w):
            kk = k[tile_b, tile_n, :].to(F32)
            vv = v[tile_b, tile_n, :].to(F32)
            qk = torch.sum(qq[:, :, None, :] * kk[:, None, :, :], -1)
            seen = (tile_n.index[None, None, :] <= qpos[None, :, None]) & (
                tile_n.index[None, None, :] > qpos[None, :, None] - window
            )
            qk = torch.where(seen, qk, float("-inf"))
            m_new = torch.maximum(m_i, qk)
            p = torch.exp2(qk - m_new)
            alpha = torch.exp2(m_i - m_new)
            l_i = l_i * alpha + p
            acc = acc * alpha[:, :, :, None] + p[:, :, :, None] * vv[:, None, :, :]
            m_i = m_new
        mx = torch.amax(m_i, -1)
        corr = torch.exp2(m_i - mx[:, :, None])
        acc_out[tile_c, tile_b, tile_m, :] = torch.sum(acc * corr[:, :, :, None], 2)[None, :, :, :]
        m_out[tile_c, tile_b, tile_m] = mx[None, :, :]
        l_out[tile_c, tile_b, tile_m] = torch.sum(l_i * corr, -1)[None, :, :]
    return acc_out, m_out, l_out


@helion.kernel(backend="metal", static_shapes=False)
def attn_merge(acc: torch.Tensor, m: torch.Tensor, l: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Merge the chunks' partials: [C, HKV, R, D], [C, HKV, R] x 2 -> [HKV, R, D] in q's dtype (q is
    not read).  A block of chunks at a time, its loads issued together: a merge chunk after chunk
    waits on each chunk's loads in turn."""
    c, hkv, rows, d = acc.size()
    d = hl.specialize(d)
    hkv = hl.specialize(hkv)
    out = torch.empty_like(q)
    for tile_b, tile_m, tile_d in hl.tile([hkv, rows, d], block_size=[1, 1, None]):
        mx = hl.full([tile_b, tile_m], -1e30, dtype=F32)
        den = hl.zeros([tile_b, tile_m], dtype=F32)
        num = hl.zeros([tile_b, tile_m, tile_d], dtype=F32)
        for tile_c in hl.tile(c):
            mc = m[tile_c, tile_b, tile_m]
            new = torch.maximum(mx, torch.amax(mc, 0))
            a = torch.exp2(mx - new)
            w = torch.exp2(mc - new[None, :, :])
            den = den * a + torch.sum(w * l[tile_c, tile_b, tile_m], 0)
            num = num * a[:, :, None] + torch.sum(w[:, :, :, None] * acc[tile_c, tile_b, tile_m, tile_d], 0)
            mx = new
        out[tile_b, tile_m, tile_d] = (num / den[:, :, None]).to(out.dtype)
    return out


NATIVE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _rows(t: torch.Tensor) -> torch.Tensor:
    """``t`` [H, S, D] as the kernels read it: each head's rows contiguous.  A view of the first ``S`` slots of a
    longer cache buffer qualifies and is read in place (its stride over heads is not compiled in); anything else is
    copied."""
    if t.stride(-1) == 1 and t.stride(-2) == t.shape[-1]:
        return t
    return t.contiguous()
SPLIT_MAX_ROWS = 96  # split-KV up to this many rows (16 tokens x 6 heads)


def _spec(a) -> tuple:
    # what a dynamic kernel specializes on: 0/1 sizes, hl.specialize'd sizes and int arguments
    if isinstance(a, torch.Tensor):
        return (tuple(min(d, 2) for d in a.shape[:-1]) + (a.shape[-1],), a.dtype)
    return a if isinstance(a, int) else type(a).__name__


# Upper bounds of the cached-length buckets a config key names. The best tiles and splits over 300
# keys are not those over 4000, and a config tuned over the first decode token served every context,
# so each bucket keeps a config of its own, tuned at its top length whichever length comes first.
KV_BUCKETS = (256, 1024, 4096, 16384)


def kv_bucket(s: int) -> str:
    """The key suffix of ``s`` keys (cached and new): ``|s256``, ``|s1024``, ``|s4096``, ``|s16384`` or
    ``|slarge``."""
    return "|s" + next((str(b) for b in KV_BUCKETS if s <= b), "large")


def tune_length(s: int) -> int:
    """The keys' length the config of ``s`` keys' bucket is tuned at: the bucket's top (256, 1024, 4096,
    16384), where its decode time goes; ``|slarge`` at the call's own ``s``."""
    return next((b for b in KV_BUCKETS if s <= b), s)


def padded(t: torch.Tensor, n: int) -> torch.Tensor:
    """``t`` [H, S, D] (keys or values) continued to ``n`` rows with random values in its dtype, rows
    contiguous as the kernels read them: synthetic keys and values to tune a bucket's config on."""
    if t.shape[1] >= n:
        return t
    out = torch.randn(t.shape[0], n, t.shape[2], device=t.device).to(t.dtype)
    out[:, : t.shape[1]] = t
    return out


def _compiled(kernel, args, key, default, hkv, s, fallback=None, tune_args=None):
    """The compiled kernel for ``args``.  ``key`` is the shape's key without its cached-length bucket; ``s``
    keys pick the bucket.  A table entry for the bucket comes first; an entry without a bucket (tables written
    before buckets existed) serves every bucket, as a stored config (nothing is tuned for it); ``fallback``: a
    table key whose config to try before ``default`` when neither exists (the same shape with keys and values in
    the queries' dtype, for a float16 cache); ``tune_args`` builds the arguments a bucket is tuned on (at its
    ``tune_length``)."""
    # the kernels specialize on the key/value heads, which neither the key nor _spec records
    memo = (hkv, *(_spec(a) for a in args))
    bucketed = key + kv_bucket(s)
    if TABLES.get(bucketed) is None and TABLES.get(key) is not None:
        return COMPILER.compiled(kernel, args, bucketed, [TABLES.get(key), default], memo=memo, tunable=False)
    stored = (TABLES.get(fallback + kv_bucket(s)) or TABLES.get(fallback)) if fallback else None
    return COMPILER.compiled(kernel, args, bucketed, [stored, default] if stored else [default], memo=memo,
                             tune_args=tune_args)


def split_plan(rows: int, s: int, d: int, g: int, dtype: torch.dtype) -> tuple[int, dict]:
    """Key chunk and ``attn_split`` config for ``rows`` query rows over ``s`` keys."""
    bm = 8 if rows <= 8 else (16 if rows <= 16 else 32)
    nw = 4 if rows <= 8 else 8
    if rows <= 8:
        chunk, bn = (64 if s <= 2048 else 256), 64
    else:
        chunk, bn = (64 if s <= 2048 and rows <= 48 else 128), 32
    return chunk, {"block_sizes": [1, bm, bn], "num_warps": nw, "metal_matmul": "mpp"}


DECODE_MAX_ROWS = 4  # attn_decode up to here: beyond it attn_split fills its 8-row matrix-unit tiles
DECODE_CHUNK = 64
MERGE_CONFIG = {"block_sizes": [32, 16], "num_warps": 4}


def _blocked_slices() -> dict:
    """``metal_blocked_slices`` where this Helion has it: each thread holds consecutive elements of the head dim,
    which its masked key loads then read together (1.02x on a Llama 3.1 8B one-token forward over 4096 keys)."""
    try:
        from helion._compiler.metal.search_surface import METAL_BLOCKED_SLICES
    except ImportError:
        return {}
    return {METAL_BLOCKED_SLICES: True}


DECODE_EXTRA = _blocked_slices()


def decode_plan(rows: int) -> tuple[int, dict]:
    """Key chunk and ``attn_decode`` config: a SIMD group per row, the slots walked in one thread."""
    bm = 1 << (rows - 1).bit_length()
    return DECODE_CHUNK, {"block_sizes": [8, bm], "num_threads": [1, bm], "num_warps": bm, **DECODE_EXTRA}


# One-token decode calls' dispatch, by what decides it: the shapes, dtypes, device, window and scale, the
# cached-length bucket (which config), the key chunk, and the 0/1 specializations of the compiled kernels' sizes (one
# key or more, one chunk or more: the merge kernel compiled for a single chunk reads only that chunk).  The compiled
# partial and merge kernels and their scalar arguments.
_DECODE_MEMO: dict[tuple, tuple] = {}


def _decode_chunk(rows: int, s: int, d: int, g: int, dtype: torch.dtype) -> int:
    """The key chunk a one-token call with ``rows`` query rows over ``s`` keys splits the keys into."""
    return DECODE_CHUNK if rows <= DECODE_MAX_ROWS else split_plan(rows, s, d, g, dtype)[0]


def gqa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, window: int = 0) -> torch.Tensor:
    """q [H, T, D], k/v [HKV, S, D] (causal, the queries are the last T keys; ``window`` > 0 a
    sliding window) -> [T, H, D]."""
    h, t, d = q.shape
    hkv, s, _ = k.shape
    fast = None
    if t == 1 and h // hkv <= SPLIT_MAX_ROWS:
        chunk = _decode_chunk(h // hkv, s, d, h // hkv, q.dtype)
        fast = (h, d, hkv, q.dtype, k.dtype, v.dtype, q.device, window, scale, min(s, 2), chunk,
                min(-(-s // chunk), 2), bisect.bisect_left(KV_BUCKETS, s))
        if (hit := _DECODE_MEMO.get(fast)) is not None:
            part, merge, chunk, g, sc, win = hit
            qr = q.view(hkv, g, d)
            acc, m, l = part(qr, k, v, chunk, g, sc, win)
            return merge(acc, m, l, qr).view(1, h, d)
    g = h // hkv
    rows = t * g
    qr = q.view(hkv, g, d) if t == 1 else q.view(hkv, g, t, d).permute(0, 2, 1, 3).reshape(hkv, rows, d)
    sc = scale * LOG2E
    win = window if window and window > 0 else NO_WINDOW
    dt = str(q.dtype).removeprefix("torch.")
    kv = "" if k.dtype == q.dtype else "|kv" + str(k.dtype).removeprefix("torch.")  # a float16 cache
    n = tune_length(s)

    def synthetic(*rest):
        # the call's queries over keys and values continued to the bucket's tune length
        return lambda: (qr, padded(k, n), padded(v, n), *rest)

    if rows <= DECODE_MAX_ROWS or rows <= SPLIT_MAX_ROWS:
        if rows <= DECODE_MAX_ROWS:
            chunk, cfg = decode_plan(rows)
            tag = f"rows{rows}|d{d}|g{g}|c{chunk}|{dt}"  # rows exactly: attn_decode specializes on them
            parts, merge = (attn_decode, f"attn_decode|{tag}{kv}", None), (attn_merge, f"attn_merge|d{d}|{dt}",
                                                                         MERGE_CONFIG)
        else:
            chunk, cfg = split_plan(rows, s, d, g, q.dtype)
            tag = f"rows{cfg['block_sizes'][1]}|d{d}|g{g}|c{chunk}|{dt}"
            parts = (attn_split, f"attn_split|{tag}{kv}", f"attn_split|{tag}" if kv else None)
            merge = (attn_combine, f"attn_combine|{tag}", {"block_sizes": [1, 1], "num_warps": 4})
        tune_parts = synthetic(chunk, g, sc, win)
        part = _compiled(parts[0], (qr, k, v, chunk, g, sc, win), parts[1], cfg, hkv, s, fallback=parts[2],
                         tune_args=tune_parts)
        acc, m, l = part(qr, k, v, chunk, g, sc, win)
        # the merge is tuned on the partial results of the synthetic keys' chunks
        merge_fn = _compiled(merge[0], (acc, m, l, qr), merge[1], merge[2], hkv, s,
                             tune_args=lambda: (*part(*tune_parts()), qr))
        out = merge_fn(acc, m, l, qr)
        if fast is not None and part is not None and merge_fn is not None:
            _DECODE_MEMO[fast] = (part, merge_fn, chunk, g, sc, win)
    else:
        key = f"attn_rows|d{d}|g{g}|{dt}"
        out = _compiled(attn_rows, (qr, k, v, g, sc, win), key + kv,
                        {"block_sizes": [1, 16, 64], "num_warps": 8, "metal_matmul": "mpp"}, hkv, s,
                        fallback=key if kv else None, tune_args=synthetic(g, sc, win))(qr, k, v, g, sc, win)
    if t == 1:
        return out.view(1, h, d)
    return out.view(hkv, t, g, d).permute(1, 0, 2, 3).reshape(t, h, d)


@helion.kernel(backend="metal", static_shapes=False)
def kv_write(k: torch.Tensor, v: torch.Tensor, kb: torch.Tensor, vb: torch.Tensor) -> None:
    """New keys and values k, v [HKV, T, D] into kb, vb [HKV, T, D] (views of a cache's buffers), each in its
    destination's dtype: the two copies (and casts) of a cache update in one launch."""
    h, t, d = k.size()
    d = hl.specialize(d)
    for tile_h, tile_t in hl.tile([h, t]):
        kb[tile_h, tile_t, :] = k[tile_h, tile_t, :].to(kb.dtype)
        vb[tile_h, tile_t, :] = v[tile_h, tile_t, :].to(vb.dtype)


# kv_write's compiled kernel by the shapes' specialization and the dtypes
_WRITE_MEMO: dict[tuple, object] = {}


def write_kv(k: torch.Tensor, v: torch.Tensor, kb: torch.Tensor, vb: torch.Tensor) -> bool:
    """``kb.copy_(k); vb.copy_(v)`` for [1, HKV, T, D] tensors in one ``kv_write`` launch (the last dim contiguous
    in all four); False where it does not apply (the caller copies)."""
    if k.dim() != 4 or k.shape[0] != 1 or k.shape != v.shape or kb.shape != k.shape or vb.shape != v.shape \
            or not k.is_mps or k.stride(-1) != 1 or v.stride(-1) != 1 or kb.stride(-1) != 1 or vb.stride(-1) != 1:
        return False
    args = (k[0], v[0], kb[0], vb[0])
    fast = (_spec(args[0]), k.dtype, v.dtype, kb.dtype, vb.dtype)
    fn = _WRITE_MEMO.get(fast)
    if fn is None:
        d = k.shape[-1]
        key = f"kv_write|d{d}|{str(k.dtype)[6:]}|{str(kb.dtype)[6:]}|{str(v.dtype)[6:]}|{str(vb.dtype)[6:]}"
        fn = COMPILER.compiled(kv_write, args, key, [{"block_sizes": [1, 1], "num_warps": max(1, d // 32)}],
                               memo=fast, tunable=False)
        if fn is None:
            return False
        _WRITE_MEMO[fast] = fn
    fn(*args)
    return True


def helion_attention_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0,
                             sliding_window=None, softcap=None, **kwargs):
    """transformers' attention-interface signature: query [B, H, T, D], key/value [B, HKV, S, D]
    (in the query's dtype, or float16: a float16 cache); returns ([B, T, H, D], None).  Batch 1,
    causal (with an optional sliding window), no padding and no logit softcap (the shapes a
    single-sequence generate or verify uses); anything else goes to SDPA."""
    b, h, t, d = query.shape
    if b != 1 or dropout or softcap:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        # SDPA needs keys and values in the queries' dtype (a float16 cache keeps them in float16)
        key, value = key.to(query.dtype), value.to(query.dtype)
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout,
                                      sliding_window=sliding_window, softcap=softcap, **kwargs)
    scale = scaling if scaling is not None else 1.0 / math.sqrt(d)
    if query.dtype in NATIVE_DTYPES:
        q, k, v = query[0].contiguous(), _rows(key[0]), _rows(value[0])
    else:
        q, k, v = query[0].float().contiguous(), key[0].float().contiguous(), value[0].float().contiguous()
    out = gqa_attention(q, k, v, scale, sliding_window or 0)
    return out.unsqueeze(0).to(query.dtype), None


def register(name: str = "helion") -> None:
    """Register ``attn_implementation=name``: causality (and a sliding window) is computed in the
    kernel, so no mask is built (flash attention's mask function: None without padding)."""
    from transformers import AttentionInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, flash_attention_mask

    AttentionInterface.register(name, helion_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(name, flash_attention_mask)
