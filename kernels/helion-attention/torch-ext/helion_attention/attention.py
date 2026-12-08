"""Helion flash attention for transformers' attention interface.

GQA is folded into the rows: the ``G = H / HKV`` query heads sharing a key/value head are
stacked with the tokens into one row axis, token-major (row ``r`` is token ``r // G``), so one
tile of rows reads each key/value tile once for all of them.  Causality comes from positions:
the queries are the last ``T`` of the ``S`` keys, so row ``r`` sees keys
``S - T + r // G - window < j <= S - T + r // G`` (``window`` a sliding window's length, or
all earlier keys without one).  The kernels are compiled for dynamic sizes: one compile serves
every row count and key length; the rows' positions and the softmax scale are computed in the
kernels, so a call launches no host-side preparation.  The strides of the operands' matrix
dims are fixed with ``hl.specialize`` so MPP reads K and V as device views.

- ``attn_rows``: one pass over the keys per tile of rows (prefill: many rows).
- ``attn_split`` + ``attn_combine``: the keys split in chunks across threadgroups, each keeping
  its own running max, sum and accumulator, merged afterwards (decode and verify: few rows, long
  context).

``helion_attention_forward`` has transformers' attention-interface signature; register it with
``register()`` (``attn_implementation="helion"``) or load this kernel from the Hub with
``attn_implementation="<repo>:helion_attention_forward"``.
"""

from __future__ import annotations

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
        qq = q[tile_b, tile_m, :]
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
        qq = q[tile_b, tile_m, :]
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


def _run(kernel, args, key, default):
    memo = tuple(_spec(a) for a in args)
    fn = COMPILER.compiled(kernel, args, key, [default], memo=memo)
    return fn(*args)


def split_plan(rows: int, s: int, d: int, g: int, dtype: torch.dtype) -> tuple[int, dict]:
    """Key chunk and ``attn_split`` config for ``rows`` query rows over ``s`` keys."""
    bm = 8 if rows <= 8 else (16 if rows <= 16 else 32)
    nw = 4 if rows <= 8 else 8
    if rows <= 8:
        chunk, bn = (64 if s <= 2048 else 256), 64
    else:
        chunk, bn = (64 if s <= 2048 and rows <= 48 else 128), 32
    return chunk, {"block_sizes": [1, bm, bn], "num_warps": nw, "metal_matmul": "mpp"}


#: (rows, s, d, g, dtype) -> (chunk, config), consulted before ``split_plan`` (bench/attn_t1_tune.py sets it)
PLAN_OVERRIDE = None


def gqa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, window: int = 0) -> torch.Tensor:
    """q [H, T, D], k/v [HKV, S, D] (causal, the queries are the last T keys; ``window`` > 0 a
    sliding window) -> [T, H, D]."""
    h, t, d = q.shape
    hkv, s, _ = k.shape
    g = h // hkv
    rows = t * g
    qr = q.view(hkv, g, d) if t == 1 else q.view(hkv, g, t, d).permute(0, 2, 1, 3).reshape(hkv, rows, d)
    sc = scale * LOG2E
    win = window if window and window > 0 else NO_WINDOW
    dt = str(q.dtype).removeprefix("torch.")
    if rows <= SPLIT_MAX_ROWS:
        plan = PLAN_OVERRIDE(rows, s, d, g, q.dtype) if PLAN_OVERRIDE is not None else None
        chunk, cfg = plan if plan is not None else split_plan(rows, s, d, g, q.dtype)
        bm = cfg["block_sizes"][1]
        tag = f"rows{bm}|d{d}|g{g}|c{chunk}|{dt}"
        if plan is not None:  # an override's config is its own: keyed apart from the tables' entries
            tag += "|" + ",".join(f"{key}={value}" for key, value in sorted(cfg.items()))
        acc, m, l = _run(attn_split, (qr, k, v, chunk, g, sc, win), f"attn_split|{tag}", cfg)
        out = _run(attn_combine, (acc, m, l, qr), f"attn_combine|{tag}", {"block_sizes": [1, 1], "num_warps": 4})
    else:
        out = _run(attn_rows, (qr, k, v, g, sc, win), f"attn_rows|d{d}|g{g}|{dt}",
                   {"block_sizes": [1, 16, 64], "num_warps": 8, "metal_matmul": "mpp"})
    if t == 1:
        return out.view(1, h, d)
    return out.view(hkv, t, g, d).permute(1, 0, 2, 3).reshape(t, h, d)


def helion_attention_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0,
                             sliding_window=None, softcap=None, **kwargs):
    """transformers' attention-interface signature: query [B, H, T, D], key/value [B, HKV, S, D];
    returns ([B, T, H, D], None).  Batch 1, causal (with an optional sliding window), no padding
    and no logit softcap (the shapes a single-sequence generate or verify uses); anything else
    goes to SDPA."""
    b, h, t, d = query.shape
    if b != 1 or dropout or softcap:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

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
