"""GGUF K-quant weights repacked into a split layout, and the Helion matmuls that read it.

A GGUF K-quant block interleaves a weight's codes with its scales (Q4_K: a 16-byte header,
then 128 bytes of codes holding two sub-blocks per byte).  A SIMD group reading a few-row
matmul's operand then touches the header and twice the code bytes a lane uses.  The split
layout keeps the same bits, apart and in K order:

- ``lo``: the low 4 bits of every code, 8 per int32 word, K position ``k`` at word ``k // 8``,
  bits ``4 * (k % 8)``;
- ``hi`` (Q5_K, Q6_K): the remaining bits, K order (Q5_K: 1 bit, 32 per word; Q6_K: 2 bits,
  16 per word);
- the scales as GGUF stores them, unpacked: Q4_K/Q5_K ``sm`` int16 per 32 weights
  (``s6 | m6 << 8``) and ``dd`` int32 per 256 (``d | dmin << 16``, fp16 bits); Q6_K ``sc``
  int8 per 16 weights and ``d`` int16 per 256 (fp16 bits).

The dequantized weight is exactly llama.cpp's (``d * s6 * q - dmin * m6``; Q6_K
``d * sc * (q - 32)``), in float32.  4.625 bits per weight for Q4_K (GGUF: 4.5).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

F32 = torch.float32
Q4_K, Q5_K, Q6_K = 12, 13, 14


def _f16(bits: torch.Tensor) -> torch.Tensor:
    return (bits & 0xFFFF).to(torch.int16).view(torch.float16).to(F32)


# ------------------------------------------------------------------------------------- repack


def _pack(vals: torch.Tensor, bits: int) -> torch.Tensor:
    """[N, K] ints < 2**bits -> int32 [N, K * bits / 32], K order, little-endian."""
    n, k = vals.shape
    per = 32 // bits
    v = vals.to(torch.int64).view(n, k // per, per)
    word = torch.zeros(n, k // per, dtype=torch.int64, device=vals.device)
    for i in range(per):
        word |= v[..., i] << (bits * i)
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)


def _scale_min_k4(q: torch.Tensor):
    """llama.cpp get_scale_min_k4 over [..., 12] scale bytes -> (s6, m6) [..., 8]."""
    sc, mn = [], []
    for j in range(8):
        if j < 4:
            sc.append(q[..., j] & 63)
            mn.append(q[..., j + 4] & 63)
        else:
            sc.append((q[..., j + 4] & 15) | ((q[..., j - 4] >> 6) << 4))
            mn.append((q[..., j + 4] >> 4) | ((q[..., j] >> 6) << 4))
    return torch.stack(sc, -1), torch.stack(mn, -1)


def repack(blocks: torch.Tensor, ggml_type: int) -> dict[str, torch.Tensor]:
    """GGUF blocks [N, K / 256 * bytes] uint8 -> the split layout's tensors."""
    n, nbytes = blocks.shape
    bpb = {Q4_K: 144, Q5_K: 176, Q6_K: 210}[ggml_type]
    nb = nbytes // bpb
    b = blocks.view(n, nb, bpb).to(torch.int32)
    if ggml_type in (Q4_K, Q5_K):
        dd = blocks.view(n, nb, bpb)[..., 0:4].contiguous().view(torch.int32)[..., 0]
        s6, m6 = _scale_min_k4(b[..., 4:16])
        qs = b[..., 16:144] if ggml_type == Q4_K else b[..., 48:176]
        codes = torch.empty(n, nb, 256, dtype=torch.int32, device=blocks.device)
        for c in range(4):
            byte = qs[..., 32 * c: 32 * c + 32]
            codes[..., 64 * c: 64 * c + 32] = byte & 15
            codes[..., 64 * c + 32: 64 * c + 64] = byte >> 4
        out = {
            "lo": _pack(codes.view(n, -1), 4),
            "sm": (s6 | (m6 << 8)).to(torch.int16).view(n, -1).contiguous(),
            "dd": dd.contiguous(),
        }
        if ggml_type == Q5_K:
            qh = b[..., 16:48]
            hi = torch.empty(n, nb, 256, dtype=torch.int32, device=blocks.device)
            for c in range(4):
                for hh in range(2):
                    hi[..., 64 * c + 32 * hh: 64 * c + 32 * hh + 32] = (qh >> (2 * c + hh)) & 1
            out["hi"] = _pack(hi.view(n, -1), 1)
        return out
    # Q6_K
    ql = b[..., 0:128]
    qh = b[..., 128:192]
    sc = blocks.view(n, nb, bpb)[..., 192:208].contiguous().view(torch.int8)
    d = blocks.view(n, nb, bpb)[..., 208:210].contiguous().view(torch.int16)[..., 0]
    lo = torch.empty(n, nb, 256, dtype=torch.int32, device=blocks.device)
    hi = torch.empty(n, nb, 256, dtype=torch.int32, device=blocks.device)
    for h in range(2):
        for g in range(4):
            p = 128 * h + 32 * g
            lo[..., p: p + 32] = (ql[..., 64 * h + 32 * (g % 2): 64 * h + 32 * (g % 2) + 32] >> (4 * (g // 2))) & 15
            hi[..., p: p + 32] = (qh[..., 32 * h: 32 * h + 32] >> (2 * g)) & 3
    return {
        "lo": _pack(lo.view(n, -1), 4),
        "hi": _pack(hi.view(n, -1), 2),
        "sc": sc.reshape(n, -1).contiguous(),
        "d": d.contiguous(),
    }


def dequantize(t: dict[str, torch.Tensor], ggml_type: int, k: int) -> torch.Tensor:
    """Reference dequantization of the split layout (float32 [N, K]); for tests."""
    lo_w = t["lo"].to(torch.int64) & 0xFFFFFFFF
    n = lo_w.shape[0]
    kk = torch.arange(k, device=lo_w.device)
    q = (lo_w[:, kk // 8] >> (4 * (kk % 8))) & 15
    if ggml_type == Q5_K:
        hi_w = t["hi"].to(torch.int64) & 0xFFFFFFFF
        q = q | (((hi_w[:, kk // 32] >> (kk % 32)) & 1) << 4)
    if ggml_type == Q6_K:
        hi_w = t["hi"].to(torch.int64) & 0xFFFFFFFF
        q = q | (((hi_w[:, kk // 16] >> (2 * (kk % 16))) & 3) << 4)
        d = t["d"].view(torch.float16).float()[:, kk // 256]
        sc = t["sc"].float()[:, kk // 16]
        return d * sc * (q.float() - 32)
    smw = t["sm"].to(torch.int32)[:, kk // 32]
    ddw = t["dd"][:, kk // 256]
    d = (ddw & 0xFFFF).to(torch.int16).view(torch.float16).float()
    dmin = ((ddw >> 16) & 0xFFFF).to(torch.int16).view(torch.float16).float()
    return d * (smw & 0xFF).float() * q.float() - dmin * ((smw >> 8) & 0xFF).float()


# --------------------------------------------------------------------------------- Q4_K split


@helion.kernel(backend="metal", static_shapes=True)
def q4s_gemvw(x: torch.Tensor, lo: torch.Tensor, sm: torch.Tensor, dd: torch.Tensor) -> torch.Tensor:
    """x [M, K] @ W.T on the split Q4_K layout, SIMT, for one or two rows.  A lane takes one
    code word (8 weights): a SIMD group reads consecutive words and consecutive 8-float runs of
    x, and four lanes share a sub-block's scale.  Each code is multiplied in place in its word:
    ``word & (15 << 4 j)`` is the code times 16**j, exact in float32, against x scaled by
    16**-j (exact too), so a weight costs a mask, a convert and an FMA, and a second row only
    its FMA.  Position 7 (bits 28..31, the sign bit) is shifted down instead."""
    m, k = x.size()
    n = lo.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    bk = hl.register_block_size(32, 512)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_w in hl.tile(k // 8, block_size=bk):
            w = tile_w.index
            smw = sm[tile_n, w // 4].to(torch.int32)
            ddw = dd[tile_n, w // 32]
            sc = _f16(ddw) * (smw & 0xFF).to(F32)
            mn = _f16(ddw >> 16) * ((smw >> 8) & 0xFF).to(F32)
            word = lo[tile_n, w]
            dot = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            xs = hl.zeros([tile_m, bk], dtype=F32)
            for j in hl.static_range(8):
                xv = x[tile_m, 8 * w + j]
                if j < 7:
                    code = (word & (15 << (4 * j))).to(F32)
                    xq = xv * (1.0 / (1 << (4 * j)))
                else:
                    code = ((word >> 28) & 15).to(F32)
                    xq = xv
                dot = dot + code[None, :, :] * xq[:, None, :]
                xs = xs + xv
            acc = acc + sc[None, :, :] * dot - mn[None, :, :] * xs[:, None, :]
        out[tile_m, tile_n] = acc.sum(2)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q4s_mm(x: torch.Tensor, lo: torch.Tensor, sm: torch.Tensor, dd: torch.Tensor) -> torch.Tensor:
    """x [M, K] @ W.T on the split Q4_K layout, on the matrix units."""
    m, k = x.size()
    n = lo.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            q = (lo[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15
            smw = sm[tile_n, kk // 32].to(torch.int32)
            ddw = dd[tile_n, kk // 256]
            deq = _f16(ddw) * (smw & 0xFF).to(F32) * q.to(F32) - _f16(ddw >> 16) * ((smw >> 8) & 0xFF).to(F32)
            acc = torch.addmm(acc, x[tile_m, tile_k], deq.T)
        out[tile_m, tile_n] = acc
    return out


# --------------------------------------------------------------------------------- Q5_K split


@helion.kernel(backend="metal", static_shapes=True)
def q5s_gemv(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, sm: torch.Tensor,
             dd: torch.Tensor) -> torch.Tensor:
    """Split Q5_K, SIMT, one row: a lane walks 32-weight slots (four code words, one scale and
    min), the fifth bit of each code from ``hi`` (one word per slot)."""
    m, k = x.size()
    n = lo.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    bk = hl.register_block_size(32, 128)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_s in hl.tile(k // 32, block_size=bk):
            s = tile_s.index
            smw = sm[tile_n, s].to(torch.int32)
            ddw = dd[tile_n, s // 8]
            sc = _f16(ddw) * (smw & 0xFF).to(F32)
            mn = _f16(ddw >> 16) * ((smw >> 8) & 0xFF).to(F32)
            hw = hi[tile_n, s]
            dot = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            xs = hl.zeros([tile_m, bk], dtype=F32)
            for wi in hl.static_range(4):
                word = lo[tile_n, 4 * s + wi]
                for j in hl.static_range(8):
                    xv = x[tile_m, 32 * s + 8 * wi + j]
                    q = ((word >> (4 * j)) & 15) | (((hw >> (8 * wi + j)) & 1) << 4)
                    dot = dot + q.to(F32)[None, :, :] * xv[:, None, :]
                    xs = xs + xv
            acc = acc + sc[None, :, :] * dot - mn[None, :, :] * xs[:, None, :]
        out[tile_m, tile_n] = acc.sum(2)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q5s_mm(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, sm: torch.Tensor,
           dd: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = lo.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            q = ((lo[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15) | (
                ((hi[tile_n, kk // 32] >> (kk % 32)[None, :]) & 1) << 4
            )
            smw = sm[tile_n, kk // 32].to(torch.int32)
            ddw = dd[tile_n, kk // 256]
            deq = _f16(ddw) * (smw & 0xFF).to(F32) * q.to(F32) - _f16(ddw >> 16) * ((smw >> 8) & 0xFF).to(F32)
            acc = torch.addmm(acc, x[tile_m, tile_k], deq.T)
        out[tile_m, tile_n] = acc
    return out


# --------------------------------------------------------------------------------- Q6_K split


@helion.kernel(backend="metal", static_shapes=True)
def q6s_gemv(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, sc: torch.Tensor,
             d: torch.Tensor) -> torch.Tensor:
    """Split Q6_K, SIMT: a lane walks 32-weight slots (two 16-weight scale groups)."""
    m, k = x.size()
    n = lo.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    bk = hl.register_block_size(32, 128)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_s in hl.tile(k // 32, block_size=bk):
            s = tile_s.index
            dv = _f16(d[tile_n, s // 8].to(torch.int32))
            sc0 = sc[tile_n, 2 * s].to(F32) * dv
            sc1 = sc[tile_n, 2 * s + 1].to(F32) * dv
            dot0 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot1 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            xs0 = hl.zeros([tile_m, bk], dtype=F32)
            xs1 = hl.zeros([tile_m, bk], dtype=F32)
            for wi in hl.static_range(4):
                word = lo[tile_n, 4 * s + wi]
                hw = hi[tile_n, 2 * s + wi // 2]
                for j in hl.static_range(8):
                    xv = x[tile_m, 32 * s + 8 * wi + j]
                    q = ((word >> (4 * j)) & 15) | (((hw >> (2 * (8 * (wi % 2) + j))) & 3) << 4)
                    if wi < 2:
                        dot0 = dot0 + q.to(F32)[None, :, :] * xv[:, None, :]
                        xs0 = xs0 + xv
                    else:
                        dot1 = dot1 + q.to(F32)[None, :, :] * xv[:, None, :]
                        xs1 = xs1 + xv
            acc = acc + sc0[None, :, :] * (dot0 - 32.0 * xs0[:, None, :]) + sc1[None, :, :] * (dot1 - 32.0 * xs1[:, None, :])
        out[tile_m, tile_n] = acc.sum(2)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q6s_mm(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, sc: torch.Tensor,
           d: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = lo.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            q = ((lo[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15) | (
                ((hi[tile_n, kk // 16] >> (2 * (kk % 16))[None, :]) & 3) << 4
            )
            deq = _f16(d[tile_n, kk // 256].to(torch.int32)) * sc[tile_n, kk // 16].to(F32) * (q - 32).to(F32)
            acc = torch.addmm(acc, x[tile_m, tile_k], deq.T)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q5s_gemvw(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, sm: torch.Tensor,
              dd: torch.Tensor) -> torch.Tensor:
    """``q4s_gemvw`` for split Q5_K: the fifth bits, eight per lane from ``hi``, multiplied in
    place too (``bits & (1 << j)`` against x scaled by 2**-j)."""
    m, k = x.size()
    n = lo.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    bk = hl.register_block_size(32, 512)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_w in hl.tile(k // 8, block_size=bk):
            w = tile_w.index
            smw = sm[tile_n, w // 4].to(torch.int32)
            ddw = dd[tile_n, w // 32]
            sc = _f16(ddw) * (smw & 0xFF).to(F32)
            mn = _f16(ddw >> 16) * ((smw >> 8) & 0xFF).to(F32)
            word = lo[tile_n, w]
            hb = (hi[tile_n, w // 4] >> (8 * (w % 4))[None, :]) & 0xFF
            dot = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            doth = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            xs = hl.zeros([tile_m, bk], dtype=F32)
            for j in hl.static_range(8):
                xv = x[tile_m, 8 * w + j]
                if j < 7:
                    code = (word & (15 << (4 * j))).to(F32)
                    xq = xv * (1.0 / (1 << (4 * j)))
                else:
                    code = ((word >> 28) & 15).to(F32)
                    xq = xv
                dot = dot + code[None, :, :] * xq[:, None, :]
                doth = doth + (hb & (1 << j)).to(F32)[None, :, :] * (xv * (1.0 / (1 << j)))[:, None, :]
                xs = xs + xv
            acc = acc + sc[None, :, :] * (dot + 16.0 * doth) - mn[None, :, :] * xs[:, None, :]
        out[tile_m, tile_n] = acc.sum(2)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q6s_gemvw(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, sc: torch.Tensor,
              d: torch.Tensor) -> torch.Tensor:
    """``q4s_gemvw`` for split Q6_K: the two high bits, eight per lane from ``hi``, multiplied
    in place too (``bits & (3 << 2 j)`` against x scaled by 4**-j); one scale per lane."""
    m, k = x.size()
    n = lo.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    bk = hl.register_block_size(32, 512)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_w in hl.tile(k // 8, block_size=bk):
            w = tile_w.index
            scale = sc[tile_n, w // 2].to(F32) * _f16(d[tile_n, w // 32].to(torch.int32))
            word = lo[tile_n, w]
            h2 = (hi[tile_n, w // 2] >> (16 * (w % 2))[None, :]) & 0xFFFF
            dot = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            doth = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            xs = hl.zeros([tile_m, bk], dtype=F32)
            for j in hl.static_range(8):
                xv = x[tile_m, 8 * w + j]
                if j < 7:
                    code = (word & (15 << (4 * j))).to(F32)
                    xq = xv * (1.0 / (1 << (4 * j)))
                else:
                    code = ((word >> 28) & 15).to(F32)
                    xq = xv
                dot = dot + code[None, :, :] * xq[:, None, :]
                doth = doth + (h2 & (3 << (2 * j))).to(F32)[None, :, :] * (xv * (1.0 / (1 << (2 * j))))[:, None, :]
                xs = xs + xv
            acc = acc + scale[None, :, :] * (dot + 16.0 * doth - 32.0 * xs[:, None, :])
        out[tile_m, tile_n] = acc.sum(2)
    return out


# ---------------------------------------------- two matmuls on one input, one launch (roots)
#
# Each kernel below has two top-level tile loops, which Helion launches as one grid whose
# threadgroups take either root: the two projections a layer applies to one input (an MLP's gate
# and up) cost one launch instead of two (bench: ~20 us less per pair at 8 rows on M4 Max, the
# second launch's ramp-down and ramp-up).  Each root keeps its config (``linear.pair_config``).


@helion.kernel(backend="metal", static_shapes=True)
def q4s_mm_pair(x: torch.Tensor, lo1: torch.Tensor, sm1: torch.Tensor, dd1: torch.Tensor,
                lo2: torch.Tensor, sm2: torch.Tensor, dd2: torch.Tensor):
    """``q4s_mm`` of two split Q4_K weights on one x, in one launch.  (The dequantization is
    written out in each root: through a helper the fragment lowering sees a masked operand.)"""
    m, k = x.size()
    n1 = lo1.size(0)
    n2 = lo2.size(0)
    out1 = torch.empty([m, n1], dtype=F32, device=x.device)
    out2 = torch.empty([m, n2], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n1]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            q = (lo1[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15
            smw = sm1[tile_n, kk // 32].to(torch.int32)
            ddw = dd1[tile_n, kk // 256]
            deq = _f16(ddw) * (smw & 0xFF).to(F32) * q.to(F32) - _f16(ddw >> 16) * ((smw >> 8) & 0xFF).to(F32)
            acc = torch.addmm(acc, x[tile_m, tile_k], deq.T)
        out1[tile_m, tile_n] = acc
    for tile_m2, tile_n2 in hl.tile([m, n2]):
        acc2 = hl.zeros([tile_m2, tile_n2], dtype=F32)
        for tile_k2 in hl.tile(k):
            kk2 = tile_k2.index
            q2 = (lo2[tile_n2, kk2 // 8] >> (4 * (kk2 % 8))[None, :]) & 15
            smw2 = sm2[tile_n2, kk2 // 32].to(torch.int32)
            ddw2 = dd2[tile_n2, kk2 // 256]
            deq2 = _f16(ddw2) * (smw2 & 0xFF).to(F32) * q2.to(F32) - _f16(ddw2 >> 16) * ((smw2 >> 8) & 0xFF).to(F32)
            acc2 = torch.addmm(acc2, x[tile_m2, tile_k2], deq2.T)
        out2[tile_m2, tile_n2] = acc2
    return out1, out2


def _gemvw_q4(x, lo, sm, dd, tile_m, tile_n, tile_w, bk):
    """One word-lane step of ``q4s_gemvw``: the partial sums of words ``tile_w``."""
    w = tile_w.index
    smw = sm[tile_n, w // 4].to(torch.int32)
    ddw = dd[tile_n, w // 32]
    sc = _f16(ddw) * (smw & 0xFF).to(F32)
    mn = _f16(ddw >> 16) * ((smw >> 8) & 0xFF).to(F32)
    word = lo[tile_n, w]
    dot = hl.zeros([tile_m, tile_n, bk], dtype=F32)
    xs = hl.zeros([tile_m, bk], dtype=F32)
    for j in hl.static_range(8):
        xv = x[tile_m, 8 * w + j]
        if j < 7:
            code = (word & (15 << (4 * j))).to(F32)
            xq = xv * (1.0 / (1 << (4 * j)))
        else:
            code = ((word >> 28) & 15).to(F32)
            xq = xv
        dot = dot + code[None, :, :] * xq[:, None, :]
        xs = xs + xv
    return sc[None, :, :] * dot - mn[None, :, :] * xs[:, None, :]


@helion.kernel(backend="metal", static_shapes=True)
def q4s_gemvw_pair(x: torch.Tensor, lo1: torch.Tensor, sm1: torch.Tensor, dd1: torch.Tensor,
                   lo2: torch.Tensor, sm2: torch.Tensor, dd2: torch.Tensor):
    """``q4s_gemvw`` of two split Q4_K weights on one x (one or two rows), in one launch."""
    m, k = x.size()
    n1 = lo1.size(0)
    n2 = lo2.size(0)
    out1 = torch.empty([m, n1], dtype=F32, device=x.device)
    out2 = torch.empty([m, n2], dtype=F32, device=x.device)
    bk = hl.register_block_size(32, 512)
    bk2 = hl.register_block_size(32, 512)
    for tile_m, tile_n in hl.tile([m, n1]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_w in hl.tile(k // 8, block_size=bk):
            acc = acc + _gemvw_q4(x, lo1, sm1, dd1, tile_m, tile_n, tile_w, bk)
        out1[tile_m, tile_n] = acc.sum(2)
    for tile_m2, tile_n2 in hl.tile([m, n2]):
        acc2 = hl.zeros([tile_m2, tile_n2, bk2], dtype=F32)
        for tile_w2 in hl.tile(k // 8, block_size=bk2):
            acc2 = acc2 + _gemvw_q4(x, lo2, sm2, dd2, tile_m2, tile_n2, tile_w2, bk2)
        out2[tile_m2, tile_n2] = acc2.sum(2)
    return out1, out2


PAIRS = {Q4_K: (q4s_gemvw_pair, q4s_mm_pair)}


# --------------------------- the Gated DeltaNet layer's four input projections, one launch
#
# Qwen3.5's linear-attention layer projects its input four ways: qkv (Q5_K), z (Q4_K), and the
# per-head beta and alpha logits (48 rows each, Q8_0 in the GGUF, kept as float32 here: a
# 48-row weight is too small for a kernel of its own to fill the GPU).  One launch with a root
# per projection replaces four.


def _gemvw_q5(x, lo, hi, sm, dd, tile_m, tile_n, tile_w, bk):
    """One word-lane step of ``q5s_gemvw``."""
    w = tile_w.index
    smw = sm[tile_n, w // 4].to(torch.int32)
    ddw = dd[tile_n, w // 32]
    sc = _f16(ddw) * (smw & 0xFF).to(F32)
    mn = _f16(ddw >> 16) * ((smw >> 8) & 0xFF).to(F32)
    word = lo[tile_n, w]
    hb = (hi[tile_n, w // 4] >> (8 * (w % 4))[None, :]) & 0xFF
    dot = hl.zeros([tile_m, tile_n, bk], dtype=F32)
    doth = hl.zeros([tile_m, tile_n, bk], dtype=F32)
    xs = hl.zeros([tile_m, bk], dtype=F32)
    for j in hl.static_range(8):
        xv = x[tile_m, 8 * w + j]
        if j < 7:
            code = (word & (15 << (4 * j))).to(F32)
            xq = xv * (1.0 / (1 << (4 * j)))
        else:
            code = ((word >> 28) & 15).to(F32)
            xq = xv
        dot = dot + code[None, :, :] * xq[:, None, :]
        doth = doth + (hb & (1 << j)).to(F32)[None, :, :] * (xv * (1.0 / (1 << j)))[:, None, :]
        xs = xs + xv
    return sc[None, :, :] * (dot + 16.0 * doth) - mn[None, :, :] * xs[:, None, :]


def _gemvw_dense(x, wt, tile_m, tile_n, tile_w, bk):
    """One word-lane step over a float32 weight: 8 consecutive weights per lane."""
    w = tile_w.index
    dot = hl.zeros([tile_m, tile_n, bk], dtype=F32)
    for j in hl.static_range(8):
        dot = dot + wt[tile_n, 8 * w + j][None, :, :] * x[tile_m, 8 * w + j][:, None, :]
    return dot


@helion.kernel(backend="metal", static_shapes=True)
def gdn_in_gemvw(x: torch.Tensor, lo1: torch.Tensor, hi1: torch.Tensor, sm1: torch.Tensor,
                 dd1: torch.Tensor, lo2: torch.Tensor, sm2: torch.Tensor, dd2: torch.Tensor,
                 wb: torch.Tensor, wa: torch.Tensor):
    """One or two rows: (x @ Wqkv.T, x @ Wz.T, x @ Wb.T, x @ Wa.T), Q5_K, Q4_K, float32, float32."""
    m, k = x.size()
    n1 = lo1.size(0)
    n2 = lo2.size(0)
    n3 = wb.size(0)
    n4 = wa.size(0)
    out1 = torch.empty([m, n1], dtype=F32, device=x.device)
    out2 = torch.empty([m, n2], dtype=F32, device=x.device)
    out3 = torch.empty([m, n3], dtype=F32, device=x.device)
    out4 = torch.empty([m, n4], dtype=F32, device=x.device)
    bk1 = hl.register_block_size(32, 512)
    bk2 = hl.register_block_size(32, 512)
    bk3 = hl.register_block_size(32, 512)
    bk4 = hl.register_block_size(32, 512)
    for tile_m, tile_n in hl.tile([m, n1]):
        acc = hl.zeros([tile_m, tile_n, bk1], dtype=F32)
        for tile_w in hl.tile(k // 8, block_size=bk1):
            acc = acc + _gemvw_q5(x, lo1, hi1, sm1, dd1, tile_m, tile_n, tile_w, bk1)
        out1[tile_m, tile_n] = acc.sum(2)
    for tile_m2, tile_n2 in hl.tile([m, n2]):
        acc2 = hl.zeros([tile_m2, tile_n2, bk2], dtype=F32)
        for tile_w2 in hl.tile(k // 8, block_size=bk2):
            acc2 = acc2 + _gemvw_q4(x, lo2, sm2, dd2, tile_m2, tile_n2, tile_w2, bk2)
        out2[tile_m2, tile_n2] = acc2.sum(2)
    for tile_m3, tile_n3 in hl.tile([m, n3]):
        acc3 = hl.zeros([tile_m3, tile_n3, bk3], dtype=F32)
        for tile_w3 in hl.tile(k // 8, block_size=bk3):
            acc3 = acc3 + _gemvw_dense(x, wb, tile_m3, tile_n3, tile_w3, bk3)
        out3[tile_m3, tile_n3] = acc3.sum(2)
    for tile_m4, tile_n4 in hl.tile([m, n4]):
        acc4 = hl.zeros([tile_m4, tile_n4, bk4], dtype=F32)
        for tile_w4 in hl.tile(k // 8, block_size=bk4):
            acc4 = acc4 + _gemvw_dense(x, wa, tile_m4, tile_n4, tile_w4, bk4)
        out4[tile_m4, tile_n4] = acc4.sum(2)
    return out1, out2, out3, out4


@helion.kernel(backend="metal", static_shapes=True)
def gdn_in_mm(x: torch.Tensor, lo1: torch.Tensor, hi1: torch.Tensor, sm1: torch.Tensor,
              dd1: torch.Tensor, lo2: torch.Tensor, sm2: torch.Tensor, dd2: torch.Tensor,
              wb: torch.Tensor, wa: torch.Tensor):
    """``gdn_in_gemvw`` for three or more rows, on the matrix units (dequantization written out
    per root, as in ``q4s_mm_pair``)."""
    m, k = x.size()
    n1 = lo1.size(0)
    n2 = lo2.size(0)
    n3 = wb.size(0)
    n4 = wa.size(0)
    out1 = torch.empty([m, n1], dtype=F32, device=x.device)
    out2 = torch.empty([m, n2], dtype=F32, device=x.device)
    out3 = torch.empty([m, n3], dtype=F32, device=x.device)
    out4 = torch.empty([m, n4], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n1]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            q = ((lo1[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15) | (
                ((hi1[tile_n, kk // 32] >> (kk % 32)[None, :]) & 1) << 4
            )
            smw = sm1[tile_n, kk // 32].to(torch.int32)
            ddw = dd1[tile_n, kk // 256]
            deq = _f16(ddw) * (smw & 0xFF).to(F32) * q.to(F32) - _f16(ddw >> 16) * ((smw >> 8) & 0xFF).to(F32)
            acc = torch.addmm(acc, x[tile_m, tile_k], deq.T)
        out1[tile_m, tile_n] = acc
    for tile_m2, tile_n2 in hl.tile([m, n2]):
        acc2 = hl.zeros([tile_m2, tile_n2], dtype=F32)
        for tile_k2 in hl.tile(k):
            kk2 = tile_k2.index
            q2 = (lo2[tile_n2, kk2 // 8] >> (4 * (kk2 % 8))[None, :]) & 15
            smw2 = sm2[tile_n2, kk2 // 32].to(torch.int32)
            ddw2 = dd2[tile_n2, kk2 // 256]
            deq2 = _f16(ddw2) * (smw2 & 0xFF).to(F32) * q2.to(F32) - _f16(ddw2 >> 16) * ((smw2 >> 8) & 0xFF).to(F32)
            acc2 = torch.addmm(acc2, x[tile_m2, tile_k2], deq2.T)
        out2[tile_m2, tile_n2] = acc2
    for tile_m3, tile_n3 in hl.tile([m, n3]):
        acc3 = hl.zeros([tile_m3, tile_n3], dtype=F32)
        for tile_k3 in hl.tile(k):
            acc3 = torch.addmm(acc3, x[tile_m3, tile_k3], wb[tile_n3, tile_k3].T)
        out3[tile_m3, tile_n3] = acc3
    for tile_m4, tile_n4 in hl.tile([m, n4]):
        acc4 = hl.zeros([tile_m4, tile_n4], dtype=F32)
        for tile_k4 in hl.tile(k):
            acc4 = torch.addmm(acc4, x[tile_m4, tile_k4], wa[tile_n4, tile_k4].T)
        out4[tile_m4, tile_n4] = acc4
    return out1, out2, out3, out4


def q8_0_dense(blocks: torch.Tensor) -> torch.Tensor:
    """GGUF Q8_0 blocks [N, K / 32 * 34] uint8 -> float32 [N, K], exactly (fp16 d times int8)."""
    n, nbytes = blocks.shape
    b = blocks.view(n, nbytes // 34, 34)
    d = b[..., 0:2].contiguous().view(torch.float16).float()
    q = b[..., 2:34].contiguous().view(torch.int8).float()
    return (q * d).reshape(n, -1).contiguous()


@helion.kernel(backend="metal", static_shapes=True)
def dense_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [M, K] @ w.T for a dense weight w [N, K] (``q8_0_dense``'s: the small Q8_0 projections) on
    the matrix units, x and w both float32 or both float16, float32 accumulation and output."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], w[tile_n, tile_k].T, acc=acc)
        out[tile_m, tile_n] = acc
    return out


# --------------------------------------------- past 16 rows: float16 operands, as llama.cpp's


@helion.kernel(backend="metal", static_shapes=True)
def q4s_mm_h(x: torch.Tensor, lo: torch.Tensor, sm: torch.Tensor, dd: torch.Tensor) -> torch.Tensor:
    """``q4s_mm`` with float16 operands and a float32 accumulator, as llama.cpp's matrix-matrix
    kernels compute past 16 rows (``linear.PRECISION``): ``x`` arrives in float16 (MPP reads it
    in place; a float32 x converted in the kernel would be staged), the dequantized weight is
    rounded to float16.  An M5's neural accelerators run matmuls on float16 operands, on float32
    ones no faster than the 8x8 simdgroup MMAs."""
    m, k = x.size()
    n = lo.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            q = (lo[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15
            smw = sm[tile_n, kk // 32].to(torch.int32)
            ddw = dd[tile_n, kk // 256]
            deq = _f16(ddw) * (smw & 0xFF).to(F32) * q.to(F32) - _f16(ddw >> 16) * ((smw >> 8) & 0xFF).to(F32)
            acc = hl.dot(x[tile_m, tile_k], deq.to(torch.float16).T, acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q5s_mm_h(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, sm: torch.Tensor,
             dd: torch.Tensor) -> torch.Tensor:
    """``q5s_mm`` with float16 operands (``q4s_mm_h``)."""
    m, k = x.size()
    n = lo.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            q = ((lo[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15) | (
                ((hi[tile_n, kk // 32] >> (kk % 32)[None, :]) & 1) << 4
            )
            smw = sm[tile_n, kk // 32].to(torch.int32)
            ddw = dd[tile_n, kk // 256]
            deq = _f16(ddw) * (smw & 0xFF).to(F32) * q.to(F32) - _f16(ddw >> 16) * ((smw >> 8) & 0xFF).to(F32)
            acc = hl.dot(x[tile_m, tile_k], deq.to(torch.float16).T, acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q6s_mm_h(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, sc: torch.Tensor,
             d: torch.Tensor) -> torch.Tensor:
    """``q6s_mm`` with float16 operands (``q4s_mm_h``)."""
    m, k = x.size()
    n = lo.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            q = ((lo[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15) | (
                ((hi[tile_n, kk // 16] >> (2 * (kk % 16))[None, :]) & 3) << 4
            )
            deq = _f16(d[tile_n, kk // 256].to(torch.int32)) * sc[tile_n, kk // 16].to(F32) * (q - 32).to(F32)
            acc = hl.dot(x[tile_m, tile_k], deq.to(torch.float16).T, acc=acc)
        out[tile_m, tile_n] = acc
    return out


# one row: GEMV; two rows: GEMV2 (bench/gemvw: the word-lane kernels keep a second row almost
# free; for Q5_K/Q6_K one row the slot kernels are faster); more rows: matrix-unit tiles
KERNELS = {
    Q4_K: (q4s_gemvw, q4s_mm, ("lo", "sm", "dd")),
    Q5_K: (q5s_gemv, q5s_mm, ("lo", "hi", "sm", "dd")),
    Q6_K: (q6s_gemv, q6s_mm, ("lo", "hi", "sc", "d")),
}
GEMV2 = {Q4_K: q4s_gemvw, Q5_K: q5s_gemv, Q6_K: q6s_gemvw}  # Q5_K: the slot kernel stays ahead at 2 rows
MM_H = {Q4_K: q4s_mm_h, Q5_K: q5s_mm_h, Q6_K: q6s_mm_h}
