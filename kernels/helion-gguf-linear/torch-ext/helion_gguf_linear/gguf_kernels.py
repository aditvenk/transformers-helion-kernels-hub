"""Helion matmuls on GGUF K-quant blocks, read in place: Q4_K, Q5_K and Q6_K.

Every kernel computes ``x @ W.T`` for activations ``x`` [M, K] (float32) and a weight kept as
GGUF blocks [N, K / 256 * block_bytes] (uint8, the layout transformers' ``GgufLinear`` holds),
and returns float32 [M, N].  Weights are dequantized exactly as llama.cpp's
``dequantize_row_q{4,5,6}_K`` does, in float32.

Two forms per type:

- ``*_gemv`` for one or two rows (decode): SIMT, a simdgroup's 32 lanes walk the K dimension
  in slots of 32 weights (eight per super-block, llama.cpp's Metal ``mul_mv`` split), each lane
  decoding its slot's scales once and keeping per-sub-block partial dot products.
- ``*_mm`` for more rows (verify, batches, prefill): every element of a [tile_n, tile_k] weight
  tile is dequantized from its block and the tile feeds the matrix units (simdgroup fragments).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

F32 = torch.float32

Q4_K = 12
Q5_K = 13
Q6_K = 14
BLOCK_BYTES = {Q4_K: 144, Q5_K: 176, Q6_K: 210}
QK_K = 256


def _f16(bits: torch.Tensor) -> torch.Tensor:
    """float32 of the fp16 whose bits are the low 16 of ``bits``."""
    return (bits & 0xFFFF).to(torch.int16).view(torch.float16).to(F32)


# --------------------------------------------------------------------------------------- Q4_K
# A super-block is 36 int32 words: d | dmin << 16, 12 bytes of 6-bit scales and mins, then the
# 128 code bytes: byte 32 c + l holds weight 64 c + l (low nibble, sub-block 2 c) and weight
# 64 c + 32 + l (high nibble, sub-block 2 c + 1).  Scale and min of sub-block j (llama.cpp's
# get_scale_min_k4), from the scale bytes q[0..11]:
#   j < 4:  sc = q[j] & 63,                        mn = q[j + 4] & 63
#   j >= 4: sc = (q[j + 4] & 15) | (q[j - 4] >> 6) << 4,  mn = (q[j + 4] >> 4) | (q[j] >> 6) << 4


@helion.kernel(backend="metal", static_shapes=True)
def q4k_gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [M, K] @ W.T, W as int32 words [N, K / 256 * 36].  Slot (block, iq, ir) of a lane
    covers weights o + t, o + 32 + t, o + 128 + t and o + 160 + t (t < 8, o = 64 iq + 8 ir):
    code words 8 iq + 2 ir + {0, 1} and 16 + 8 iq + 2 ir + {0, 1}, sub-blocks 2 iq, 2 iq + 1,
    4 + 2 iq and 5 + 2 iq."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    bk = hl.register_block_size(32, 128)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_k in hl.tile(k // 32, block_size=bk):
            slot = tile_k.index
            blk = slot // 8
            iq = (slot % 8) // 4
            ir = slot % 4
            base = blk * 36
            q1 = base + 4 + 8 * iq + 2 * ir
            w1a = w[tile_n, q1]
            w1b = w[tile_n, q1 + 1]
            w2a = w[tile_n, q1 + 16]
            w2b = w[tile_n, q1 + 17]
            dw = w[tile_n, base]
            sh = (16 * iq)[None, :]
            sa = w[tile_n, base + 1] >> sh
            sb = w[tile_n, base + 2] >> sh
            sc = w[tile_n, base + 3] >> sh
            a0 = sa & 0xFF
            a1 = (sa >> 8) & 0xFF
            b0 = sb & 0xFF
            b1 = (sb >> 8) & 0xFF
            c0 = sc & 0xFF
            c1 = (sc >> 8) & 0xFF
            d = _f16(dw)
            dmin = _f16(dw >> 16)
            s_a = d * (a0 & 63).to(F32)
            s_b = d * (a1 & 63).to(F32)
            s_c = d * ((c0 & 15) | ((a0 >> 6) << 4)).to(F32)
            s_d = d * ((c1 & 15) | ((a1 >> 6) << 4)).to(F32)
            m_a = dmin * (b0 & 63).to(F32)
            m_b = dmin * (b1 & 63).to(F32)
            m_c = dmin * ((c0 >> 4) | ((b0 >> 6) << 4)).to(F32)
            m_d = dmin * ((c1 >> 4) | ((b1 >> 6) << 4)).to(F32)
            xo = blk * 256 + 64 * iq + 8 * ir
            dot_a = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot_b = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot_c = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot_d = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            sum_a = hl.zeros([tile_m, bk], dtype=F32)
            sum_b = hl.zeros([tile_m, bk], dtype=F32)
            sum_c = hl.zeros([tile_m, bk], dtype=F32)
            sum_d = hl.zeros([tile_m, bk], dtype=F32)
            for t in hl.static_range(8):
                lo = w1a if t < 4 else w1b
                hi = w2a if t < 4 else w2b
                shift = 8 * (t % 4)
                xa = x[tile_m, xo + t]
                xb = x[tile_m, xo + 32 + t]
                xc = x[tile_m, xo + 128 + t]
                xd = x[tile_m, xo + 160 + t]
                dot_a = dot_a + ((lo >> shift) & 15).to(F32)[None, :, :] * xa[:, None, :]
                dot_b = dot_b + ((lo >> (shift + 4)) & 15).to(F32)[None, :, :] * xb[:, None, :]
                dot_c = dot_c + ((hi >> shift) & 15).to(F32)[None, :, :] * xc[:, None, :]
                dot_d = dot_d + ((hi >> (shift + 4)) & 15).to(F32)[None, :, :] * xd[:, None, :]
                sum_a = sum_a + xa
                sum_b = sum_b + xb
                sum_c = sum_c + xc
                sum_d = sum_d + xd
            acc = acc + (s_a[None, :, :] * dot_a + s_b[None, :, :] * dot_b
                         + s_c[None, :, :] * dot_c + s_d[None, :, :] * dot_d)
            acc = acc - (m_a[None, :, :] * sum_a[:, None, :] + m_b[None, :, :] * sum_b[:, None, :]
                         + m_c[None, :, :] * sum_c[:, None, :] + m_d[None, :, :] * sum_d[:, None, :])
        out[tile_m, tile_n] = acc.sum(2)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q4k_gemv2(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``q4k_gemv`` with fewer instructions per weight: slot indices from shifts and masks, and
    codes multiplied while still in place in their word (``word & (15 << 8 e)`` is the code
    times 256^e, exact in float32), so a weight costs a mask, a convert and an FMA; each
    in-word position keeps its own partial dot, scaled down once per slot (llama.cpp's trick).
    The code in the top nibble (bits 28..31) is shifted down instead (it would set the sign
    bit)."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    bk = hl.register_block_size(32, 128)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_k in hl.tile(k // 32, block_size=bk):
            slot = tile_k.index
            blk = slot >> 3
            iq = (slot >> 2) & 1
            ir = slot & 3
            base = blk * 36
            q1 = base + 4 + 8 * iq + 2 * ir
            w1a = w[tile_n, q1]
            w1b = w[tile_n, q1 + 1]
            w2a = w[tile_n, q1 + 16]
            w2b = w[tile_n, q1 + 17]
            dw = w[tile_n, base]
            sh = (16 * iq)[None, :]
            sa = w[tile_n, base + 1] >> sh
            sb = w[tile_n, base + 2] >> sh
            sc = w[tile_n, base + 3] >> sh
            a0 = sa & 0xFF
            a1 = (sa >> 8) & 0xFF
            b0 = sb & 0xFF
            b1 = (sb >> 8) & 0xFF
            c0 = sc & 0xFF
            c1 = (sc >> 8) & 0xFF
            d = _f16(dw)
            dmin = _f16(dw >> 16)
            s_a = d * (a0 & 63).to(F32)
            s_b = d * (a1 & 63).to(F32)
            s_c = d * ((c0 & 15) | ((a0 >> 6) << 4)).to(F32)
            s_d = d * ((c1 & 15) | ((a1 >> 6) << 4)).to(F32)
            m_a = dmin * (b0 & 63).to(F32)
            m_b = dmin * (b1 & 63).to(F32)
            m_c = dmin * ((c0 >> 4) | ((b0 >> 6) << 4)).to(F32)
            m_d = dmin * ((c1 >> 4) | ((b1 >> 6) << 4)).to(F32)
            xo = blk * 256 + 64 * iq + 8 * ir
            # dots per (group, in-word byte e): weights t = e and t = 4 + e
            sum_a = hl.zeros([tile_m, bk], dtype=F32)
            sum_b = hl.zeros([tile_m, bk], dtype=F32)
            sum_c = hl.zeros([tile_m, bk], dtype=F32)
            sum_d = hl.zeros([tile_m, bk], dtype=F32)
            dot_a = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot_b = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot_c = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot_d = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            for e in hl.static_range(4):
                pa = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                pb = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                pc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                pd = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                for half in hl.static_range(2):
                    t = 4 * half + e
                    lo = w1a if half == 0 else w1b
                    hi = w2a if half == 0 else w2b
                    xa = x[tile_m, xo + t]
                    xb = x[tile_m, xo + 32 + t]
                    xc = x[tile_m, xo + 128 + t]
                    xd = x[tile_m, xo + 160 + t]
                    pa = pa + (lo & (15 << (8 * e))).to(F32)[None, :, :] * xa[:, None, :]
                    pc = pc + (hi & (15 << (8 * e))).to(F32)[None, :, :] * xc[:, None, :]
                    if e < 3:
                        pb = pb + (lo & (240 << (8 * e))).to(F32)[None, :, :] * xb[:, None, :]
                        pd = pd + (hi & (240 << (8 * e))).to(F32)[None, :, :] * xd[:, None, :]
                    else:
                        pb = pb + ((lo >> 28) & 15).to(F32)[None, :, :] * xb[:, None, :]
                        pd = pd + ((hi >> 28) & 15).to(F32)[None, :, :] * xd[:, None, :]
                    sum_a = sum_a + xa
                    sum_b = sum_b + xb
                    sum_c = sum_c + xc
                    sum_d = sum_d + xd
                fa = 1.0 / (1 << (8 * e))
                fb = 1.0 / (1 << (8 * e + 4)) if e < 3 else 1.0
                dot_a = dot_a + pa * fa
                dot_b = dot_b + pb * fb
                dot_c = dot_c + pc * fa
                dot_d = dot_d + pd * fb
            acc = acc + (s_a[None, :, :] * dot_a + s_b[None, :, :] * dot_b
                         + s_c[None, :, :] * dot_c + s_d[None, :, :] * dot_d)
            acc = acc - (m_a[None, :, :] * sum_a[:, None, :] + m_b[None, :, :] * sum_b[:, None, :]
                         + m_c[None, :, :] * sum_c[:, None, :] + m_d[None, :, :] * sum_d[:, None, :])
        out[tile_m, tile_n] = acc.sum(2)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q4k_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [M, K] @ W.T, W as int32 words [N, K / 256 * 36], on the matrix units."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            base = (kk // 256) * 36
            p = kk % 256
            c = p // 64
            hh = (p % 64) // 32
            ll = p % 32
            word = w[tile_n, base + 4 + 8 * c + ll // 4]
            q = (word >> (8 * (ll % 4) + 4 * hh)[None, :]) & 15
            j = 2 * c + hh
            sh = ((j % 4) * 8)[None, :]
            ba = (w[tile_n, base + 1] >> sh) & 0xFF
            bb = (w[tile_n, base + 2] >> sh) & 0xFF
            bc = (w[tile_n, base + 3] >> sh) & 0xFF
            low = (j < 4)[None, :]
            sc = torch.where(low, ba & 63, (bc & 15) | ((ba >> 6) << 4)).to(F32)
            mn = torch.where(low, bb & 63, (bc >> 4) | ((bb >> 6) << 4)).to(F32)
            dw = w[tile_n, base]
            deq = _f16(dw) * sc * q.to(F32) - _f16(dw >> 16) * mn
            acc = torch.addmm(acc, x[tile_m, tile_k], deq.T.to(x.dtype))
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q4k_mm2(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``q4k_mm`` with the K loop stepping one sub-block (32 weights) at a time, so the
    sub-block's scale and min are decoded once per row of the tile rather than per element:
    an element costs its code word, a shift, a mask and an FMA."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k, block_size=32):
            k0 = tile_k.begin
            base = (k0 // 256) * 36
            j = (k0 % 256) // 32
            c = j // 2
            hh = j % 2
            sh = (j % 4) * 8
            ba = (w[tile_n, base + 1] >> sh) & 0xFF
            bb = (w[tile_n, base + 2] >> sh) & 0xFF
            bc = (w[tile_n, base + 3] >> sh) & 0xFF
            hi = j // 4
            lo = 1 - hi
            sc = (ba & 63) * lo + ((bc & 15) | ((ba >> 6) << 4)) * hi
            mn = (bb & 63) * lo + ((bc >> 4) | ((bb >> 6) << 4)) * hi
            dw = w[tile_n, base]
            dsc = _f16(dw) * sc.to(F32)
            dmn = _f16(dw >> 16) * mn.to(F32)
            ll = tile_k.index % 32
            word = w[tile_n, base + 4 + 8 * c + ll // 4]
            q = (word >> (8 * (ll % 4) + 4 * hh)[None, :]) & 15
            deq = dsc[:, None] * q.to(F32) - dmn[:, None]
            acc = torch.addmm(acc, x[tile_m, tile_k], deq.T.to(x.dtype))
        out[tile_m, tile_n] = acc
    return out


# --------------------------------------------------------------------------------------- Q5_K
# 44 int32 words: d | dmin << 16, 12 scale bytes (as Q4_K), 32 bytes qh, 128 bytes qs.  Weight
# 64 c + 32 hh + l: low 4 bits are nibble hh of qs byte 32 c + l, the 5th bit is bit 2 c + hh of
# qh byte l; sub-block 2 c + hh.


@helion.kernel(backend="metal", static_shapes=True)
def q5k_gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [M, K] @ W.T, W as int32 words [N, K / 256 * 44].  Slots as ``q4k_gemv``; the high
    bits of slot (iq, ir) come from qh words 4 + 2 ir + {0, 1}."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    bk = hl.register_block_size(32, 128)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_k in hl.tile(k // 32, block_size=bk):
            slot = tile_k.index
            blk = slot // 8
            iq = (slot % 8) // 4
            ir = slot % 4
            base = blk * 44
            q1 = base + 12 + 8 * iq + 2 * ir
            w1a = w[tile_n, q1]
            w1b = w[tile_n, q1 + 1]
            w2a = w[tile_n, q1 + 16]
            w2b = w[tile_n, q1 + 17]
            h1 = base + 4 + 2 * ir
            qha = w[tile_n, h1]
            qhb = w[tile_n, h1 + 1]
            dw = w[tile_n, base]
            sh = (16 * iq)[None, :]
            sa = w[tile_n, base + 1] >> sh
            sb = w[tile_n, base + 2] >> sh
            sc = w[tile_n, base + 3] >> sh
            a0 = sa & 0xFF
            a1 = (sa >> 8) & 0xFF
            b0 = sb & 0xFF
            b1 = (sb >> 8) & 0xFF
            c0 = sc & 0xFF
            c1 = (sc >> 8) & 0xFF
            d = _f16(dw)
            dmin = _f16(dw >> 16)
            s_a = d * (a0 & 63).to(F32)
            s_b = d * (a1 & 63).to(F32)
            s_c = d * ((c0 & 15) | ((a0 >> 6) << 4)).to(F32)
            s_d = d * ((c1 & 15) | ((a1 >> 6) << 4)).to(F32)
            m_a = dmin * (b0 & 63).to(F32)
            m_b = dmin * (b1 & 63).to(F32)
            m_c = dmin * ((c0 >> 4) | ((b0 >> 6) << 4)).to(F32)
            m_d = dmin * ((c1 >> 4) | ((b1 >> 6) << 4)).to(F32)
            hb = (2 * iq)[None, :]
            xo = blk * 256 + 64 * iq + 8 * ir
            dot_a = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot_b = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot_c = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot_d = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            sum_a = hl.zeros([tile_m, bk], dtype=F32)
            sum_b = hl.zeros([tile_m, bk], dtype=F32)
            sum_c = hl.zeros([tile_m, bk], dtype=F32)
            sum_d = hl.zeros([tile_m, bk], dtype=F32)
            for t in hl.static_range(8):
                lo = w1a if t < 4 else w1b
                hi = w2a if t < 4 else w2b
                qh = (qha if t < 4 else qhb) >> (8 * (t % 4))
                shift = 8 * (t % 4)
                xa = x[tile_m, xo + t]
                xb = x[tile_m, xo + 32 + t]
                xc = x[tile_m, xo + 128 + t]
                xd = x[tile_m, xo + 160 + t]
                qa = ((lo >> shift) & 15) | (((qh >> hb) & 1) << 4)
                qb = ((lo >> (shift + 4)) & 15) | (((qh >> (hb + 1)) & 1) << 4)
                qc = ((hi >> shift) & 15) | (((qh >> (hb + 4)) & 1) << 4)
                qd = ((hi >> (shift + 4)) & 15) | (((qh >> (hb + 5)) & 1) << 4)
                dot_a = dot_a + qa.to(F32)[None, :, :] * xa[:, None, :]
                dot_b = dot_b + qb.to(F32)[None, :, :] * xb[:, None, :]
                dot_c = dot_c + qc.to(F32)[None, :, :] * xc[:, None, :]
                dot_d = dot_d + qd.to(F32)[None, :, :] * xd[:, None, :]
                sum_a = sum_a + xa
                sum_b = sum_b + xb
                sum_c = sum_c + xc
                sum_d = sum_d + xd
            acc = acc + (s_a[None, :, :] * dot_a + s_b[None, :, :] * dot_b
                         + s_c[None, :, :] * dot_c + s_d[None, :, :] * dot_d)
            acc = acc - (m_a[None, :, :] * sum_a[:, None, :] + m_b[None, :, :] * sum_b[:, None, :]
                         + m_c[None, :, :] * sum_c[:, None, :] + m_d[None, :, :] * sum_d[:, None, :])
        out[tile_m, tile_n] = acc.sum(2)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q5k_gemv2(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``q5k_gemv`` with ``q4k_gemv2``'s in-place codes: the low four bits and the fifth bit of
    a weight are each masked where they sit and multiply x with the factor that undoes their
    position, kept per in-word position and applied once per slot."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    bk = hl.register_block_size(32, 128)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_k in hl.tile(k // 32, block_size=bk):
            slot = tile_k.index
            blk = slot >> 3
            iq = (slot >> 2) & 1
            ir = slot & 3
            base = blk * 44
            q1 = base + 12 + 8 * iq + 2 * ir
            w1a = w[tile_n, q1]
            w1b = w[tile_n, q1 + 1]
            w2a = w[tile_n, q1 + 16]
            w2b = w[tile_n, q1 + 17]
            hsh = (2 * iq)[None, :]
            qha = (w[tile_n, base + 4 + 2 * ir] >> hsh) & 0x33333333
            qhb = (w[tile_n, base + 5 + 2 * ir] >> hsh) & 0x33333333
            dw = w[tile_n, base]
            sh = (16 * iq)[None, :]
            sa = w[tile_n, base + 1] >> sh
            sb = w[tile_n, base + 2] >> sh
            sc = w[tile_n, base + 3] >> sh
            a0 = sa & 0xFF
            a1 = (sa >> 8) & 0xFF
            b0 = sb & 0xFF
            b1 = (sb >> 8) & 0xFF
            c0 = sc & 0xFF
            c1 = (sc >> 8) & 0xFF
            d = _f16(dw)
            dmin = _f16(dw >> 16)
            s_a = d * (a0 & 63).to(F32)
            s_b = d * (a1 & 63).to(F32)
            s_c = d * ((c0 & 15) | ((a0 >> 6) << 4)).to(F32)
            s_d = d * ((c1 & 15) | ((a1 >> 6) << 4)).to(F32)
            m_a = dmin * (b0 & 63).to(F32)
            m_b = dmin * (b1 & 63).to(F32)
            m_c = dmin * ((c0 >> 4) | ((b0 >> 6) << 4)).to(F32)
            m_d = dmin * ((c1 >> 4) | ((b1 >> 6) << 4)).to(F32)
            xo = blk * 256 + 64 * iq + 8 * ir
            sum_a = hl.zeros([tile_m, bk], dtype=F32)
            sum_b = hl.zeros([tile_m, bk], dtype=F32)
            sum_c = hl.zeros([tile_m, bk], dtype=F32)
            sum_d = hl.zeros([tile_m, bk], dtype=F32)
            dot_a = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot_b = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot_c = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot_d = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            for e in hl.static_range(4):
                pa = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                pb = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                pc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                pd = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                ha = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                hb = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                hc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                hd = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                for half in hl.static_range(2):
                    t = 4 * half + e
                    lo = w1a if half == 0 else w1b
                    hi = w2a if half == 0 else w2b
                    qh = qha if half == 0 else qhb
                    xa = x[tile_m, xo + t]
                    xb = x[tile_m, xo + 32 + t]
                    xc = x[tile_m, xo + 128 + t]
                    xd = x[tile_m, xo + 160 + t]
                    pa = pa + (lo & (15 << (8 * e))).to(F32)[None, :, :] * xa[:, None, :]
                    pc = pc + (hi & (15 << (8 * e))).to(F32)[None, :, :] * xc[:, None, :]
                    ha = ha + (qh & (1 << (8 * e))).to(F32)[None, :, :] * xa[:, None, :]
                    hb = hb + (qh & (2 << (8 * e))).to(F32)[None, :, :] * xb[:, None, :]
                    hc = hc + (qh & (16 << (8 * e))).to(F32)[None, :, :] * xc[:, None, :]
                    hd = hd + (qh & (32 << (8 * e))).to(F32)[None, :, :] * xd[:, None, :]
                    if e < 3:
                        pb = pb + (lo & (240 << (8 * e))).to(F32)[None, :, :] * xb[:, None, :]
                        pd = pd + (hi & (240 << (8 * e))).to(F32)[None, :, :] * xd[:, None, :]
                    else:
                        pb = pb + ((lo >> 28) & 15).to(F32)[None, :, :] * xb[:, None, :]
                        pd = pd + ((hi >> 28) & 15).to(F32)[None, :, :] * xd[:, None, :]
                    sum_a = sum_a + xa
                    sum_b = sum_b + xb
                    sum_c = sum_c + xc
                    sum_d = sum_d + xd
                fa = 1.0 / (1 << (8 * e))
                fb = 1.0 / (1 << (8 * e + 4)) if e < 3 else 1.0
                ga = 16.0 / (1 << (8 * e))
                gb = 16.0 / (1 << (8 * e + 1))
                gc = 16.0 / (1 << (8 * e + 4))
                gd = 16.0 / (1 << (8 * e + 5))
                dot_a = dot_a + pa * fa + ha * ga
                dot_b = dot_b + pb * fb + hb * gb
                dot_c = dot_c + pc * fa + hc * gc
                dot_d = dot_d + pd * fb + hd * gd
            acc = acc + (s_a[None, :, :] * dot_a + s_b[None, :, :] * dot_b
                         + s_c[None, :, :] * dot_c + s_d[None, :, :] * dot_d)
            acc = acc - (m_a[None, :, :] * sum_a[:, None, :] + m_b[None, :, :] * sum_b[:, None, :]
                         + m_c[None, :, :] * sum_c[:, None, :] + m_d[None, :, :] * sum_d[:, None, :])
        out[tile_m, tile_n] = acc.sum(2)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q5k_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [M, K] @ W.T, W as int32 words [N, K / 256 * 44], on the matrix units."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            base = (kk // 256) * 44
            p = kk % 256
            c = p // 64
            hh = (p % 64) // 32
            ll = p % 32
            word = w[tile_n, base + 12 + 8 * c + ll // 4]
            qhw = w[tile_n, base + 4 + ll // 4]
            q = ((word >> (8 * (ll % 4) + 4 * hh)[None, :]) & 15) | (
                ((qhw >> (8 * (ll % 4) + 2 * c + hh)[None, :]) & 1) << 4
            )
            j = 2 * c + hh
            sh = ((j % 4) * 8)[None, :]
            ba = (w[tile_n, base + 1] >> sh) & 0xFF
            bb = (w[tile_n, base + 2] >> sh) & 0xFF
            bc = (w[tile_n, base + 3] >> sh) & 0xFF
            low = (j < 4)[None, :]
            sc = torch.where(low, ba & 63, (bc & 15) | ((ba >> 6) << 4)).to(F32)
            mn = torch.where(low, bb & 63, (bc >> 4) | ((bb >> 6) << 4)).to(F32)
            dw = w[tile_n, base]
            deq = _f16(dw) * sc * q.to(F32) - _f16(dw >> 16) * mn
            acc = torch.addmm(acc, x[tile_m, tile_k], deq.T)
        out[tile_m, tile_n] = acc
    return out


# --------------------------------------------------------------------------------------- Q6_K
# 105 int16 words (210 bytes is not a multiple of 4): ql bytes 0..127, qh bytes 128..191, int8
# scales at bytes 192..207, d at bytes 208..209.  Weight 128 h + 32 g + l: low 4 bits are nibble
# g // 2 of ql byte 64 h + 32 (g % 2) + l, high 2 bits are bits 2 g, 2 g + 1 of qh byte
# 32 h + l, scale byte 8 h + 2 g + l // 16; value d * scale * (code - 32).


@helion.kernel(backend="metal", static_shapes=True)
def q6k_gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [M, K] @ W.T, W as int16 words [N, K / 256 * 105].  Slot (block, h, r) of a lane covers
    weights 128 h + 32 g + 8 r + t for g < 4, t < 8: ql words 32 h + 4 r + {0..3} (g = 0, 2) and
    32 h + 16 + 4 r + {0..3} (g = 1, 3), qh words 64 + 16 h + 4 r + {0..3}, scales
    8 h + 2 g + r // 2."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    bk = hl.register_block_size(32, 128)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_k in hl.tile(k // 32, block_size=bk):
            slot = tile_k.index
            blk = slot // 8
            h = (slot % 8) // 4
            r = slot % 4
            base = blk * 105
            qa = base + 32 * h + 4 * r
            qhb = base + 64 + 16 * h + 4 * r
            sbase = base + 96 + 4 * h
            ssh = (8 * (r // 2))[None, :]
            sc0 = ((w[tile_n, sbase].to(torch.int32) >> ssh) & 0xFF).to(torch.int8).to(F32)
            sc1 = ((w[tile_n, sbase + 1].to(torch.int32) >> ssh) & 0xFF).to(torch.int8).to(F32)
            sc2 = ((w[tile_n, sbase + 2].to(torch.int32) >> ssh) & 0xFF).to(torch.int8).to(F32)
            sc3 = ((w[tile_n, sbase + 3].to(torch.int32) >> ssh) & 0xFF).to(torch.int8).to(F32)
            d = _f16(w[tile_n, base + 104].to(torch.int32))
            xo = blk * 256 + 128 * h + 8 * r
            dot0 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot1 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot2 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot3 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            for u in hl.static_range(4):
                la = w[tile_n, qa + u].to(torch.int32)
                lb = w[tile_n, qa + 16 + u].to(torch.int32)
                hq = w[tile_n, qhb + u].to(torch.int32)
                for e in hl.static_range(2):
                    t = 2 * u + e
                    bsh = 8 * e
                    x0 = x[tile_m, xo + t]
                    x1 = x[tile_m, xo + 32 + t]
                    x2 = x[tile_m, xo + 64 + t]
                    x3 = x[tile_m, xo + 96 + t]
                    hv = hq >> bsh
                    c0 = (((la >> bsh) & 15) | ((hv & 3) << 4)) - 32
                    c1 = (((lb >> bsh) & 15) | (((hv >> 2) & 3) << 4)) - 32
                    c2 = (((la >> (bsh + 4)) & 15) | (((hv >> 4) & 3) << 4)) - 32
                    c3 = (((lb >> (bsh + 4)) & 15) | (((hv >> 6) & 3) << 4)) - 32
                    dot0 = dot0 + c0.to(F32)[None, :, :] * x0[:, None, :]
                    dot1 = dot1 + c1.to(F32)[None, :, :] * x1[:, None, :]
                    dot2 = dot2 + c2.to(F32)[None, :, :] * x2[:, None, :]
                    dot3 = dot3 + c3.to(F32)[None, :, :] * x3[:, None, :]
            acc = acc + d[None, :, :] * (sc0[None, :, :] * dot0 + sc1[None, :, :] * dot1
                                         + sc2[None, :, :] * dot2 + sc3[None, :, :] * dot3)
        out[tile_m, tile_n] = acc.sum(2)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q6k_gemv2(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``q6k_gemv`` with in-place codes: of a weight's 6-bit code the low nibble and the two high
    bits are masked where they sit in their int16 words; ``- 32`` becomes ``- 32 sum(x)`` per
    sub-block."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    bk = hl.register_block_size(32, 128)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_k in hl.tile(k // 32, block_size=bk):
            slot = tile_k.index
            blk = slot >> 3
            h = (slot >> 2) & 1
            r = slot & 3
            base = blk * 105
            qa = base + 32 * h + 4 * r
            qhb = base + 64 + 16 * h + 4 * r
            sbase = base + 96 + 4 * h
            ssh = (8 * (r >> 1))[None, :]
            sc0 = ((w[tile_n, sbase].to(torch.int32) >> ssh) & 0xFF).to(torch.int8).to(F32)
            sc1 = ((w[tile_n, sbase + 1].to(torch.int32) >> ssh) & 0xFF).to(torch.int8).to(F32)
            sc2 = ((w[tile_n, sbase + 2].to(torch.int32) >> ssh) & 0xFF).to(torch.int8).to(F32)
            sc3 = ((w[tile_n, sbase + 3].to(torch.int32) >> ssh) & 0xFF).to(torch.int8).to(F32)
            d = _f16(w[tile_n, base + 104].to(torch.int32))
            xo = blk * 256 + 128 * h + 8 * r
            dot0 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot1 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot2 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            dot3 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            sum0 = hl.zeros([tile_m, bk], dtype=F32)
            sum1 = hl.zeros([tile_m, bk], dtype=F32)
            sum2 = hl.zeros([tile_m, bk], dtype=F32)
            sum3 = hl.zeros([tile_m, bk], dtype=F32)
            for e in hl.static_range(2):
                l0 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                l1 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                l2 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                l3 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                u0 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                u1 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                u2 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                u3 = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                for u in hl.static_range(4):
                    la = w[tile_n, qa + u].to(torch.int32)
                    lb = w[tile_n, qa + 16 + u].to(torch.int32)
                    hq = w[tile_n, qhb + u].to(torch.int32)
                    t = 2 * u + e
                    x0 = x[tile_m, xo + t]
                    x1 = x[tile_m, xo + 32 + t]
                    x2 = x[tile_m, xo + 64 + t]
                    x3 = x[tile_m, xo + 96 + t]
                    l0 = l0 + (la & (15 << (8 * e))).to(F32)[None, :, :] * x0[:, None, :]
                    l1 = l1 + (lb & (15 << (8 * e))).to(F32)[None, :, :] * x1[:, None, :]
                    l2 = l2 + (la & (240 << (8 * e))).to(F32)[None, :, :] * x2[:, None, :]
                    l3 = l3 + (lb & (240 << (8 * e))).to(F32)[None, :, :] * x3[:, None, :]
                    u0 = u0 + (hq & (3 << (8 * e))).to(F32)[None, :, :] * x0[:, None, :]
                    u1 = u1 + (hq & (12 << (8 * e))).to(F32)[None, :, :] * x1[:, None, :]
                    u2 = u2 + (hq & (48 << (8 * e))).to(F32)[None, :, :] * x2[:, None, :]
                    u3 = u3 + (hq & (192 << (8 * e))).to(F32)[None, :, :] * x3[:, None, :]
                    sum0 = sum0 + x0
                    sum1 = sum1 + x1
                    sum2 = sum2 + x2
                    sum3 = sum3 + x3
                f = 1.0 / (1 << (8 * e))
                dot0 = dot0 + l0 * f + u0 * (16.0 * f)
                dot1 = dot1 + l1 * f + u1 * (4.0 * f)
                dot2 = dot2 + l2 * (f / 16.0) + u2 * f
                dot3 = dot3 + l3 * (f / 16.0) + u3 * (f / 4.0)
            acc = acc + d[None, :, :] * (
                sc0[None, :, :] * (dot0 - 32.0 * sum0[:, None, :])
                + sc1[None, :, :] * (dot1 - 32.0 * sum1[:, None, :])
                + sc2[None, :, :] * (dot2 - 32.0 * sum2[:, None, :])
                + sc3[None, :, :] * (dot3 - 32.0 * sum3[:, None, :])
            )
        out[tile_m, tile_n] = acc.sum(2)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q6k_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [M, K] @ W.T, W as int16 words [N, K / 256 * 105], on the matrix units."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            base = (kk // 256) * 105
            p = kk % 256
            h = p // 128
            g = (p % 128) // 32
            ll = p % 32
            qlw = w[tile_n, base + 32 * h + 16 * (g % 2) + ll // 2].to(torch.int32)
            qhw = w[tile_n, base + 64 + 16 * h + ll // 2].to(torch.int32)
            scw = w[tile_n, base + 96 + 4 * h + g].to(torch.int32)
            code = ((qlw >> (8 * (ll % 2) + 4 * (g // 2))[None, :]) & 15) | (
                ((qhw >> (8 * (ll % 2) + 2 * g)[None, :]) & 3) << 4
            )
            sc = ((scw >> (8 * (ll // 16))[None, :]) & 0xFF).to(torch.int8).to(F32)
            d = _f16(w[tile_n, base + 104].to(torch.int32))
            deq = d * sc * (code - 32).to(F32)
            acc = torch.addmm(acc, x[tile_m, tile_k], deq.T)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q4k_mm_widen(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``q4k_mm`` reading x as a 16-bit view it widens to float32 (Helion's few-row form)."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=F32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            base = (kk // 256) * 36
            p = kk % 256
            c = p // 64
            hh = (p % 64) // 32
            ll = p % 32
            word = w[tile_n, base + 4 + 8 * c + ll // 4]
            q = (word >> (8 * (ll % 4) + 4 * hh)[None, :]) & 15
            j = 2 * c + hh
            sh = ((j % 4) * 8)[None, :]
            ba = (w[tile_n, base + 1] >> sh) & 0xFF
            bb = (w[tile_n, base + 2] >> sh) & 0xFF
            bc = (w[tile_n, base + 3] >> sh) & 0xFF
            low = (j < 4)[None, :]
            sc = torch.where(low, ba & 63, (bc & 15) | ((ba >> 6) << 4)).to(F32)
            mn = torch.where(low, bb & 63, (bc >> 4) | ((bb >> 6) << 4)).to(F32)
            dw = w[tile_n, base]
            deq = _f16(dw) * sc * q.to(F32) - _f16(dw >> 16) * mn
            acc = torch.addmm(acc, x[tile_m, tile_k].to(F32), deq.T)
        out[tile_m, tile_n] = acc
    return out


# ------------------------------------------------------------------- rows of a matrix (embedding)
# An embedding's lookup dequantizes the rows of its token ids, each weight on its own: Q4_K as
# llama.cpp's dequantize_row_q4_K (d * scale * code - dmin * min), Q6_K as dequantize_row_q6_K
# (d * scale * (code - 32)), in float32.


@helion.kernel(backend="metal", static_shapes=False)
def q4k_rows(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Rows ``idx`` (int64 [T]) of a Q4_K matrix (int32 words [N, K / 256 * 36]): float32 [T, K].
    Weight p of a super-block: code nibble (p % 64) // 32 of code byte 32 (p // 64) + p % 32,
    sub-block 2 (p // 64) + (p % 64) // 32."""
    t = idx.size(0)
    k = hl.specialize(w.size(1)) // 36 * QK_K
    out = torch.empty([t, k], dtype=F32, device=w.device)
    for tile_t, tile_j in hl.tile([t, k]):
        r = idx[tile_t]
        j = tile_j.index
        base = (j // QK_K) * 36
        p = j % QK_K
        c = p // 64
        hi = (p % 64) // 32
        byte = 32 * c + p % 32
        sub = 2 * c + hi
        code = (w[r, base + 4 + byte // 4] >> (8 * (byte % 4) + 4 * hi)[None, :]) & 15
        sh = (8 * (sub % 4))[None, :]
        a = (w[r, base + 1] >> sh) & 0xFF
        b = (w[r, base + 2] >> sh) & 0xFF
        e = (w[r, base + 3] >> sh) & 0xFF
        low = (sub < 4)[None, :]
        sc = torch.where(low, a & 63, (e & 15) | ((a >> 6) << 4))
        mn = torch.where(low, b & 63, (e >> 4) | ((b >> 6) << 4))
        dw = w[r, base]
        out[tile_t, tile_j] = _f16(dw) * sc.to(F32) * code.to(F32) - _f16(dw >> 16) * mn.to(F32)
    return out


@helion.kernel(backend="metal", static_shapes=False)
def q6k_rows(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Rows ``idx`` (int64 [T]) of a Q6_K matrix (int16 words [N, K / 256 * 105]): float32 [T, K].
    Weight 128 h + 32 g + l of a super-block (the layout above ``q6k_gemv``)."""
    t = idx.size(0)
    k = hl.specialize(w.size(1)) // 105 * QK_K
    out = torch.empty([t, k], dtype=F32, device=w.device)
    for tile_t, tile_j in hl.tile([t, k]):
        r = idx[tile_t]
        j = tile_j.index
        base = (j // QK_K) * 105
        p = j % QK_K
        h = p // 128
        g = (p % 128) // 32
        el = p % 32
        qb = 64 * h + 32 * (g % 2) + el
        lo = (w[r, base + qb // 2].to(torch.int32) >> (8 * (qb % 2) + 4 * (g // 2))[None, :]) & 15
        hb = w[r, base + 64 + 16 * h + el // 2].to(torch.int32) >> (8 * (el % 2) + 2 * g)[None, :]
        code = lo | ((hb & 3) << 4)
        sw = w[r, base + 96 + 4 * h + g].to(torch.int32) >> (8 * (el // 16))[None, :]
        scale = (sw & 0xFF).to(torch.int8).to(F32)
        d = _f16(w[r, base + 104].to(torch.int32))
        out[tile_t, tile_j] = d * scale * (code - 32).to(F32)
    return out
