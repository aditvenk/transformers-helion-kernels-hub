"""Helion kernels for transformers' Metal affine format (``MetalConfig``), the format of mlx-lm's
4-bit checkpoints.

A weight ``[N, K]`` is stored as

- ``w``: ``[N, K / 8]`` 32-bit words, 8 codes per word in K order (code ``j`` of a word in bits
  ``4j .. 4j + 3``), passed here as int32 (transformers keeps uint32; a view, no copy);
- ``s``, ``b``: ``[N, K / G]`` scales and biases, one per group of ``G`` weights along K (64 for
  mlx-lm's checkpoints), so a weight is ``s * q + b``.

x and the output have the model's dtype (float16 for mlx-community's checkpoints: the dtype their
scales are stored in, which mlx-lm computes in); every sum is float32, as in MLX's kernels.

- ``aff_gemvw``: one or two rows.  A lane per code word: the word's 8 codes are multiplied in
  place (``word & (15 << 4j)`` is the code times ``16**j``, against x scaled by ``16**-j``,
  both exact in float32), so a weight costs a mask, a convert and an FMA per row.
- ``aff_mm``: three or more rows, on the matrix units: each K tile of the weight is dequantized
  in registers and multiplied as an 8x8 fragment matmul (float32 operands, the same rate as
  float16 on M4).
- ``aff_mm_h``: ``aff_mm`` with the dequantized weight rounded to x's dtype (float16 or
  bfloat16 operands, float32 accumulation), as MLX's neural-accelerator kernels compute
  (``affine.mlx_rounds`` says where); an M5's neural accelerators run matmuls on half and bfloat
  operands, on float ones no faster than the 8x8 simdgroup MMAs.
- ``aff_mm_pair``, ``aff_mm_h_pair``, ``aff_gemvw_pair``: two weights on one input in one launch
  (an MLP's gate and up projections): one launch instead of two.
- ``aff_gdn_in_gemvw``, ``aff_gdn_in_mm``: the Gated DeltaNet layer's four input projections (qkv,
  z, beta and alpha logits) in one launch.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

F32 = torch.float32


# ----------------------------------------------------------------------------- one or two rows


def _gemvw_step(x, w, s, b, tile_m, tile_n, tile_w, bk, wpg):
    """One word-lane step: the partial sums of words ``tile_w`` (``wpg`` words per group)."""
    wi = tile_w.index
    sc = s[tile_n, wi // wpg].to(F32)
    bi = b[tile_n, wi // wpg].to(F32)
    word = w[tile_n, wi]
    dot = hl.zeros([tile_m, tile_n, bk], dtype=F32)
    xs = hl.zeros([tile_m, bk], dtype=F32)
    for j in hl.static_range(8):
        xv = x[tile_m, 8 * wi + j].to(F32)
        if j < 7:
            code = (word & (15 << (4 * j))).to(F32)
            xq = xv * (1.0 / (1 << (4 * j)))
        else:
            code = ((word >> 28) & 15).to(F32)
            xq = xv
        dot = dot + code[None, :, :] * xq[:, None, :]
        xs = xs + xv
    return sc[None, :, :] * dot + bi[None, :, :] * xs[:, None, :]


@helion.kernel(backend="metal", static_shapes=True)
def aff_gemvw(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """x [M, K] @ dequant(w, s, b).T for one or two rows."""
    m, k = x.size()
    n = w.size(0)
    wpg = k // s.size(1) // 8
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    bk = hl.register_block_size(32, 512)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_w in hl.tile(k // 8, block_size=bk):
            acc = acc + _gemvw_step(x, w, s, b, tile_m, tile_n, tile_w, bk, wpg)
        out[tile_m, tile_n] = acc.sum(2).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def aff_gemvw_pair(x: torch.Tensor, w1: torch.Tensor, s1: torch.Tensor, b1: torch.Tensor,
                   w2: torch.Tensor, s2: torch.Tensor, b2: torch.Tensor):
    """``aff_gemvw`` of two weights on one x, in one launch."""
    m, k = x.size()
    n1 = w1.size(0)
    n2 = w2.size(0)
    wpg = k // s1.size(1) // 8
    out1 = torch.empty([m, n1], dtype=x.dtype, device=x.device)
    out2 = torch.empty([m, n2], dtype=x.dtype, device=x.device)
    bk = hl.register_block_size(32, 512)
    bk2 = hl.register_block_size(32, 512)
    for tile_m, tile_n in hl.tile([m, n1]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_w in hl.tile(k // 8, block_size=bk):
            acc = acc + _gemvw_step(x, w1, s1, b1, tile_m, tile_n, tile_w, bk, wpg)
        out1[tile_m, tile_n] = acc.sum(2).to(out1.dtype)
    for tile_m2, tile_n2 in hl.tile([m, n2]):
        acc2 = hl.zeros([tile_m2, tile_n2, bk2], dtype=F32)
        for tile_w2 in hl.tile(k // 8, block_size=bk2):
            acc2 = acc2 + _gemvw_step(x, w2, s2, b2, tile_m2, tile_n2, tile_w2, bk2, wpg)
        out2[tile_m2, tile_n2] = acc2.sum(2).to(out2.dtype)
    return out1, out2


@helion.kernel(backend="metal", static_shapes=True)
def aff_gdn_in_gemvw(x: torch.Tensor, w1: torch.Tensor, s1: torch.Tensor, b1: torch.Tensor,
                     w2: torch.Tensor, s2: torch.Tensor, b2: torch.Tensor,
                     w3: torch.Tensor, s3: torch.Tensor, b3: torch.Tensor,
                     w4: torch.Tensor, s4: torch.Tensor, b4: torch.Tensor):
    """One or two rows: x @ W.T for the Gated DeltaNet layer's four input projections."""
    m, k = x.size()
    n1 = w1.size(0)
    n2 = w2.size(0)
    n3 = w3.size(0)
    n4 = w4.size(0)
    wpg = k // s1.size(1) // 8
    out1 = torch.empty([m, n1], dtype=x.dtype, device=x.device)
    out2 = torch.empty([m, n2], dtype=x.dtype, device=x.device)
    out3 = torch.empty([m, n3], dtype=x.dtype, device=x.device)
    out4 = torch.empty([m, n4], dtype=x.dtype, device=x.device)
    bk1 = hl.register_block_size(32, 512)
    bk2 = hl.register_block_size(32, 512)
    bk3 = hl.register_block_size(32, 512)
    bk4 = hl.register_block_size(32, 512)
    for tile_m, tile_n in hl.tile([m, n1]):
        acc = hl.zeros([tile_m, tile_n, bk1], dtype=F32)
        for tile_w in hl.tile(k // 8, block_size=bk1):
            acc = acc + _gemvw_step(x, w1, s1, b1, tile_m, tile_n, tile_w, bk1, wpg)
        out1[tile_m, tile_n] = acc.sum(2).to(out1.dtype)
    for tile_m2, tile_n2 in hl.tile([m, n2]):
        acc2 = hl.zeros([tile_m2, tile_n2, bk2], dtype=F32)
        for tile_w2 in hl.tile(k // 8, block_size=bk2):
            acc2 = acc2 + _gemvw_step(x, w2, s2, b2, tile_m2, tile_n2, tile_w2, bk2, wpg)
        out2[tile_m2, tile_n2] = acc2.sum(2).to(out2.dtype)
    for tile_m3, tile_n3 in hl.tile([m, n3]):
        acc3 = hl.zeros([tile_m3, tile_n3, bk3], dtype=F32)
        for tile_w3 in hl.tile(k // 8, block_size=bk3):
            acc3 = acc3 + _gemvw_step(x, w3, s3, b3, tile_m3, tile_n3, tile_w3, bk3, wpg)
        out3[tile_m3, tile_n3] = acc3.sum(2).to(out3.dtype)
    for tile_m4, tile_n4 in hl.tile([m, n4]):
        acc4 = hl.zeros([tile_m4, tile_n4, bk4], dtype=F32)
        for tile_w4 in hl.tile(k // 8, block_size=bk4):
            acc4 = acc4 + _gemvw_step(x, w4, s4, b4, tile_m4, tile_n4, tile_w4, bk4, wpg)
        out4[tile_m4, tile_n4] = acc4.sum(2).to(out4.dtype)
    return out1, out2, out3, out4


# ------------------------------------------------------------- three or more rows: matrix units
#
# The dequantization is written out in each root: the fragment lowering refuses a matmul operand
# built in a helper function.


@helion.kernel(backend="metal", static_shapes=True)
def aff_mm(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """x [M, K] @ dequant(w, s, b).T on the matrix units (float32 operands)."""
    m, k = x.size()
    n = w.size(0)
    gs = k // s.size(1)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            q = (w[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15
            deq = s[tile_n, kk // gs].to(F32) * q.to(F32) + b[tile_n, kk // gs].to(F32)
            acc = torch.addmm(acc, x[tile_m, tile_k].to(F32), deq.T)
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def aff_mm_h(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``aff_mm`` with operands in x's dtype (bfloat16 or float16; float32 accumulation): the
    dequantized weight is rounded to that dtype before the multiply, as MLX's kernels round it
    from 4 rows."""
    m, k = x.size()
    n = w.size(0)
    gs = k // s.size(1)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            q = (w[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15
            deq = s[tile_n, kk // gs].to(F32) * q.to(F32) + b[tile_n, kk // gs].to(F32)
            acc = hl.dot(x[tile_m, tile_k], deq.to(x.dtype).T, acc=acc)
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def aff_mm_pair(x: torch.Tensor, w1: torch.Tensor, s1: torch.Tensor, b1: torch.Tensor,
                w2: torch.Tensor, s2: torch.Tensor, b2: torch.Tensor):
    """``aff_mm`` of two weights on one x, in one launch."""
    m, k = x.size()
    n1 = w1.size(0)
    n2 = w2.size(0)
    gs = k // s1.size(1)
    out1 = torch.empty([m, n1], dtype=x.dtype, device=x.device)
    out2 = torch.empty([m, n2], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n1]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            q = (w1[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15
            deq = s1[tile_n, kk // gs].to(F32) * q.to(F32) + b1[tile_n, kk // gs].to(F32)
            acc = torch.addmm(acc, x[tile_m, tile_k].to(F32), deq.T)
        out1[tile_m, tile_n] = acc.to(out1.dtype)
    for tile_m2, tile_n2 in hl.tile([m, n2]):
        acc2 = hl.zeros([tile_m2, tile_n2], dtype=F32)
        for tile_k2 in hl.tile(k):
            kk2 = tile_k2.index
            q2 = (w2[tile_n2, kk2 // 8] >> (4 * (kk2 % 8))[None, :]) & 15
            deq2 = s2[tile_n2, kk2 // gs].to(F32) * q2.to(F32) + b2[tile_n2, kk2 // gs].to(F32)
            acc2 = torch.addmm(acc2, x[tile_m2, tile_k2].to(F32), deq2.T)
        out2[tile_m2, tile_n2] = acc2.to(out2.dtype)
    return out1, out2


@helion.kernel(backend="metal", static_shapes=True)
def aff_mm_h_pair(x: torch.Tensor, w1: torch.Tensor, s1: torch.Tensor, b1: torch.Tensor,
                  w2: torch.Tensor, s2: torch.Tensor, b2: torch.Tensor):
    """``aff_mm_h`` of two weights on one x, in one launch."""
    m, k = x.size()
    n1 = w1.size(0)
    n2 = w2.size(0)
    gs = k // s1.size(1)
    out1 = torch.empty([m, n1], dtype=x.dtype, device=x.device)
    out2 = torch.empty([m, n2], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n1]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            q = (w1[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15
            deq = s1[tile_n, kk // gs].to(F32) * q.to(F32) + b1[tile_n, kk // gs].to(F32)
            acc = hl.dot(x[tile_m, tile_k], deq.to(x.dtype).T, acc=acc)
        out1[tile_m, tile_n] = acc.to(out1.dtype)
    for tile_m2, tile_n2 in hl.tile([m, n2]):
        acc2 = hl.zeros([tile_m2, tile_n2], dtype=F32)
        for tile_k2 in hl.tile(k):
            kk2 = tile_k2.index
            q2 = (w2[tile_n2, kk2 // 8] >> (4 * (kk2 % 8))[None, :]) & 15
            deq2 = s2[tile_n2, kk2 // gs].to(F32) * q2.to(F32) + b2[tile_n2, kk2 // gs].to(F32)
            acc2 = hl.dot(x[tile_m2, tile_k2], deq2.to(x.dtype).T, acc=acc2)
        out2[tile_m2, tile_n2] = acc2.to(out2.dtype)
    return out1, out2


@helion.kernel(backend="metal", static_shapes=True)
def aff_gdn_in_mm(x: torch.Tensor, w1: torch.Tensor, s1: torch.Tensor, b1: torch.Tensor,
                  w2: torch.Tensor, s2: torch.Tensor, b2: torch.Tensor,
                  w3: torch.Tensor, s3: torch.Tensor, b3: torch.Tensor,
                  w4: torch.Tensor, s4: torch.Tensor, b4: torch.Tensor,
                  r1: int, r2: int, r3: int, r4: int):
    """``aff_gdn_in_gemvw`` for three or more rows, on the matrix units (float32 operands); a weight
    whose flag ``r<i>`` is 1 is rounded to x's dtype first (``affine.mlx_rounds``: the products of
    x's dtype MLX's kernels form, accumulated in float32)."""
    m, k = x.size()
    n1 = w1.size(0)
    n2 = w2.size(0)
    n3 = w3.size(0)
    n4 = w4.size(0)
    gs = k // s1.size(1)
    r1 = hl.specialize(r1)
    r2 = hl.specialize(r2)
    r3 = hl.specialize(r3)
    r4 = hl.specialize(r4)
    out1 = torch.empty([m, n1], dtype=x.dtype, device=x.device)
    out2 = torch.empty([m, n2], dtype=x.dtype, device=x.device)
    out3 = torch.empty([m, n3], dtype=x.dtype, device=x.device)
    out4 = torch.empty([m, n4], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n1]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            kk = tile_k.index
            q = (w1[tile_n, kk // 8] >> (4 * (kk % 8))[None, :]) & 15
            deq = s1[tile_n, kk // gs].to(F32) * q.to(F32) + b1[tile_n, kk // gs].to(F32)
            if r1:
                deq = deq.to(x.dtype).to(F32)
            acc = torch.addmm(acc, x[tile_m, tile_k].to(F32), deq.T)
        out1[tile_m, tile_n] = acc.to(out1.dtype)
    for tile_m2, tile_n2 in hl.tile([m, n2]):
        acc2 = hl.zeros([tile_m2, tile_n2], dtype=F32)
        for tile_k2 in hl.tile(k):
            kk2 = tile_k2.index
            q2 = (w2[tile_n2, kk2 // 8] >> (4 * (kk2 % 8))[None, :]) & 15
            deq2 = s2[tile_n2, kk2 // gs].to(F32) * q2.to(F32) + b2[tile_n2, kk2 // gs].to(F32)
            if r2:
                deq2 = deq2.to(x.dtype).to(F32)
            acc2 = torch.addmm(acc2, x[tile_m2, tile_k2].to(F32), deq2.T)
        out2[tile_m2, tile_n2] = acc2.to(out2.dtype)
    for tile_m3, tile_n3 in hl.tile([m, n3]):
        acc3 = hl.zeros([tile_m3, tile_n3], dtype=F32)
        for tile_k3 in hl.tile(k):
            kk3 = tile_k3.index
            q3 = (w3[tile_n3, kk3 // 8] >> (4 * (kk3 % 8))[None, :]) & 15
            deq3 = s3[tile_n3, kk3 // gs].to(F32) * q3.to(F32) + b3[tile_n3, kk3 // gs].to(F32)
            if r3:
                deq3 = deq3.to(x.dtype).to(F32)
            acc3 = torch.addmm(acc3, x[tile_m3, tile_k3].to(F32), deq3.T)
        out3[tile_m3, tile_n3] = acc3.to(out3.dtype)
    for tile_m4, tile_n4 in hl.tile([m, n4]):
        acc4 = hl.zeros([tile_m4, tile_n4], dtype=F32)
        for tile_k4 in hl.tile(k):
            kk4 = tile_k4.index
            q4 = (w4[tile_n4, kk4 // 8] >> (4 * (kk4 % 8))[None, :]) & 15
            deq4 = s4[tile_n4, kk4 // gs].to(F32) * q4.to(F32) + b4[tile_n4, kk4 // gs].to(F32)
            if r4:
                deq4 = deq4.to(x.dtype).to(F32)
            acc4 = torch.addmm(acc4, x[tile_m4, tile_k4].to(F32), deq4.T)
        out4[tile_m4, tile_n4] = acc4.to(out4.dtype)
    return out1, out2, out3, out4


def dequantize(w: torch.Tensor, s: torch.Tensor, b: torch.Tensor, dtype=torch.float32,
               chunk: int = 8192) -> torch.Tensor:
    """Reference: the dense ``[N, K]`` weight (torch ops, ``chunk`` rows at a time; for tests and
    the embedding)."""
    n, kw = w.shape
    k = kw * 8
    words = w.view(torch.int32) if w.dtype != torch.int32 else w
    shifts = torch.arange(0, 32, 4, device=w.device, dtype=torch.int32)
    out = torch.empty(n, k, dtype=dtype, device=w.device)
    for r in range(0, n, chunk):
        q = (words[r:r + chunk].unsqueeze(-1) >> shifts) & 15                  # [rows, K/8, 8]
        q = q.reshape(q.shape[0], s.shape[1], -1).to(torch.float32)            # [rows, groups, G]
        deq = q * s[r:r + chunk].to(torch.float32).unsqueeze(-1) + b[r:r + chunk].to(torch.float32).unsqueeze(-1)
        out[r:r + chunk] = deq.reshape(-1, k).to(dtype)
    return out
