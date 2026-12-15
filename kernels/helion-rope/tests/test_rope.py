from __future__ import annotations

import pytest
import torch

DEV = "mps"


def eager(q, k, cos, sin):
    """transformers' apply_rotary_pos_emb, each op in the inputs' dtype."""
    def rot(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)

    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + rot(q) * sin, k * cos + rot(k) * sin


def rotary_inputs(h, hkv, t, d, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    # q and k as transformers makes them: [B, T, H*D] projections viewed as [B, H, T, D]
    q = torch.randn(1, t, h * d, generator=g).view(1, t, h, d).transpose(1, 2)
    k = torch.randn(1, t, hkv * d, generator=g).view(1, t, hkv, d).transpose(1, 2)
    inv = 1.0 / (500000.0 ** (torch.arange(0, d, 2).float() / d))
    ang = torch.arange(1000, 1000 + t).float()[:, None] * inv[None, :]
    emb = torch.cat((ang, ang), dim=-1)[None]
    return [x.to(dtype).to(DEV) for x in (q, k, emb.cos(), emb.sin())]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("t", [1, 5, 300])
@pytest.mark.parametrize("heads", [(32, 8, 128), (16, 8, 256)])
def test_rotary_matches_float32_rotation(load, dtype, t, heads):
    """The kernel rotates in float32 and rounds once: equal to the float32 rotation of the same
    (rounded) inputs, rounded to the dtype, up to fused multiply-adds."""
    mod = load("helion-rope")
    h, hkv, d = heads
    q, k, cos, sin = rotary_inputs(h, hkv, t, d, dtype)
    qo, ko = mod.RotaryPosEmb().forward(q, k, cos, sin)
    rq, rk = eager(*(x.float() for x in (q, k, cos, sin)))
    assert qo.shape == q.shape and ko.shape == k.shape and qo.dtype == dtype and qo.is_contiguous()
    tol = {torch.float32: 1e-6, torch.float16: 1e-3, torch.bfloat16: 8e-3}[dtype]
    torch.testing.assert_close(qo.float(), rq.to(dtype).float(), rtol=tol, atol=tol)
    torch.testing.assert_close(ko.float(), rk.to(dtype).float(), rtol=tol, atol=tol)


def test_other_shapes_take_torch_ops(load):
    """Batch 2 (no kernel): the torch ops, as transformers computes them."""
    mod = load("helion-rope")
    q, k, cos, sin = rotary_inputs(8, 2, 4, 64, torch.float32)
    q2, k2, cos2, sin2 = (torch.cat([x, x]) for x in (q, k, cos, sin))
    qo, ko = mod.RotaryPosEmb().forward(q2, k2, cos2, sin2)
    rq, rk = eager(q2, k2, cos2, sin2)
    torch.testing.assert_close(qo, rq, rtol=0, atol=0)
    torch.testing.assert_close(ko, rk, rtol=0, atol=0)


def test_memo_repeats_the_kernel(load):
    """A repeated shape goes through the memo and computes what the first call computed."""
    mod = load("helion-rope")
    layer = mod.RotaryPosEmb()
    q, k, cos, sin = rotary_inputs(8, 2, 1, 64, torch.float16)
    first = layer.forward(q, k, cos, sin)
    assert any(key[0] == q.shape for key in mod.layers._MEMO)
    second = layer.forward(q, k, cos, sin)
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
