from __future__ import annotations

import math

import pytest
import torch

DEV = "mps"


def reference(q, k, v, scale, window):
    """q [H, T, D], k/v [HKV, S, D]: causal (queries are the last T keys), sliding window."""
    h, t, d = q.shape
    hkv, s, _ = k.shape
    g = h // hkv
    kk, vv = k.repeat_interleave(g, 0).float(), v.repeat_interleave(g, 0).float()
    scores = torch.einsum("htd,hsd->hts", q.float(), kk) * scale
    qpos = torch.arange(s - t, s, device=q.device)[:, None]
    kpos = torch.arange(s, device=q.device)[None, :]
    seen = kpos <= qpos
    if window:
        seen &= kpos > qpos - window
    scores = scores.masked_fill(~seen, float("-inf"))
    return torch.einsum("hts,hsd->thd", scores.softmax(-1), vv)


@pytest.mark.parametrize("h,hkv,d", [(32, 8, 128), (16, 8, 256), (32, 2, 128)])
@pytest.mark.parametrize("t,s", [(1, 300), (4, 300), (16, 1100), (96, 300)])
@pytest.mark.parametrize("window", [0, 64])
def test_attention_matches_masked_softmax(load, h, hkv, d, t, s, window):
    mod = load("helion-attention")
    torch.manual_seed(0)
    q = torch.randn(h, t, d, device=DEV)
    k = torch.randn(hkv, s, d, device=DEV)
    v = torch.randn(hkv, s, d, device=DEV)
    scale = 1.0 / math.sqrt(d)
    out = mod.gqa_attention(q, k, v, scale, window)
    torch.testing.assert_close(out, reference(q, k, v, scale, window), rtol=2e-4, atol=2e-4)
