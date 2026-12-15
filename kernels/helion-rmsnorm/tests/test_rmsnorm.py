from __future__ import annotations

import pytest
import torch

DEV = "mps"


def reference(x, w, eps, kind):
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if kind == "rms_norm":
        return w * normed.to(x.dtype)
    if kind == "rms_norm_f32w":
        return (normed * w.float()).to(x.dtype)
    if kind == "rms_norm_zc":
        return (normed * (1.0 + w.float())).to(x.dtype)
    return normed.to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 4096), (7, 3840), (3, 5, 128)])
@pytest.mark.parametrize("kind", ["rms_norm", "rms_norm_f32w", "rms_norm_zc", "rms_norm_plain"])
def test_norms_match_transformers(load, dtype, shape, kind):
    mod = load("helion-rmsnorm")
    torch.manual_seed(0)
    x = torch.randn(*shape, device=DEV, dtype=dtype)
    w = (torch.randn(shape[-1], device=DEV) * 0.1).to(dtype)
    kernel = getattr(mod, kind)
    out = mod.norm(kernel, x, None if kind == "rms_norm_plain" else w, 1e-6)
    ref = reference(x, w, 1e-6, kind)
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(out, ref, rtol=tol, atol=tol)


def test_memo_repeats_the_dispatch(load):
    """One norm's memo across calls that change the shape, the dtype and the contiguity: each computes what
    the full path computes."""
    mod = load("helion-rmsnorm")
    torch.manual_seed(0)
    w = (torch.randn(4096, device=DEV) * 0.1).float()
    memo = {}
    for shape, dtype, contiguous in [((1, 4096), torch.float32, True), ((1, 4096), torch.float32, False),
                                     ((7, 4096), torch.bfloat16, True), ((1, 1, 4096), torch.float32, True),
                                     ((7, 4096), torch.float32, False), ((1, 4096), torch.bfloat16, True)]:
        x = torch.randn(*shape, device=DEV, dtype=dtype) if contiguous else \
            torch.randn(*shape[:-1], 8192, device=DEV, dtype=dtype)[..., ::2]
        out = mod.norm(mod.rms_norm, x, w, 1e-6, memo)
        torch.testing.assert_close(out, mod.norm(mod.rms_norm, x, w, 1e-6), rtol=0, atol=0)
    assert len(memo) == 5
