from __future__ import annotations

import types

import pytest
import torch

DEV = "mps"


def metal_linear(n: int, k: int, group: int, seed: int = 0):
    """A stand-in with MetalLinear's attributes: uint32 words of 8 4-bit codes, scales, biases."""
    g = torch.Generator().manual_seed(seed)
    words = torch.randint(0, 2**31 - 1, (n, k // 8), generator=g, dtype=torch.int64).to(torch.int32)
    scales = (torch.rand(n, k // group, generator=g) * 0.02).to(torch.bfloat16)
    biases = (torch.randn(n, k // group, generator=g) * 0.02).to(torch.bfloat16)
    return types.SimpleNamespace(weight=words.to(DEV), scales=scales.to(DEV), qbiases=biases.to(DEV), bias=None,
                                 bits=4, group_size=group, in_features=k, out_features=n)


def reference(mod, lin, x, rounded: bool) -> torch.Tensor:
    """x @ W.T in float64 with W dequantized in float32, rounded to x's dtype when ``rounded``
    (MLX's kernels from 4 rows), then rounded to x's dtype as the kernels' outputs are."""
    w = mod.dequantize(lin.weight, lin.scales, lin.qbiases).cpu()
    if rounded:
        w = w.to(x.dtype)
    return (x.cpu().double() @ w.double().T).to(x.dtype)


# Parametrization: dtype x group x rows x outputs.  Rows and outputs pick the routes of MLX's
# dispatch_qmm_t (mat-vec below 4 rows; 512 outputs take the 4-16-row NAX kernel, 96 outputs stay on
# the mat-vec kernels up to the batch limit of 33 rows); the groups and dtypes are the format's.
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group", [32, 64, 128])
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 16, 40])
@pytest.mark.parametrize("n", [96, 512])
def test_matmul_matches_dequantized(load, group, m, n, dtype):
    """The weight rounded to x's dtype exactly where MLX's quantized_matmul rounds it on an M5
    (``mlx_rounds``), float32 elsewhere.  Outputs are x's dtype: within an output ulp or two of the
    float64 product of the same operands."""
    mod = load("helion-mlx-linear")
    lin = metal_linear(n, 1024, group)
    lin.scales, lin.qbiases = lin.scales.to(dtype), lin.qbiases.to(dtype)
    x = torch.randn(m, 1024, device=DEV, dtype=dtype)
    out = mod.affine_matmul(lin, x)
    ref = reference(mod, lin, x, rounded=mod.affine.mlx_rounds(m, n, 1024, group))
    tol = 1.6e-2 if dtype == torch.bfloat16 else 2e-3  # about two output ulps
    torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=tol, atol=tol)


def test_mlx_routing(load):
    """``mlx_rounds`` against MLX 0.32.5's dispatch_qmm_t on an M5, case by case."""
    r = load("helion-mlx-linear").affine.mlx_rounds
    # Llama 3.1 8B: q/o 4096 x 4096, k/v 1024 x 4096, gate/up 14336 x 4096, down 4096 x 14336
    assert [r(m, 4096, 4096, 64) for m in (1, 2, 3, 4, 16)] == [False, False, False, True, True]
    assert all(r(m, 1024, 4096, 64) for m in (4, 16, 17, 24, 25, 512))  # NAX, split-K, matrix kernels
    assert all(r(m, 14336, 4096, 64) for m in (4, 16, 17, 2048))
    assert all(r(m, 4096, 14336, 64) for m in (4, 13, 17))
    # Qwen3.5 27B's beta/alpha projections (48 x 5120): mat-vec up to the batch limit of 13 rows
    assert [r(m, 48, 5120, 64) for m in (4, 12, 13, 16)] == [False, False, True, True]
    # 96 outputs, K 1024: no NAX mat-vec (N < 512), no split-K (N % 64), batch limit 33
    assert [r(m, 96, 1024, 64) for m in (4, 16, 32, 33)] == [False, False, False, True]
    # split-K needs a two-way split within 256 threadgroups: 4096 outputs at 17-24 rows, K 4096
    assert r(17, 4096, 4096, 64) and r(24, 4096, 4096, 64)


def test_float32_precision_option(load, monkeypatch):
    """``HELION_HUB_MLX_PRECISION=float32`` (``affine.PRECISION``) keeps float32 weights from 4 rows."""
    mod = load("helion-mlx-linear")
    monkeypatch.setattr(mod.affine, "PRECISION", "float32")
    lin = metal_linear(96, 1024, 64)
    lin.scales, lin.qbiases = lin.scales.half(), lin.qbiases.half()
    x = torch.randn(40, 1024, device=DEV, dtype=torch.float16)
    out = mod.affine_matmul(lin, x)
    torch.testing.assert_close(out.cpu().float(), reference(mod, lin, x, rounded=False).float(), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("m", [3, 8, 13])
def test_gdn_input_rounds_each_projection_as_mlx(load, m):
    """Qwen3.5's four input projections in one launch: qkv and z (512 outputs) rounded from 4 rows, beta
    and alpha (48 outputs) float32 below MLX's batch limit of 13 rows (K 5120)."""
    mod = load("helion-mlx-linear")
    k = 5120
    mods = [metal_linear(n, k, 64, seed) for seed, n in enumerate((512, 512, 48, 48))]
    for lin in mods:
        lin.scales, lin.qbiases = lin.scales.half(), lin.qbiases.half()
    x = torch.randn(m, k, device=DEV, dtype=torch.float16)
    outs = mod.affine_gdn_input(*mods, x)
    assert outs is not None
    for lin, out in zip(mods, outs, strict=True):
        ref = reference(mod, lin, x, rounded=mod.affine.mlx_rounds(m, lin.out_features, k, 64))
        torch.testing.assert_close(out.cpu().float(), ref.float(), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("m", [1, 2, 3, 8, 40])
def test_pair_matches_two_matmuls(load, m):
    mod = load("helion-mlx-linear")
    a, b = metal_linear(512, 1024, 64, 1), metal_linear(512, 1024, 64, 2)
    x = torch.randn(m, 1024, device=DEV, dtype=torch.bfloat16)
    y1, y2 = mod.affine_matmul_pair(a, b, x)
    torch.testing.assert_close(y1.float(), mod.affine_matmul(a, x).float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(y2.float(), mod.affine_matmul(b, x).float(), rtol=1e-2, atol=1e-2)


def test_memo_repeats_the_dispatch(load):
    """One call site's memo across calls that change the row count, the dtype and the contiguity: each
    computes what the full dispatch computes."""
    mod = load("helion-mlx-linear")
    a, b = metal_linear(512, 1024, 64, 1), metal_linear(512, 1024, 64, 2)
    memo, pair_memo = {}, {}
    for m, dtype, contiguous in [(1, torch.bfloat16, True), (1, torch.bfloat16, False), (3, torch.float16, True),
                                 (8, torch.bfloat16, False), (1, torch.bfloat16, True), (100, torch.float16, False),
                                 (8, torch.bfloat16, True)]:
        x = torch.randn(m, 1024, device=DEV, dtype=dtype) if contiguous else \
            torch.randn(m, 2048, device=DEV, dtype=dtype)[:, ::2]
        torch.testing.assert_close(mod.affine_matmul(a, x, memo), mod.affine_matmul(a, x), rtol=0, atol=0)
        pair = mod.affine_matmul_pair(a, b, x, pair_memo)
        full = mod.affine_matmul_pair(a, b, x)
        assert (pair is None) == (full is None)
        if pair is not None:
            torch.testing.assert_close(pair, full, rtol=0, atol=0)
    assert len(memo) == 4  # (1, bf16), (3, f16), (8, bf16), (100, f16)
