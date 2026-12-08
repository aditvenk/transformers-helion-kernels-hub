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


@pytest.mark.parametrize("group", [32, 64, 128])
@pytest.mark.parametrize("m", [1, 2, 5, 16, 40])
def test_matmul_matches_dequantized(load, group, m):
    mod = load("helion-mlx-linear")
    lin = metal_linear(96, 1024, group)
    x = torch.randn(m, 1024, device=DEV, dtype=torch.bfloat16)
    ref = x.float() @ mod.dequantize(lin.weight, lin.scales, lin.qbiases).float().T
    out = mod.affine_matmul(lin, x)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("m", [1, 2, 8])
def test_pair_matches_two_matmuls(load, m):
    mod = load("helion-mlx-linear")
    a, b = metal_linear(128, 1024, 64, 1), metal_linear(64, 1024, 64, 2)
    x = torch.randn(m, 1024, device=DEV, dtype=torch.bfloat16)
    y1, y2 = mod.affine_matmul_pair(a, b, x)
    torch.testing.assert_close(y1.float(), mod.affine_matmul(a, x).float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(y2.float(), mod.affine_matmul(b, x).float(), rtol=1e-2, atol=1e-2)
