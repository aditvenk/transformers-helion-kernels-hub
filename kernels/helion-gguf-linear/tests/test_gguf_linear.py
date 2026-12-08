from __future__ import annotations

import numpy as np
import pytest
import torch

DEV = "mps"
Q4_K, Q5_K, Q6_K = 12, 13, 14
BYTES = {Q4_K: 144, Q5_K: 176, Q6_K: 210}


def random_blocks(ggml_type: int, rows: int, k: int, seed: int = 0) -> np.ndarray:
    """Random K-quant blocks with small, finite fp16 scales."""
    rng = np.random.default_rng(seed)
    nb = k // 256
    b = rng.integers(0, 256, size=(rows, nb, BYTES[ggml_type]), dtype=np.uint8)
    f16 = lambda: rng.uniform(0.002, 0.02, size=(rows, nb)).astype(np.float16).view(np.uint8).reshape(rows, nb, 2)
    if ggml_type in (Q4_K, Q5_K):
        b[:, :, 0:2], b[:, :, 2:4] = f16(), f16()
    else:
        b[:, :, 208:210] = f16()
    return b.reshape(rows, nb * BYTES[ggml_type])


def dequantized(blocks: np.ndarray, ggml_type: int) -> torch.Tensor:
    from gguf import GGMLQuantizationType, quants

    return torch.from_numpy(quants.dequantize(blocks, GGMLQuantizationType(ggml_type))).float()


@pytest.mark.parametrize("ggml_type", [Q4_K, Q5_K, Q6_K])
@pytest.mark.parametrize("m", [1, 2, 3, 8, 16, 40])
def test_matmul_matches_dequantized(load, ggml_type, m):
    mod = load("helion-gguf-linear")
    n, k = 96, 1024
    blocks = random_blocks(ggml_type, n, k)
    x = torch.randn(m, k)
    ref = x @ dequantized(blocks, ggml_type).T
    w = torch.from_numpy(blocks).to(DEV)
    out = mod.gguf_matmul(w, x.to(DEV), ggml_type, n)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-3)
    split = mod.split_kernels.repack(w, ggml_type)
    out = mod.split_matmul(split, x.to(DEV), ggml_type)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("m", [1, 2, 8, 16])
def test_pair_matches_two_matmuls(load, m):
    mod = load("helion-gguf-linear")
    k = 1024
    b1, b2 = random_blocks(Q4_K, 128, k, 1), random_blocks(Q4_K, 64, k, 2)
    s1 = mod.split_kernels.repack(torch.from_numpy(b1).to(DEV), Q4_K)
    s2 = mod.split_kernels.repack(torch.from_numpy(b2).to(DEV), Q4_K)
    x = torch.randn(m, k)
    y1, y2 = mod.split_matmul_pair(s1, s2, x.to(DEV), Q4_K)
    torch.testing.assert_close(y1.cpu(), x @ dequantized(b1, Q4_K).T, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(y2.cpu(), x @ dequantized(b2, Q4_K).T, rtol=1e-4, atol=1e-3)
