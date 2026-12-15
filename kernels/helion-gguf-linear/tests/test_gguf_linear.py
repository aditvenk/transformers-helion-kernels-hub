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


def assert_matmul_close(out: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> None:
    """``out`` = x @ w.T up to float32 accumulation: within 2e-5 of the sum of the products'
    magnitudes (random blocks' scales span float16's range, so outputs can be small sums of large
    products), against the float64 product of the same operands."""
    ref = x.double() @ w.double().T
    bound = 2e-5 * (x.double().abs() @ w.double().abs().T) + 1e-6
    err = (out.cpu().double() - ref).abs()
    assert bool((err <= bound).all()), f"max error / bound {float((err / bound).max()):.3g}"


def dequantized(blocks: np.ndarray, ggml_type: int) -> torch.Tensor:
    from gguf import GGMLQuantizationType, quants

    return torch.from_numpy(quants.dequantize(blocks, GGMLQuantizationType(ggml_type))).float()


@pytest.mark.parametrize("ggml_type", [Q4_K, Q5_K, Q6_K])
@pytest.mark.parametrize("m", [1, 2, 3, 8, 16, 17, 40])
def test_matmul_matches_dequantized(load, ggml_type, m):
    """Up to 16 rows float32 operands; past 16 rows (llama.cpp's matrix-matrix kernels) x and the
    dequantized weight rounded to float16, products accumulated in float32."""
    mod = load("helion-gguf-linear")
    n, k = 96, 1024
    blocks = random_blocks(ggml_type, n, k)
    x = torch.randn(m, k, generator=torch.Generator().manual_seed(m))
    w = torch.from_numpy(blocks).to(DEV)
    split = mod.split_kernels.repack(w, ggml_type)
    w32 = dequantized(blocks, ggml_type)
    out = mod.gguf_matmul(w, x.to(DEV), ggml_type, n)  # the GGUF blocks' kernels: float32 at every row count
    assert_matmul_close(out, x, w32)
    out = mod.split_matmul(split, x.to(DEV), ggml_type)
    if m > 16:
        assert_matmul_close(out, x.half(), w32.half())
    else:
        assert_matmul_close(out, x, w32)


@pytest.mark.parametrize("ggml_type", [Q4_K, Q6_K])
def test_float32_precision_option(load, monkeypatch, ggml_type):
    """``HELION_HUB_GGUF_PRECISION=float32`` (``linear.PRECISION``) keeps float32 operands past 16 rows."""
    mod = load("helion-gguf-linear")
    monkeypatch.setattr(mod.linear, "PRECISION", "float32")
    n, k, m = 96, 1024, 40
    blocks = random_blocks(ggml_type, n, k)
    x = torch.randn(m, k, generator=torch.Generator().manual_seed(0))
    split = mod.split_kernels.repack(torch.from_numpy(blocks).to(DEV), ggml_type)
    out = mod.split_matmul(split, x.to(DEV), ggml_type)
    assert_matmul_close(out, x, dequantized(blocks, ggml_type))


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


def test_memo_repeats_the_dispatch(load, monkeypatch):
    """One call site's memo across calls that change the row count, the dtype, the contiguity and the
    precision setting: each call computes what the full dispatch computes; the pair's memo also
    remembers where no pair applies."""
    mod = load("helion-gguf-linear")
    n, k = 96, 1024
    split = mod.split_kernels.repack(torch.from_numpy(random_blocks(Q4_K, n, k)).to(DEV), Q4_K)
    split2 = mod.split_kernels.repack(torch.from_numpy(random_blocks(Q4_K, n, k, seed=1)).to(DEV), Q4_K)
    memo, pair_memo = {}, {}
    gen = torch.Generator().manual_seed(0)
    calls = [(1, torch.float32, True), (1, torch.float32, False), (3, torch.float16, True), (1, torch.float32, True),
             (40, torch.float32, True), (40, torch.float32, False), (3, torch.float32, False), (100, torch.float16, True)]
    for i, (m, dtype, contiguous) in enumerate(calls + [(40, torch.float32, True), (100, torch.float16, False)]):
        if i == len(calls):  # the last two calls: under the float32 precision setting
            monkeypatch.setattr(mod.linear, "PRECISION", "float32")
        x = torch.randn(m, k, generator=gen).to(DEV, dtype)
        if not contiguous:
            x = torch.randn(m, 2 * k, generator=gen).to(DEV, dtype)[:, ::2]
        out = mod.split_matmul(split, x, Q4_K, memo)
        torch.testing.assert_close(out, mod.split_matmul(split, x, Q4_K), rtol=0, atol=0)
        pair = mod.linear.split_matmul_pair(split, split2, x, Q4_K, pair_memo)
        full = mod.linear.split_matmul_pair(split, split2, x, Q4_K)
        assert (pair is None) == (full is None)
        if pair is not None:
            torch.testing.assert_close(pair, full, rtol=0, atol=0)
    assert pair_memo[(40, torch.float32, x.device, "llamacpp")] is False  # 17-64 rows: float16 singles
    # (1, 3 x2 dtypes, 40, 100) under llamacpp, then (40, 100) under float32
    assert len(memo) == 7 and {key[3] for key in memo} == {"llamacpp", "float32"}


@pytest.mark.parametrize("m", [1, 3, 16, 17, 100])
def test_dense_q8_0_projection(load, m):
    """A small Q8_0 projection kept dense (Qwen3.5's beta and alpha) at llama.cpp's precision: float32
    operands up to 16 rows, the weight and x rounded to float16 past 16 rows; repeated calls through the
    memo give the same."""
    mod = load("helion-gguf-linear")
    n, k = 48, 1024
    rng = np.random.default_rng(3)
    blocks = np.zeros((n, k // 32, 34), dtype=np.uint8)
    blocks[..., 0:2] = (rng.random((n, k // 32)) * 0.02 + 0.001).astype(np.float16).view(np.uint8).reshape(n, k // 32, 2)
    blocks[..., 2:] = rng.integers(-127, 128, (n, k // 32, 32)).astype(np.int8).view(np.uint8)
    lin = torch.nn.Module()
    lin.helion_dense = mod.split_kernels.q8_0_dense(torch.from_numpy(blocks.reshape(n, -1)).to(DEV))
    x = torch.randn(m, k, generator=torch.Generator().manual_seed(m)).to(DEV)
    memo = {}
    out = mod.linear.dense_matmul(lin, x, memo)
    w = lin.helion_dense.cpu()
    if m > 16:
        assert_matmul_close(out, x.cpu().half(), w.half())
    else:
        assert_matmul_close(out, x.cpu(), w)
    torch.testing.assert_close(mod.linear.dense_matmul(lin, x, memo), out, rtol=0, atol=0)


@pytest.mark.parametrize("ggml_type", [Q4_K, Q6_K])
def test_rows_match_dequantized(load, ggml_type):
    """An embedding's rows from GGUF blocks: each lookup (one token, a few with a repeat, a
    prefill's worth) equals gguf-py's dequantization of those rows, exactly."""
    mod = load("helion-gguf-linear")
    n, k = 300, 1024
    blocks = random_blocks(ggml_type, n, k, seed=3)
    dense = dequantized(blocks, ggml_type)
    dev = torch.from_numpy(blocks).to(DEV)
    gen = torch.Generator().manual_seed(1)
    for ids in ([7], [0, 299, 7, 7], torch.randint(0, n, (517,), generator=gen).tolist()):
        idx = torch.tensor(ids, device=DEV)
        out = mod.gguf_rows(dev, idx, ggml_type)
        torch.testing.assert_close(out.cpu(), dense[ids], rtol=1e-6, atol=1e-6)
    assert mod.gguf_rows(dev.cpu(), torch.tensor([1]), ggml_type) is None  # CPU: transformers' path


def test_autotune_seeds_are_normalized(load, monkeypatch):
    """A runtime autotune hands Helion's search the call site's seeds as the compiler normalizes them: the options a
    seed leaves out (num_warps, whose default under a fragment row split is 1) filled in, every option it names
    kept.  Transferred raw, the shared tile took the search's num_warps=4 and lost its row split and sharing."""
    import helion

    mod = load("helion-gguf-linear")
    sk, rt, seed = mod.split_kernels, mod._runtime, mod.linear.SHARED_TILE
    split = sk.repack(torch.from_numpy(random_blocks(Q4_K, 128, 1024)).to(DEV), Q4_K)
    args = (torch.zeros(256, 1024, device=DEV, dtype=torch.float16), split["lo"], split["sm"], split["dd"])
    norm = rt._normalized(sk.q4s_mm_h.bind(args), seed)
    assert {k: norm.config[k] for k in seed.config} == dict(seed.config)
    assert norm.config["num_warps"] == 1
    seen = []

    class Bound:
        config_spec = sk.q4s_mm_h.bind(args).config_spec

        def autotune(self, call_args, force):
            seen.extend(sk.q4s_mm_h.settings.autotune_seed_configs)
            return helion.Config(block_sizes=[32, 32, 32], num_warps=4)

    monkeypatch.setattr(sk.q4s_mm_h, "bind", lambda call_args: Bound())
    before = sk.q4s_mm_h.settings.autotune_seed_configs
    assert rt.autotune(sk.q4s_mm_h, args, "quick", seeds=[seed])["num_warps"] == 4
    assert [dict(s.config) for s in seen] == [dict(norm.config)]
    assert sk.q4s_mm_h.settings.autotune_seed_configs == before
    # A seed the spec refuses is passed as given, and the hub's log says so.
    logged = []
    monkeypatch.setattr(rt, "_log", logged.append)
    refused = helion.Config(block_sizes=[128, 32])
    assert rt._normalized(sk.q4s_mm_h.bind(args), refused, "q4s_mm_h") is refused
    assert len(logged) == 1 and "q4s_mm_h" in logged[0] and "passed as given" in logged[0]
