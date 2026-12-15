from __future__ import annotations

import importlib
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("h,hkv,d,t", [(32, 8, 128, 1), (16, 8, 256, 1), (16, 8, 256, 2), (24, 8, 128, 1)])
@pytest.mark.parametrize("s", [5, 300, 1100])
@pytest.mark.parametrize("window", [0, 64])
def test_decode_rows_on_cache_views(load, dtype, h, hkv, d, t, s, window):
    """Up to DECODE_MAX_ROWS rows (one token of GQA groups of 4, 2 and 3 heads, two tokens of 2) go
    to attn_decode; keys and values are views of a longer cache buffer, as the in-place cache passes."""
    mod = load("helion-attention")
    assert t * h // hkv <= mod.attention.DECODE_MAX_ROWS
    torch.manual_seed(0)
    q = torch.randn(h, t, d, device=DEV, dtype=dtype)
    kb = torch.randn(hkv, s + 37, d, device=DEV, dtype=dtype)
    vb = torch.randn(hkv, s + 37, d, device=DEV, dtype=dtype)
    k, v = kb[:, :s], vb[:, :s]
    scale = 1.0 / math.sqrt(d)
    out = mod.gqa_attention(q, k, v, scale, window)
    tol = 2e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out.float(), reference(q, k, v, scale, window), rtol=tol, atol=tol)


@pytest.mark.parametrize("h,hkv,d,t,tol", [
    (32, 8, 128, 1, 2e-4),    # attn_decode: float16 keys and values read into float32
    (16, 8, 256, 2, 2e-4),
    (32, 8, 128, 4, 5e-3),    # attn_split: queries rounded to float16 for the matrix units
    (16, 8, 256, 16, 5e-3),
    (32, 8, 128, 100, 5e-3),  # attn_rows
])
@pytest.mark.parametrize("window", [0, 64])
def test_float16_cache_beside_float32_queries(load, h, hkv, d, t, tol, window):
    """A float16 cache: float32 queries over float16 keys and values (views of a longer buffer, as the in-place
    cache passes them) give float32 outputs, against the reference on the float16 values."""
    mod = load("helion-attention")
    torch.manual_seed(0)
    s = 1100
    q = torch.randn(h, t, d, device=DEV)
    kb = torch.randn(hkv, s + 37, d, device=DEV).half()
    vb = torch.randn(hkv, s + 37, d, device=DEV).half()
    k, v = kb[:, :s], vb[:, :s]
    scale = 1.0 / math.sqrt(d)
    out = mod.gqa_attention(q, k, v, scale, window)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, reference(q, k, v, scale, window), rtol=tol, atol=tol)


def _attention_module(load):
    return importlib.import_module(load("helion-attention").__name__ + ".attention")


def test_kv_buckets(load):
    att = _attention_module(load)
    got = [att.kv_bucket(s) for s in (1, 256, 257, 1024, 4096, 4097, 16384, 16385)]
    assert got == ["|s256", "|s256", "|s1024", "|s1024", "|s4096", "|s16384", "|s16384", "|slarge"]


def test_config_keys_name_the_bucket(load, monkeypatch):
    # An entry without a bucket (a table from before buckets) serves every bucket and tunes nothing; a key
    # without any entry is compiled under its bucket's key, so that bucket tunes (on tune_args) when first
    # called.
    att = _attention_module(load)
    tables = {"k|old": {"block_sizes": [1]}}
    calls = []

    def compiled(kernel, args, key, defaults, *, memo=None, tunable=True, **kw):
        calls.append((key, list(defaults), tunable))
        return lambda *a: None

    monkeypatch.setattr(att.TABLES, "get", tables.get)
    monkeypatch.setattr(att.COMPILER, "compiled", compiled)
    att._compiled(None, (), "k|old", {"d": 1}, 8, 300)
    assert calls[-1] == ("k|old|s1024", [{"block_sizes": [1]}, {"d": 1}], False)
    tables["k|old|s1024"] = {"block_sizes": [2]}
    att._compiled(None, (), "k|old", {"d": 1}, 8, 300)
    assert calls[-1] == ("k|old|s1024", [{"d": 1}], True)
    att._compiled(None, (), "k|new", {"d": 1}, 8, 5000)
    assert calls[-1] == ("k|new|s16384", [{"d": 1}], True)
    # The float16-cache key falls back to the queries' dtype key, its bucket first.
    tables["k|q|s16384"] = {"block_sizes": [3]}
    att._compiled(None, (), "k|q|kvfloat16", {"d": 1}, 8, 5000, fallback="k|q")
    assert calls[-1] == ("k|q|kvfloat16|s16384", [{"block_sizes": [3]}, {"d": 1}], True)


def test_buckets_tune_at_their_top_length(load, monkeypatch):
    # A bucket's first call tunes on synthetic keys and values continued to the bucket's top length
    # (here 300 keys: |s1024), and the merge on the partial results over them; the call itself still
    # computes over its own 300 keys.
    att = _attention_module(load)
    rt = importlib.import_module(load("helion-attention").__name__ + "._runtime")
    seen = []
    seeded = []

    def fake_autotune(kernel, args, level, seeds=()):
        seen.append((kernel.name, [tuple(a.shape) for a in args if isinstance(a, torch.Tensor)]))
        seeded.append(len(seeds) > 0)  # each search starts from the call site's default configs
        raise RuntimeError("no search in this test")  # the call falls back to its defaults

    monkeypatch.setattr(rt, "autotune", fake_autotune)
    monkeypatch.setenv("HELION_HUB_AUTOTUNE_EFFORT", "quick")
    monkeypatch.setattr(att.TABLES, "get", lambda key: None)
    monkeypatch.setattr(att.COMPILER, "_compiled", {})
    assert [att.tune_length(s) for s in (1, 300, 4097, 20000)] == [256, 1024, 16384, 20000]
    torch.manual_seed(0)
    h, hkv, d, s = 32, 8, 128, 300
    q = torch.randn(h, 1, d, device=DEV)
    k = torch.randn(hkv, s, d, device=DEV)
    v = torch.randn(hkv, s, d, device=DEV)
    scale = 1.0 / math.sqrt(d)
    out = att.gqa_attention(q, k, v, scale)
    torch.testing.assert_close(out, reference(q, k, v, scale, 0), rtol=2e-4, atol=2e-4)
    chunks = 1024 // att.DECODE_CHUNK
    assert ("attn_decode", [(hkv, h // hkv, d), (hkv, 1024, d), (hkv, 1024, d)]) in seen
    assert any(name == "attn_merge" and shapes[0][0] == chunks for name, shapes in seen)
    # 16 query tokens (attn_split, then attn_combine) over 1100 keys tune over 4096; 96 tokens (attn_rows)
    # over 300 keys over 1024.
    for t, s, n, name in ((16, 1100, 4096, "attn_split"), (96, 300, 1024, "attn_rows")):
        seen.clear()
        q = torch.randn(h, t, d, device=DEV)
        k = torch.randn(hkv, s, d, device=DEV)
        v = torch.randn(hkv, s, d, device=DEV)
        out = att.gqa_attention(q, k, v, scale)
        torch.testing.assert_close(out, reference(q, k, v, scale, 0), rtol=2e-4, atol=2e-4)
        assert any(k_name == name and shapes[1] == (hkv, n, d) for k_name, shapes in seen), seen
    assert seeded and all(seeded)

