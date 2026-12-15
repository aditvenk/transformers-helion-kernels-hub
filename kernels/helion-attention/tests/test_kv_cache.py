"""The in-place cache layers return what transformers' concatenating ones return, step for step: prefill, decode
steps, multi-token steps, crop, batch reordering and deepcopy; sliding windows across the buffer's compaction.
With float16 storage they return what transformers' layers return for keys and values rounded to float16, and
only for the model that asked for it."""

from __future__ import annotations

import copy

import pytest
import torch
from transformers import cache_utils as cu

DEV = "mps"


@pytest.fixture(scope="module")
def kv(load):
    return load("helion-attention").kv_cache


def _pair(kv, kind, **kw):
    ref = {"full": cu.DynamicLayer, "sliding": cu.DynamicSlidingWindowLayer}[kind](**kw)
    new = {"full": kv.InPlaceLayer, "sliding": kv.InPlaceSlidingWindowLayer}[kind](**kw)
    return ref, new


def _step(ref, new, t, h=2, d=8, store=None):
    k = torch.randn(1, h, t, d, device=DEV)
    v = torch.randn(1, h, t, d, device=DEV)
    rk, rv = ref.update(k.to(store) if store else k, v.to(store) if store else v)
    nk, nv = new.update(k, v)
    torch.testing.assert_close(nk, rk, rtol=0, atol=0)
    torch.testing.assert_close(nv, rv, rtol=0, atol=0)
    torch.testing.assert_close(new.keys, ref.keys, rtol=0, atol=0)
    assert new.get_seq_length() == ref.get_seq_length()
    return nk


@pytest.mark.parametrize("prefill", [1, 255, 256, 700])
def test_full_layer_matches(kv, prefill):
    ref, new = _pair(kv, "full")
    _step(ref, new, prefill)
    for t in [1] * 300 + [4, 16, 1, 3]:
        _step(ref, new, t)


def test_full_layer_writes_in_place_and_survives_crop_and_deepcopy(kv):
    ref, new = _pair(kv, "full")
    _step(ref, new, 100)
    buf = new._kbuf
    _step(ref, new, 1)
    assert new._kbuf is buf  # room to spare: no copy
    ref.crop(-5)
    new.crop(-5)
    _step(ref, new, 2)
    assert new._kbuf is buf  # a cropped prefix keeps its buffer
    ref2, new2 = copy.deepcopy(ref), copy.deepcopy(new)
    assert kv._view_start(new2.keys, new2._kbuf) == 0
    _step(ref2, new2, 1)
    _step(ref, new, 1)  # the original is untouched by the copy's update
    idx = torch.tensor([0], device=DEV)
    ref.batch_select_indices(idx)
    new.batch_select_indices(idx)
    _step(ref, new, 1)


@pytest.mark.parametrize("window", [8, 64, 300])
def test_sliding_layer_matches(kv, window):
    ref, new = _pair(kv, "sliding", sliding_window=window)
    _step(ref, new, 5)
    for t in [1] * 700 + [4, 9, 1]:
        _step(ref, new, t)
    ref, new = _pair(kv, "sliding", sliding_window=window)
    _step(ref, new, window * 3)  # a prefill past the window
    for t in [1] * 400:
        _step(ref, new, t)


def test_install_makes_dynamic_cache_build_in_place_layers(kv):
    from transformers import LlamaConfig

    kv.install()
    try:
        c = cu.DynamicCache(config=LlamaConfig(num_hidden_layers=2))
        assert all(type(layer) is kv.InPlaceLayer for layer in c.layers)
    finally:
        kv.uninstall()
    c = cu.DynamicCache(config=LlamaConfig(num_hidden_layers=2))
    assert all(type(layer) is cu.DynamicLayer for layer in c.layers)


class _Writer(torch.nn.Module):
    """Stands in for a model: its forward initializes cache layers with the keys it is given."""

    def forward(self, layers, k):
        for layer in layers:
            layer.update(k, k)
        return k


@pytest.mark.parametrize("kind", ["full", "sliding"])
def test_float16_storage(kv, kind):
    """Inside a store_as model's forward, float32 keys and values are stored as float16: the layer returns what
    transformers' layer returns for the rounded inputs, through steps, buffer growth, compaction and deepcopy."""
    model = _Writer()
    kv.store_as(model, torch.float16)
    kw = {"sliding_window": 64} if kind == "sliding" else {}
    ref, new = _pair(kv, kind, **kw)
    k = torch.randn(1, 2, 5, 8, device=DEV)
    model([new], k)
    ref.update(k.half(), k.half())
    assert new.store_dtype == torch.float16 and new.keys.dtype == torch.float16
    for t in [1] * 300 + [4, 1]:
        _step(ref, new, t, store=torch.float16)  # outside the forward: the layer keeps its storage dtype
    new2, ref2 = copy.deepcopy(new), copy.deepcopy(ref)
    assert new2.store_dtype == torch.float16
    _step(ref2, new2, 1, store=torch.float16)


def test_float16_storage_is_per_model(kv):
    """Only the store_as model's layers store float16; bfloat16 inputs keep their dtype; store_as(None) stops it."""
    a, b = _Writer(), _Writer()
    kv.store_as(a, torch.float16)
    la, lb, lc = kv.InPlaceLayer(), kv.InPlaceLayer(), kv.InPlaceLayer()
    a([la], torch.randn(1, 2, 3, 8, device=DEV))
    b([lb], torch.randn(1, 2, 3, 8, device=DEV))
    a([lc], torch.randn(1, 2, 3, 8, device=DEV, dtype=torch.bfloat16))
    assert (la.keys.dtype, lb.keys.dtype, lc.keys.dtype) == (torch.float16, torch.float32, torch.bfloat16)
    kv.store_as(a, None)
    ld = kv.InPlaceLayer()
    a([ld], torch.randn(1, 2, 3, 8, device=DEV))
    assert ld.keys.dtype == torch.float32 and not a._forward_pre_hooks


def test_default_dtype(kv, monkeypatch):
    monkeypatch.delenv("HELION_HUB_KV_CACHE_DTYPE", raising=False)
    assert kv.default_dtype() == torch.float16
    monkeypatch.setenv("HELION_HUB_KV_CACHE_DTYPE", "float32")
    assert kv.default_dtype() is None
    monkeypatch.setenv("HELION_HUB_KV_CACHE_DTYPE", "int8")
    with pytest.raises(ValueError):
        kv.default_dtype()


@pytest.mark.parametrize("dtypes", [(torch.float32, torch.float16), (torch.float16, torch.float16),
                                    (torch.float32, torch.float32)])
def test_write_kv_is_both_copies(load, dtypes):
    """``write_kv`` writes keys and values into buffer views as ``copy_`` does (casting to the buffer's dtype), for
    values in transformers' layout (a transposed view) as well."""
    import importlib

    att = importlib.import_module(load("helion-attention").__name__ + ".attention")
    src, dst = dtypes
    torch.manual_seed(0)
    h, t, d, cap, held = 4, 3, 64, 32, 5
    k = torch.randn(1, h, t, d, device=DEV, dtype=src)
    v = torch.randn(1, t, h, d, device=DEV, dtype=src).transpose(1, 2)
    kb, vb = (torch.zeros(1, h, cap, d, device=DEV, dtype=dst) for _ in range(2))
    assert att.write_kv(k, v, kb[:, :, held:held + t], vb[:, :, held:held + t])
    rk, rv = (torch.zeros(1, h, cap, d, device=DEV, dtype=dst) for _ in range(2))
    rk[:, :, held:held + t].copy_(k)
    rv[:, :, held:held + t].copy_(v)
    torch.testing.assert_close(kb, rk, rtol=0, atol=0)
    torch.testing.assert_close(vb, rv, rtol=0, atol=0)
