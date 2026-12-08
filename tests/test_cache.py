"""The in-place cache layers return what transformers' concatenating ones return, step for step: prefill, decode
steps, multi-token steps, crop, batch reordering and deepcopy; sliding windows across the buffer's compaction."""

from __future__ import annotations

import copy

import pytest
import torch
from transformers import cache_utils as cu

from transformers_helion_kernels_hub import cache

DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def _pair(kind, **kw):
    ref = {"full": cu.DynamicLayer, "sliding": cu.DynamicSlidingWindowLayer}[kind](**kw)
    new = {"full": cache.InPlaceLayer, "sliding": cache.InPlaceSlidingWindowLayer}[kind](**kw)
    return ref, new


def _step(ref, new, t, h=2, d=8):
    k = torch.randn(1, h, t, d, device=DEV)
    v = torch.randn(1, h, t, d, device=DEV)
    rk, rv = ref.update(k, v)
    nk, nv = new.update(k, v)
    torch.testing.assert_close(nk, rk, rtol=0, atol=0)
    torch.testing.assert_close(nv, rv, rtol=0, atol=0)
    torch.testing.assert_close(new.keys, ref.keys, rtol=0, atol=0)
    assert new.get_seq_length() == ref.get_seq_length()
    return nk


@pytest.mark.parametrize("prefill", [1, 255, 256, 700])
def test_full_layer_matches(prefill):
    ref, new = _pair("full")
    _step(ref, new, prefill)
    for t in [1] * 300 + [4, 16, 1, 3]:
        _step(ref, new, t)


def test_full_layer_writes_in_place_and_survives_crop_and_deepcopy():
    ref, new = _pair("full")
    _step(ref, new, 100)
    buf = new._kbuf
    _step(ref, new, 1)
    assert new._kbuf is buf  # room to spare: no copy
    ref.crop(-5)
    new.crop(-5)
    _step(ref, new, 2)
    assert new._kbuf is buf  # a cropped prefix keeps its buffer
    ref2, new2 = copy.deepcopy(ref), copy.deepcopy(new)
    assert cache._view_start(new2.keys, new2._kbuf) == 0
    _step(ref2, new2, 1)
    _step(ref, new, 1)  # the original is untouched by the copy's update
    idx = torch.tensor([0], device=DEV)
    ref.batch_select_indices(idx)
    new.batch_select_indices(idx)
    _step(ref, new, 1)


@pytest.mark.parametrize("window", [8, 64, 300])
def test_sliding_layer_matches(window):
    ref, new = _pair("sliding", sliding_window=window)
    _step(ref, new, 5)
    for t in [1] * 700 + [4, 9, 1]:
        _step(ref, new, t)
    ref, new = _pair("sliding", sliding_window=window)
    _step(ref, new, window * 3)  # a prefill past the window
    for t in [1] * 400:
        _step(ref, new, t)


def test_install_makes_dynamic_cache_build_in_place_layers():
    from transformers import LlamaConfig

    cache.install()
    try:
        c = cu.DynamicCache(config=LlamaConfig(num_hidden_layers=2))
        assert all(type(layer) is cache.InPlaceLayer for layer in c.layers)
    finally:
        cache.uninstall()
    c = cu.DynamicCache(config=LlamaConfig(num_hidden_layers=2))
    assert all(type(layer) is cu.DynamicLayer for layer in c.layers)
