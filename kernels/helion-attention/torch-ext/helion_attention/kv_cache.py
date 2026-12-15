"""KV cache layers for transformers' ``DynamicCache`` that grow in place, and can keep a float32 model's keys
and values in float16.

transformers' ``DynamicLayer.update`` concatenates the new keys and values onto the cache (``torch.cat``), so every
forward copies the whole cache: for Llama 3.1 8B in float32 that is 256 KB per cached token, read and written once
per forward, more than the attention kernels read.  These layers keep the cache in a buffer with room to spare and
write the new tokens into it, returning views:

- ``InPlaceLayer`` (full attention): one buffer per layer, grown (copied) only when it fills, in steps of 256 tokens
  or a quarter of its size, whichever is larger;
- ``InPlaceSlidingWindowLayer``: a buffer of ``sliding_window - 1 + 256`` tokens; the window's tokens are moved back
  to its start once every 256 tokens instead of copied every forward.

The returned keys and values are views whose last two dims are contiguous (the buffer's stride over heads is its
capacity), which this package's attention kernels read in place.  Any method that replaces ``keys``/``values`` (crop,
batch reordering, offloading) leaves the buffer stale; the next ``update`` sees that and copies the new tensors in.
``install()`` makes ``DynamicCache`` build these layers for full and sliding-window attention, process-wide; they
return what transformers' layers return, bit for bit.

Float16 storage.  A model that computes in float32 (transformers' GGUF models) can keep its cache in float16, as
llama.cpp keeps its cache by default: half the bytes for attention to read and half the memory.  Keys and values are
rounded to float16 once, when written.  ``store_as(model, torch.float16)`` makes the layers created during that
model's forwards store float16, and leaves other models' caches in their dtype: this package's attention reads
float16 keys and values beside float32 queries, SDPA and eager attention do not.  Models that compute in bfloat16 or
float16 keep their dtype.  ``default_dtype()`` is the dtype ``HELION_HUB_KV_CACHE_DTYPE`` names: ``float16`` (the
default) or ``float32`` (keep the model's).
"""

from __future__ import annotations

import contextvars
import copy
import os

import torch
from transformers import cache_utils as cu

STEP = 256
#: ``HELION_HUB_KV_CACHE_DTYPE`` values: the dtype a float32 model's cache stores (None: float32, as computed)
DTYPES = {"float16": torch.float16, "float32": None}
#: the storage dtype for float32 keys and values in layers initialized now (set during a store_as model's forward)
_STORE: contextvars.ContextVar = contextvars.ContextVar("helion_kv_store_dtype", default=None)


def default_dtype() -> torch.dtype | None:
    """The storage dtype ``HELION_HUB_KV_CACHE_DTYPE`` names for a float32 model's cache: ``torch.float16`` (the
    default), or None for float32."""
    value = os.environ.get("HELION_HUB_KV_CACHE_DTYPE", "float16").strip().lower() or "float16"
    if value not in DTYPES:
        raise ValueError(f"HELION_HUB_KV_CACHE_DTYPE={value!r}: expected one of {sorted(DTYPES)}")
    return DTYPES[value]


def store_as(model: torch.nn.Module, dtype: torch.dtype | None) -> None:
    """Make the cache layers initialized during ``model``'s forwards store float32 keys and values as ``dtype``
    (``torch.float16``; None or ``torch.float32``: as computed), through forward hooks on ``model``.  Replaces an
    earlier call's setting; layers already initialized keep their dtype."""
    for handle in model.__dict__.pop("_helion_kv_hooks", ()):
        handle.remove()
    if dtype is None or dtype == torch.float32:
        model._helion_kv_dtype = None
        return
    if dtype != torch.float16:
        raise ValueError(f"KV cache dtype {dtype}: float16 or float32")
    tokens: list[contextvars.Token] = []

    def enter(module, args):
        tokens.append(_STORE.set(dtype))

    def leave(module, args, output):
        _STORE.reset(tokens.pop())

    model._helion_kv_hooks = (model.register_forward_pre_hook(enter),
                              model.register_forward_hook(leave, always_call=True))
    model._helion_kv_dtype = dtype


def _storage_dtype(incoming: torch.dtype) -> torch.dtype:
    want = _STORE.get()
    return want if want is not None and incoming == torch.float32 else incoming


def _capacity(need: int, old: int = 0) -> int:
    """Room for ``need`` tokens and at least ``STEP`` more, growing by at least a quarter."""
    grown = max(need + STEP, old + max(STEP, old // 4))
    return (grown + STEP - 1) // STEP * STEP


def _copy_views(layer, new, memo) -> None:
    """``copy.deepcopy`` of a layer, keeping ``keys``/``values`` views of copies of its buffers (a plain deepcopy
    gives the views and the buffers separate storages, and the copy's next update would copy its whole cache)."""
    kbuf, vbuf = layer.__dict__.get("_kbuf"), layer.__dict__.get("_vbuf")
    k, v = layer.__dict__.get("keys"), layer.__dict__.get("values")
    start = _view_start(k, kbuf)
    for key, value in layer.__dict__.items():
        if key not in ("keys", "values", "_kbuf", "_vbuf"):
            setattr(new, key, copy.deepcopy(value, memo))
    if start is not None and _view_start(v, vbuf) == start:
        new._kbuf, new._vbuf = kbuf.clone(), vbuf.clone()
        new.keys = new._kbuf[:, :, start:start + k.shape[-2]]
        new.values = new._vbuf[:, :, start:start + v.shape[-2]]
    else:
        new.keys, new.values = copy.deepcopy(k, memo), copy.deepcopy(v, memo)


def _view_start(t: torch.Tensor | None, buf: torch.Tensor | None) -> int | None:
    """Where ``t`` starts in ``buf`` along the sequence dim, if ``t`` is a view of ``buf`` over whole heads."""
    if t is None or buf is None or t.dim() != 4 or t.numel() == 0:
        return None
    if t.untyped_storage().data_ptr() != buf.untyped_storage().data_ptr() or t.stride() != buf.stride() \
            or t.shape[:2] != buf.shape[:2] or t.shape[-1] != buf.shape[-1]:
        return None
    offset = t.storage_offset() - buf.storage_offset()
    if offset < 0 or offset % buf.stride(-2):
        return None
    return offset // buf.stride(-2)


def _write(k: torch.Tensor, v: torch.Tensor, kb: torch.Tensor, vb: torch.Tensor) -> None:
    """New keys and values into the buffers' views: one launch of helion-attention's ``kv_write`` where it applies
    (its copies and casts; MPS runs each ``copy_`` as a kernel of its own), else two copies."""
    from .attention import write_kv

    if not write_kv(k, v, kb, vb):
        kb.copy_(k)
        vb.copy_(v)


def _init_storage(layer, key_states: torch.Tensor) -> None:
    """Fix ``layer``'s storage dtype at its (lazy) initialization."""
    layer.store_dtype = _storage_dtype(key_states.dtype)
    layer.keys = layer.keys.to(layer.store_dtype)
    layer.values = layer.values.to(layer.store_dtype)


class InPlaceLayer(cu.DynamicLayer):
    """``DynamicLayer`` that writes new tokens into a buffer with spare room instead of concatenating."""

    store_dtype: torch.dtype | None = None

    def __deepcopy__(self, memo):
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        _copy_views(self, new, memo)
        return new

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        super().lazy_initialization(key_states, value_states)
        _init_storage(self, key_states)

    def _room(self, key_states: torch.Tensor, value_states: torch.Tensor, extra: int) -> int:
        """Make the buffers hold ``keys``/``values`` as a prefix with room for ``extra`` more tokens; return how many
        tokens they hold."""
        k, v = self.keys, self.values
        held = 0 if k is None or k.dim() != 4 else k.shape[-2]
        kbuf, vbuf = self.__dict__.get("_kbuf"), self.__dict__.get("_vbuf")
        store = self.store_dtype or key_states.dtype
        in_place = held == 0 or (_view_start(k, kbuf) == 0 and _view_start(v, vbuf) == 0)
        fits = kbuf is not None and kbuf.shape[:2] == key_states.shape[:2] and kbuf.dtype == store \
            and held + extra <= kbuf.shape[-2]
        if in_place and fits:
            return held
        old = kbuf.shape[-2] if kbuf is not None else 0
        cap = _capacity(held + extra, old if in_place else 0)
        b, h, _, dk = key_states.shape
        nk = key_states.new_empty(b, h, cap, dk, dtype=store)
        nv = value_states.new_empty(b, h, cap, value_states.shape[-1], dtype=store)
        if held:
            nk[:, :, :held].copy_(k)
            nv[:, :, :held].copy_(v)
        self._kbuf, self._vbuf = nk, nv
        return held

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        held = self._room(key_states, value_states, key_states.shape[-2])
        end = held + key_states.shape[-2]
        _write(key_states, value_states, self._kbuf[:, :, held:end], self._vbuf[:, :, held:end])
        self.keys = self._kbuf[:, :, :end]
        self.values = self._vbuf[:, :, :end]
        return self.keys, self.values


class InPlaceSlidingWindowLayer(cu.DynamicSlidingWindowLayer):
    """``DynamicSlidingWindowLayer`` that keeps the window in a buffer with spare room, moving it back to the
    buffer's start when the spare room runs out instead of concatenating every forward."""

    store_dtype: torch.dtype | None = None

    def __deepcopy__(self, memo):
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        _copy_views(self, new, memo)
        return new

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        super().lazy_initialization(key_states, value_states)
        _init_storage(self, key_states)

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        store = self.store_dtype or key_states.dtype
        if self.record_past:
            return super().update(key_states.to(store), value_states.to(store), *args, **kwargs)
        self.cumulative_length += key_states.shape[-2]
        t = key_states.shape[-2]
        k, v = self.keys, self.values
        held = 0 if k is None or k.dim() != 4 else k.shape[-2]
        kbuf, vbuf = self.__dict__.get("_kbuf"), self.__dict__.get("_vbuf")
        start = 0 if held == 0 else _view_start(k, kbuf)
        if held and (start is None or _view_start(v, vbuf) != start):
            start = None
        fits = kbuf is not None and kbuf.shape[:2] == key_states.shape[:2] and kbuf.dtype == store
        if start is None or not fits or start + held + t > kbuf.shape[-2]:
            # copy the window to the start of a buffer with room for the new tokens and the next 256
            cap = (max(self.sliding_window - 1, held) + t + STEP + STEP - 1) // STEP * STEP
            reuse = fits and kbuf.shape[-2] >= held + t and start is not None and held <= start
            if reuse:  # the window does not overlap the buffer's start: move it within the buffer
                nk, nv = kbuf, vbuf
            else:
                b, h, _, dk = key_states.shape
                nk = key_states.new_empty(b, h, cap, dk, dtype=store)
                nv = value_states.new_empty(b, h, cap, value_states.shape[-1], dtype=store)
            if held:
                nk[:, :, :held].copy_(k)
                nv[:, :, :held].copy_(v)
            self._kbuf, self._vbuf = nk, nv
            start = 0
        end = start + held + t
        _write(key_states, value_states, self._kbuf[:, :, start + held:end], self._vbuf[:, :, start + held:end])
        full_k, full_v = self._kbuf[:, :, start:end], self._vbuf[:, :, start:end]
        keep = max(start, end - (self.sliding_window - 1))
        self.keys = self._kbuf[:, :, keep:end]
        self.values = self._vbuf[:, :, keep:end]
        return full_k, full_v


_ORIGINAL: dict = {}


def install() -> None:
    """Make ``DynamicCache`` build in-place layers for full and sliding-window attention (process-wide)."""
    mapping = cu.DYNAMIC_LAYER_TYPE_MAPPING
    for kind, cls in mapping.items():
        if cls is cu.DynamicLayer:
            _ORIGINAL.setdefault(kind, cls)
            mapping[kind] = InPlaceLayer
        elif cls is cu.DynamicSlidingWindowLayer:
            _ORIGINAL.setdefault(kind, cls)
            mapping[kind] = InPlaceSlidingWindowLayer


def uninstall() -> None:
    cu.DYNAMIC_LAYER_TYPE_MAPPING.update(_ORIGINAL)
    _ORIGINAL.clear()


def installed() -> bool:
    return cu.DYNAMIC_LAYER_TYPE_MAPPING.get("full_attention") is InPlaceLayer
