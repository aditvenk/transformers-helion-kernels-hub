"""Helion flash attention (GQA, causal, optional sliding window) for transformers' attention
interface on Apple GPUs, and the KV cache layers it reads best.

Functions: ``helion_attention_forward`` (the attention-interface function), ``register``
(``attn_implementation="helion"``), ``gqa_attention``.  Module ``kv_cache``: cache layers that grow
in place and can keep a float32 model's keys and values in float16 (``kv_cache.install()``,
``kv_cache.store_as(model, torch.float16)``); it imports transformers, so it loads on first use.
"""

from .attention import gqa_attention, helion_attention_forward, register

__all__ = ["gqa_attention", "helion_attention_forward", "kv_cache", "register"]


def __getattr__(name):
    if name == "kv_cache":
        import importlib

        return importlib.import_module(f"{__name__}.kv_cache")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
