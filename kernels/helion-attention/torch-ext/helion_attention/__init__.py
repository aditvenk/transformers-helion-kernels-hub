"""Helion flash attention (GQA, causal, optional sliding window) for transformers' attention
interface on Apple GPUs.

Functions: ``helion_attention_forward`` (the attention-interface function), ``register``
(``attn_implementation="helion"``), ``gqa_attention``.
"""

from .attention import gqa_attention, helion_attention_forward, register

__all__ = ["gqa_attention", "helion_attention_forward", "register"]
