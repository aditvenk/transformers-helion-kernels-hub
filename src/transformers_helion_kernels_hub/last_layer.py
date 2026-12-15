"""Prefill without the last decoder layer's work for positions whose logits are not kept.

A prompt's forward keeps the logits of its last positions only (``logits_to_keep``: generate's prefill, a
llama-bench ``pp`` test).  Every position's keys and values still enter the KV cache, so every layer's
attention runs on all positions, but the positions whose logits are dropped need nothing of the last
layer past its attention: llama.cpp skips the last layer's FFN for them (``ggml_get_rows`` of the output
positions after the last attention), and mlx-lm's prompt loop never evaluates the last layer's attention
output and MLP for them.  ``install`` gives a model's last decoder layer a forward that, while
``KEEP`` is set to k (``keep_rows``), takes the last k positions after its attention: the residual add,
the post-attention norm and the MLP run on k rows, and the layer returns k rows (the final norm and the
LM head then see only them, as ``logits_to_keep`` slices).  The KV cache is the same; the kept positions'
logits are what the full forward computes, up to the kernels a k-row MLP takes (llama.cpp's FFN, too,
then runs on its output rows alone).
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import types

import torch

#: Positions whose logits the current forward keeps (0: all; the layer computes every position).
KEEP: contextvars.ContextVar[int] = contextvars.ContextVar("helion_keep_rows", default=0)

#: Decoder layers whose forward is input_layernorm -> self_attn -> residual add -> post_attention_layernorm ->
#: mlp -> residual add (transformers 5.27), so the pruned forward below computes what theirs does.
PRE_NORM_LAYERS = ("LlamaDecoderLayer", "MistralDecoderLayer", "Qwen2DecoderLayer", "Qwen3DecoderLayer")


def _layers(model):
    for name in ("model.layers", "model.language_model.layers", "language_model.model.layers"):
        obj = model
        try:
            for part in name.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        return obj
    return None


def _pruned_forward(self, hidden_states: torch.Tensor, *args, **kwargs):
    keep = KEEP.get()
    if not keep or args or hidden_states.dim() != 3 or hidden_states.shape[1] <= keep:
        return type(self).forward(self, hidden_states, *args, **kwargs)
    residual = hidden_states[:, -keep:]
    h = self.input_layernorm(hidden_states)
    h, _ = self.self_attn(hidden_states=h, **kwargs)
    h = residual + h[:, -keep:]
    residual = h
    h = self.post_attention_layernorm(h)
    h = self.mlp(h)
    return residual + h


@contextlib.contextmanager
def keep_rows(k: int):
    """Within the block, forwards keep the logits of their last ``k`` positions only."""
    token = KEEP.set(k)
    try:
        yield
    finally:
        KEEP.reset(token)


def install(model) -> bool:
    """Give ``model``'s last decoder layer the pruned forward and its ``forward`` the ``logits_to_keep`` gate
    (a positive int, without labels or requested hidden states or attentions); returns whether it did (a
    model whose last layer is not one of ``PRE_NORM_LAYERS`` keeps its forward)."""
    layers = _layers(model)
    if not layers or type(layers[-1]).__name__ not in PRE_NORM_LAYERS:
        return False
    last = layers[-1]
    if not all(hasattr(last, a) for a in ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp")):
        return False
    last.forward = types.MethodType(_pruned_forward, last)
    inner = model.forward

    @functools.wraps(inner)
    def forward(*args, **kwargs):
        k = kwargs.get("logits_to_keep", 0)
        if (not isinstance(k, int) or isinstance(k, bool) or k <= 0 or kwargs.get("labels") is not None
                or kwargs.get("output_hidden_states") or kwargs.get("output_attentions")):
            return inner(*args, **kwargs)
        with keep_rows(k):
            return inner(*args, **kwargs)

    model.forward = forward
    return True
