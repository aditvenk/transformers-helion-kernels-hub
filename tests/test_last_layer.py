"""``last_layer``: a prompt's forward skips the last layer's work past attention for positions whose logits it
does not keep, with the same KV cache and the same kept logits."""

from __future__ import annotations

import pytest
import torch

from transformers_helion_kernels_hub import last_layer


def tiny_llama(seed: int = 0):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=97, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    return LlamaForCausalLM(config).eval()


@pytest.mark.parametrize("keep", [1, 3])
def test_kept_logits_and_cache_match_the_full_forward(keep):
    from transformers import DynamicCache

    full, pruned = tiny_llama(), tiny_llama()
    assert last_layer.install(pruned)
    ids = torch.randint(0, 97, (1, 21), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ca, cb = DynamicCache(), DynamicCache()
        a = full(ids, past_key_values=ca, use_cache=True, logits_to_keep=keep)
        seen = []
        hook = pruned.model.norm.register_forward_pre_hook(lambda mod, args: seen.append(args[0].shape[1]))
        b = pruned(ids, past_key_values=cb, use_cache=True, logits_to_keep=keep)
        hook.remove()
    assert seen == [keep]  # the final norm saw the kept rows only
    torch.testing.assert_close(b.logits, a.logits, rtol=1e-5, atol=1e-5)
    for la, lb in zip(ca.layers, cb.layers, strict=True):
        torch.testing.assert_close(lb.keys, la.keys, rtol=0, atol=0)
        torch.testing.assert_close(lb.values, la.values, rtol=0, atol=0)


def test_every_position_when_all_logits_are_kept():
    full, pruned = tiny_llama(), tiny_llama()
    last_layer.install(pruned)
    ids = torch.randint(0, 97, (1, 9), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        for kw in ({}, {"logits_to_keep": 0}, {"logits_to_keep": 2, "output_hidden_states": True}):
            a, b = full(ids, **kw), pruned(ids, **kw)
            torch.testing.assert_close(b.logits, a.logits, rtol=0, atol=0)
    assert last_layer.KEEP.get() == 0
