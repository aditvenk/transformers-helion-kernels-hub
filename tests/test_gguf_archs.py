from __future__ import annotations

import numpy as np
import pytest
import torch
from gguf import GGUFWriter
from transformers import LlamaConfig, LlamaForCausalLM

from transformers_helion_kernels_hub.gguf_archs import apply_rope_freqs


def _gguf(path, tensors: dict[str, np.ndarray]) -> str:
    writer = GGUFWriter(str(path), "llama")
    for name, data in tensors.items():
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path)


def _model() -> LlamaForCausalLM:
    config = LlamaConfig(vocab_size=32, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2)
    return LlamaForCausalLM(config)


def test_rope_freqs_divide_the_inverse_frequencies(tmp_path):
    # Llama 3.1's GGUF stores its llama3 RoPE scaling as per-frequency divisors, which
    # transformers drops; llama.cpp divides each RoPE angle by them.
    model = _model()
    rotary = model.model.rotary_emb
    plain = rotary.inv_freq.clone()
    factors = np.linspace(1.0, 8.0, plain.numel(), dtype=np.float32)
    assert apply_rope_freqs(model, _gguf(tmp_path / "scaled.gguf", {"rope_freqs.weight": factors}))
    torch.testing.assert_close(rotary.inv_freq, plain / torch.from_numpy(factors))
    torch.testing.assert_close(rotary.original_inv_freq, rotary.inv_freq)


def test_without_rope_freqs_nothing_changes(tmp_path):
    model = _model()
    plain = model.model.rotary_emb.inv_freq.clone()
    other = {"output_norm.weight": np.ones(64, dtype=np.float32)}
    assert not apply_rope_freqs(model, _gguf(tmp_path / "plain.gguf", other))
    torch.testing.assert_close(model.model.rotary_emb.inv_freq, plain)


def test_mismatched_rope_freqs_are_refused(tmp_path):
    model = _model()
    bad = {"rope_freqs.weight": np.ones(3, dtype=np.float32)}
    with pytest.raises(ValueError, match="does not match"):
        apply_rope_freqs(model, _gguf(tmp_path / "bad.gguf", bad))
