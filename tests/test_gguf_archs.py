from __future__ import annotations

import numpy as np
import pytest
import torch
from gguf import GGUFWriter, RopeScalingType
from transformers import Gemma3ForCausalLM, Gemma3TextConfig, LlamaConfig, LlamaForCausalLM

from transformers_helion_kernels_hub.gguf_archs import apply_rope_freqs, apply_rope_scaling, complete


def _gguf(path, tensors: dict[str, np.ndarray], arch: str = "llama", linear: float | None = None) -> str:
    writer = GGUFWriter(str(path), arch)
    if linear is not None:
        writer.add_rope_scaling_type(RopeScalingType.LINEAR)
        writer.add_rope_scaling_factor(linear)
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


def _gemma3() -> Gemma3ForCausalLM:
    config = Gemma3TextConfig(vocab_size=32, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                              num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=8)
    return Gemma3ForCausalLM(config)


def test_linear_scaling_of_the_global_layers(tmp_path):
    # Gemma 3's GGUF states linear RoPE scaling (factor 8), which llama.cpp applies to the global
    # layers and transformers drops; the sliding layers keep theirs.
    model = _gemma3()
    rotary = model.model.rotary_emb
    full, local = rotary.full_attention_inv_freq.clone(), rotary.sliding_attention_inv_freq.clone()
    path = _gguf(tmp_path / "gemma.gguf", {"output_norm.weight": np.ones(64, np.float32)}, "gemma3", 8.0)
    assert apply_rope_scaling(model, path)
    torch.testing.assert_close(rotary.full_attention_inv_freq, full / 8)
    torch.testing.assert_close(rotary.full_attention_original_inv_freq, full / 8)
    torch.testing.assert_close(rotary.sliding_attention_inv_freq, local)
    assert model.config.rope_parameters["full_attention"]["rope_type"] == "linear"
    # Once the config states a scaling, it is not applied twice.
    assert not apply_rope_scaling(model, path)
    torch.testing.assert_close(rotary.full_attention_inv_freq, full / 8)


def test_complete_reports_what_it_changed(tmp_path):
    model = _model()
    path = _gguf(tmp_path / "plain.gguf", {"output_norm.weight": np.ones(64, dtype=np.float32)})
    assert complete(model, path) == {"rope_freqs": False, "rope_scaling": False, "tied_lm_head": False}

