from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from transformers_helion_kernels_hub.mlx_checkpoint import stored_dtype


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_stored_dtype_is_the_scales(tmp_path, dtype):
    # mlx-community checkpoints say torch_dtype bfloat16 in config.json and store float16 scales;
    # load_mlx's default dtype follows the scales, as mlx-lm computes in them.
    save_file({"model.layers.0.mlp.up_proj.weight": torch.zeros(4, 2, dtype=torch.int32),
               "model.layers.0.mlp.up_proj.scales": torch.zeros(4, 1, dtype=dtype),
               "model.norm.weight": torch.zeros(4, dtype=torch.float32)}, str(tmp_path / "model.safetensors"))
    assert stored_dtype(tmp_path) == dtype
