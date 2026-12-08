"""Shared test setup: the repository's ``src`` on the path, and each kernel loaded the way the
``kernels`` library loads a Hub kernel (built first)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def pytest_collection_modifyitems(config, items):
    if not torch.backends.mps.is_available():
        skip = pytest.mark.skip(reason="needs an Apple GPU (MPS)")
        for item in items:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def load():
    from transformers_helion_kernels_hub import load_kernel

    return load_kernel
