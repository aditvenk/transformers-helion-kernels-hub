"""Build each kernel's Hub variants, as kernel-builder lays out a noarch (Python-only) kernel.

A kernel source directory (``kernels/<name>/``) holds ``build.toml`` and ``torch-ext/<pkg>/``.
Building writes ``kernels/<name>/build/<variant>/`` for each backend in ``build.toml``
(``torch-metal`` here): the package's files and a ``metadata.json`` (name, id, version,
license, Python dependencies, backend and the files' sha256 digests) that the ``kernels``
library reads when it loads the kernel, from the Hub or from a local path
(``kernels.LocalLayerRepository``, ``kernels.get_local_kernel``).

  python -m transformers_helion_kernels_hub.build            # every kernel
  python -m transformers_helion_kernels_hub.build helion-attention
"""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNELS_DIR = ROOT / "kernels"
SKIP = {"__pycache__"}


def kernel_names() -> list[str]:
    return sorted(p.name for p in KERNELS_DIR.iterdir() if (p / "build.toml").exists())


def _digest(path: Path) -> str:
    return base64.b64encode(hashlib.sha256(path.read_bytes()).digest()).decode()


def build_kernel(name: str) -> Path:
    """Write ``kernels/<name>/build/torch-<backend>/`` for each backend; returns the kernel's
    directory (the ``repo_path`` of a ``LocalLayerRepository``)."""
    src = KERNELS_DIR / name
    spec = tomllib.loads((src / "build.toml").read_text())
    general = spec["general"]
    pkg = src / "torch-ext" / general["name"].replace("-", "_")
    for backend in general.get("backends", ["metal"]):
        variant = src / "build" / f"torch-{backend}"
        if variant.exists():
            shutil.rmtree(variant)
        shutil.copytree(pkg, variant, ignore=shutil.ignore_patterns(*SKIP, "*.pyc"))
        files = sorted(p for p in variant.rglob("*") if p.is_file())
        digest = {str(p.relative_to(variant)): _digest(p) for p in files}
        tag = hashlib.sha256("".join(digest.values()).encode()).hexdigest()[:7]
        meta = {
            "name": general["name"],
            "id": f"_{general['name'].replace('-', '_')}_{backend}_{tag}",
            "version": int(general.get("version", 1)),
            "license": general.get("license", "BSD-3-Clause"),
            "python-depends": list(general.get("python-depends", [])),
            "kernel-depends": [],
            "backend": {"type": backend},
            "digest": {"algorithm": "sha256", "files": digest},
        }
        (variant / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return src


def build_all(names: list[str] | None = None) -> dict[str, Path]:
    return {name: build_kernel(name) for name in (names or kernel_names())}


if __name__ == "__main__":
    for name, path in build_all(sys.argv[1:] or None).items():
        print(f"{name}: {path / 'build'}")
