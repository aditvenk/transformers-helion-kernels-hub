"""Copy the shared modules (``common/_runtime.py``, ``common/_act.py``) into each kernel's
package, so every kernel stays self-contained as a Hub kernel must be.

  python scripts/sync_common.py          # write the copies
  python scripts/sync_common.py --check  # fail if a copy differs (CI / pre-commit)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
#: shared module -> the kernels that use it
SHARED = {
    "_runtime.py": ["helion-gguf-linear", "helion-mlx-linear", "helion-attention", "helion-rmsnorm",
                    "helion-gated-delta-net", "helion-rope"],
    "_act.py": ["helion-gguf-linear", "helion-mlx-linear"],
}


def package_dir(kernel: str) -> Path:
    return ROOT / "kernels" / kernel / "torch-ext" / kernel.replace("-", "_")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    stale = []
    for name, kernels in SHARED.items():
        text = (ROOT / "common" / name).read_text()
        for kernel in kernels:
            dst = package_dir(kernel) / name
            if dst.exists() and dst.read_text() == text:
                continue
            if args.check:
                stale.append(str(dst.relative_to(ROOT)))
            else:
                dst.write_text(text)
                print(f"wrote {dst.relative_to(ROOT)}")
    if stale:
        print("stale copies (run scripts/sync_common.py):\n  " + "\n  ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
