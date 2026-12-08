#!/usr/bin/env python3
"""Upload each kernel to the Hugging Face Hub as a kernel repository: its ``build/`` variants
(as ``scripts``/``build.py`` writes them) and its ``README.md``, to ``<org>/<kernel name>``.

  python scripts/upload_to_hub.py --org <hf-org-or-user> [kernel ...] [--dry-run]

After this, ``kernels.LayerRepository(repo_id="<org>/<kernel name>", layer_name=...)`` (or
``kernels.get_kernel("<org>/<kernel name>")``) loads the kernel from the Hub; a repository from
an organization the Hub has not marked as a trusted kernel publisher needs
``trust_remote_code=True`` (or the repo id in its allowlist).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    from huggingface_hub import HfApi

    from transformers_helion_kernels_hub.build import build_all, kernel_names

    ap = argparse.ArgumentParser()
    ap.add_argument("--org", required=True)
    ap.add_argument("kernels", nargs="*")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    names = args.kernels or kernel_names()
    api = HfApi()
    for name, path in build_all(names).items():
        repo_id = f"{args.org}/{name}"
        print(f"{repo_id}: {path / 'build'} + README.md")
        if args.dry_run:
            continue
        api.create_repo(repo_id, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(repo_id=repo_id, folder_path=str(path / "build"), path_in_repo="build",
                          ignore_patterns=["**/__pycache__/**", "*.pyc"])
        api.upload_file(repo_id=repo_id, path_or_fileobj=str(path / "README.md"), path_in_repo="README.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
