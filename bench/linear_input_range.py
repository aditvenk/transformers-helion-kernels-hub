"""The largest |input| each quantized linear sees over a text, prefill path, and whether any comes near
float16's range.

Past 16 rows the GGUF linears round their float32 activations to float16 (``HELION_HUB_GGUF_PRECISION``,
llama.cpp's matrix-matrix contract), whose largest finite value is 65504; llama.cpp's M5 kernel truncates
them to TF32 instead, which keeps float32's range.  This runs the helionized model over windows of a text
(by default WikiText-2's test split, as Track 4's check does: 4 windows of 512 tokens, each starting with
BOS) and records, per linear, the largest |x| among the rows it multiplies (forward pre-hooks on every
GgufLinear / MetalLinear), and fails when any reaches ``--limit`` (3e4: half of float16's range).

  python bench/linear_input_range.py llama31-gguf gemma3-gguf qwen35-gguf llama31-mlx qwen35-mlx \
      --text wiki.test.raw --out results/linear_input_range.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_model import MODELS  # noqa: E402


def snapshot(repo: str) -> Path:
    """The newest locally cached snapshot of ``repo`` (no Hub lookup)."""
    from huggingface_hub import scan_cache_dir

    repos = [r for r in scan_cache_dir().repos if r.repo_id == repo]
    assert repos, f"{repo} is not in the Hugging Face cache"
    return max(repos[0].revisions, key=lambda r: r.last_modified).snapshot_path


def load(name: str):
    """The model ``name`` (``run_model.MODELS``) from its cached snapshot, helionized, and its tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from transformers_helion_kernels_hub import gguf_archs, helionize
    from transformers_helion_kernels_hub.mlx_checkpoint import load_mlx

    spec = MODELS[name]
    root = snapshot(spec["repo"])
    if spec["kind"] == "gguf":
        gguf_archs.register()
        tok = AutoTokenizer.from_pretrained(str(root), gguf_file=spec["file"])
        model = AutoModelForCausalLM.from_pretrained(str(root), gguf_file=spec["file"], device_map="mps")
        gguf_archs.complete(model, str(root / spec["file"]))
    else:
        model, path = load_mlx(str(root))
        tok = AutoTokenizer.from_pretrained(str(path))
    model.eval()
    helionize(model)
    return tok, model


def windows(tok, text: str, n_ctx: int, count: int) -> list[list[int]]:
    ids = tok(text, add_special_tokens=True)["input_ids"]
    bos = tok.bos_token_id
    out = []
    for c in range(count):
        chunk = list(ids[c * n_ctx:(c + 1) * n_ctx])
        assert len(chunk) == n_ctx, "the text is too short"
        if bos is not None:
            chunk[0] = bos
        out.append(chunk)
    return out


def ranges(name: str, text: str, n_ctx: int, count: int) -> dict:
    from transformers.integrations.gguf.utils import GgufLinear
    from transformers.integrations.metal_quantization import MetalLinear

    tok, model = load(name)
    peak: dict[str, float] = {}

    def hook(mod_name):
        def pre(mod, args):
            x = args[0]
            m = x.detach().abs().amax().float().item()
            peak[mod_name] = max(peak.get(mod_name, 0.0), m)
        return pre

    handles = [m.register_forward_pre_hook(hook(n)) for n, m in model.named_modules()
               if isinstance(m, (GgufLinear, MetalLinear))]
    t0 = time.time()
    with torch.inference_mode():
        for chunk in windows(tok, text, n_ctx, count):
            model(torch.tensor([chunk], device="mps"), use_cache=True, logits_to_keep=1)
    torch.mps.synchronize()
    for h in handles:
        h.remove()
    top = sorted(peak.items(), key=lambda kv: -kv[1])
    dtype = str(model.dtype)
    del model
    torch.mps.empty_cache()
    return {"dtype": dtype, "linears": len(peak), "max": top[0][1] if top else 0.0, "top": top[:10],
            "seconds": time.time() - t0, "all": dict(top)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--text", type=Path, required=True)
    ap.add_argument("--n-ctx", type=int, default=512)
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--limit", type=float, default=3e4)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    text = args.text.read_text()
    report = {}
    worst = 0.0
    for name in args.models:
        r = ranges(name, text, args.n_ctx, args.windows)
        report[name] = r
        worst = max(worst, r["max"])
        print(f"{name}: {r['linears']} linears, largest |input| {r['max']:.1f} "
              f"({', '.join(f'{n} {v:.1f}' for n, v in r['top'][:3])})", flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    ok = worst < args.limit
    print(f"largest |input| over all models: {worst:.1f}; limit {args.limit:g}: {'ok' if ok else 'EXCEEDED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
