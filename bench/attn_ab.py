"""Paired A/B of helion-attention against an earlier revision of it, inside the helionized model: the same
process runs the forward with this checkout's ``gqa_attention`` and with the one at ``--rev`` (its
attention.py, runtime and config table, loaded as a separate package), interleaved, each forward after
~20 ms of GPU work so it starts at full clock; medians of the repetitions.

  python bench/attn_ab.py --model gemma3-gguf --rev 2b2546c [--ts 1,2] [--depths 1024,4096]
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "src"))
PKG = "kernels/helion-attention/torch-ext/helion_attention"


def load_revision(rev: str):
    """helion-attention's attention module as of ``rev``, importable beside this checkout's."""
    tmp = Path(tempfile.mkdtemp(prefix="attn_ab_"))
    pkg = tmp / f"helion_attention_{rev}"
    (pkg / "configs").mkdir(parents=True)
    for name in ("attention.py", "_runtime.py", "configs/apple-m4-max.json"):
        text = subprocess.run(["git", "-C", str(ROOT), "show", f"{rev}:{PKG}/{name}"], capture_output=True,
                              text=True, check=True).stdout
        (pkg / name).write_text(text)
    (pkg / "__init__.py").write_text("")
    sys.path.insert(0, str(tmp))
    return importlib.import_module(f"helion_attention_{rev}.attention")


@torch.inference_mode()
def main() -> None:
    import run_model

    from transformers_helion_kernels_hub import cache, load_kernel

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rev", required=True)
    ap.add_argument("--ts", default="1,2")
    ap.add_argument("--depths", default="1024,4096")
    ap.add_argument("--reps", type=int, default=11)
    args = ap.parse_args()
    cache.install()
    tok, model, _ = run_model.load(args.model, "helion")
    attn = load_kernel("helion-attention").attention
    variants = {"this checkout": attn.gqa_attention, args.rev: load_revision(args.rev).gqa_attention}
    ids = tok(run_model.FILLER * 400, return_tensors="pt")["input_ids"].to(model.device)
    depths = [int(x) for x in args.depths.split(",")]
    bases = {d: run_model._cache_of(model(ids[:, :d], use_cache=True, logits_to_keep=1)) for d in depths}
    rest = ids[:, max(depths):]
    cond = torch.randn(4096, 4096, device=model.device, dtype=torch.float16)

    def fwd(base, t):
        c = copy.deepcopy(base)
        torch.mps.synchronize()
        for _ in range(6):
            cond @ cond
        torch.mps.synchronize()
        t0 = time.perf_counter()
        out = model(rest[:, :t], past_key_values=c, use_cache=True).logits
        torch.mps.synchronize()
        return (time.perf_counter() - t0) * 1e3, out

    res = []
    for t in [int(x) for x in args.ts.split(",")]:
        outs = {}
        for name, fn in variants.items():
            attn.gqa_attention = fn
            outs[name] = {d: fwd(b, t)[1].float() for d, b in bases.items()}
        a, b = list(variants)
        diff = max((outs[a][d] - outs[b][d]).abs().max().item() for d in bases)
        times = {n: {d: [] for d in bases} for n in variants}
        for _ in range(args.reps):
            for name, fn in variants.items():
                attn.gqa_attention = fn
                for d, base in bases.items():
                    times[name][d].append(fwd(base, t)[0])
        attn.gqa_attention = variants[a]
        for d in bases:
            new, old = statistics.median(times[a][d]), statistics.median(times[b][d])
            res.append(dict(t=t, depth=d, ms_new=new, ms_old=old, speedup=old / new, max_logit_diff=diff))
            print(f"{args.model} T={t} depth {d}: this checkout {new:6.2f} ms, {args.rev} {old:6.2f} ms "
                  f"({old / new:.3f}x)  max|dlogit| {diff:.1e}", flush=True)
    out = ROOT / "results" / f"attn_ab__{args.model}__{args.rev}.json"
    out.write_text(json.dumps(dict(model=args.model, rev=args.rev, rows=res), indent=1))


if __name__ == "__main__":
    main()
