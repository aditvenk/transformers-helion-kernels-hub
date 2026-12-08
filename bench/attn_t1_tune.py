"""Tune the few-row (decode) split attention in place: the helionized model's forward of one new token over a
cache of each depth, with the split kernel's key chunk and config overridden (``attention.PLAN_OVERRIDE``), paired
in one process.  Also times the split kernel without its combine, and no attention at all.

  python bench/attn_t1_tune.py --model llama31-gguf [--depths 1024,4096]
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "src"))


@torch.inference_mode()
def main() -> None:
    import run_model

    from transformers_helion_kernels_hub import cache, load_kernel

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--depths", default="1024,4096")
    ap.add_argument("--t", type=int, default=1)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--stage", default="1")
    args = ap.parse_args()
    cache.install()
    tok, model, _ = run_model.load(args.model, "helion")
    attn = load_kernel("helion-attention").attention
    ids = tok(run_model.FILLER * 400, return_tensors="pt")["input_ids"].to(model.device)
    bases = {d: run_model._cache_of(model(ids[:, :d], use_cache=True, logits_to_keep=1))
             for d in [int(x) for x in args.depths.split(",")]}
    rest = ids[:, max(bases):]
    g = None

    def fwd(base):
        c = copy.deepcopy(base)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        model(rest[:, :args.t], past_key_values=c, use_cache=True)
        torch.mps.synchronize()
        return (time.perf_counter() - t0) * 1e3

    variants = {"current": None}
    if args.stage == "1":
        for chunk, nw in itertools.product((64, 128, 256, 512), (1, 2, 4, 8)):
            variants[f"c{chunk} nw{nw} bn64 mpp"] = (chunk, {"block_sizes": [1, 8, 64], "num_warps": nw,
                                                             "metal_matmul": "mpp"})
    else:
        chunk, nw = [int(x) for x in args.stage.split(":")]
        for bn, mm in itertools.product((32, 64, 128), ("mpp", "fragment")):
            if bn <= chunk:
                variants[f"c{chunk} nw{nw} bn{bn} {mm}"] = (chunk, {"block_sizes": [1, 8, bn], "num_warps": nw,
                                                                    "metal_matmul": mm})
    results = {name: {d: 1e9 for d in bases} for name in variants}
    ok = {}
    for name, plan in variants.items():
        attn.PLAN_OVERRIDE = (lambda rows, s, d, gg, dt, plan=plan: plan if rows <= 8 else None) if plan else None
        try:
            for base in bases.values():
                fwd(base)
            ok[name] = True
        except Exception as e:  # noqa: BLE001 - a config that does not compile
            ok[name] = False
            print(f"  {name}: {type(e).__name__}: {str(e).splitlines()[0][:120]}", flush=True)
    for _ in range(args.reps):
        for name, plan in variants.items():
            if not ok[name]:
                continue
            attn.PLAN_OVERRIDE = (lambda rows, s, d, gg, dt, plan=plan: plan if rows <= 8 else None) if plan else None
            for d, base in bases.items():
                results[name][d] = min(results[name][d], fwd(base))
    attn.PLAN_OVERRIDE = None
    ranked = sorted((n for n in variants if ok[n]), key=lambda n: sum(results[n].values()))
    for name in ranked:
        print(f"{args.model} T={args.t} {name:24s} " + "  ".join(f"d{d} {results[name][d]:6.2f} ms" for d in bases),
              flush=True)
    out = ROOT / "results" / f"attn_t1_tune__{args.model}__T{args.t}__s{args.stage.replace(':', '-')}.json"
    out.write_text(json.dumps({n: results[n] for n in ranked}, indent=1))


if __name__ == "__main__":
    main()
