"""transformers' concatenating KV cache against the in-place one (``transformers_helion_kernels_hub.cache``), on the
same helionized model in one process (paired): forward time of T new tokens over a cache of each depth, and
whether the logits match.

  python bench/cache_swap.py --model llama31-gguf [--depths 64,1024,4096] [--ts 1,2,4] [--mode helion|stock]
"""

from __future__ import annotations

import argparse
import copy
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

    from transformers_helion_kernels_hub import cache

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", default="helion")
    ap.add_argument("--depths", default="64,1024,4096")
    ap.add_argument("--ts", default="1,2,4")
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    cache.uninstall()
    tok, model, _ = run_model.load(args.model, args.mode)
    cache.uninstall()  # helionize may have installed it: build each kind explicitly below
    ids = tok(run_model.FILLER * 400, return_tensors="pt")["input_ids"].to(model.device)
    res = []
    for depth in [int(x) for x in args.depths.split(",")]:
        bases = {}
        for kind in ("concat", "in place"):
            if kind == "in place":
                cache.install()
            else:
                cache.uninstall()
            bases[kind] = run_model._cache_of(model(ids[:, :depth], use_cache=True, logits_to_keep=1))
        cache.uninstall()
        layer = type(bases["in place"].layers[0]).__name__
        rest = ids[:, depth:]
        for t in [int(x) for x in args.ts.split(",")]:
            logits = {kind: model(rest[:, :t], past_key_values=copy.deepcopy(b), use_cache=True).logits
                      for kind, b in bases.items()}
            diff = (logits["concat"] - logits["in place"]).abs().max().item()
            best = {kind: 1e9 for kind in bases}
            torch.mps.synchronize()
            for _ in range(args.reps):
                for kind, b in bases.items():
                    c = copy.deepcopy(b)
                    torch.mps.synchronize()
                    t0 = time.perf_counter()
                    model(rest[:, :t], past_key_values=c, use_cache=True)
                    torch.mps.synchronize()
                    best[kind] = min(best[kind], (time.perf_counter() - t0) * 1e3)
            res.append(dict(depth=depth, t=t, ms=best, max_logit_diff=diff))
            print(f"{args.model}/{args.mode} depth {depth:5d} T={t:2d}: concat {best['concat']:6.2f} ms  in place "
                  f"{best['in place']:6.2f} ms ({best['concat'] / best['in place']:.2f}x)  max|dlogit| {diff:.1e}  "
                  f"[{layer}]", flush=True)
    (ROOT / "results" / f"cache_swap__{args.model}__{args.mode}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
