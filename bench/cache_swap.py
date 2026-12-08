"""KV cache variants on the same helionized model in one process (paired): transformers' concatenating cache, the
in-place cache, and the in-place cache storing float16 (helion-attention's ``kv_cache``): forward time of T new
tokens over a cache of each depth (interleaved; each forward after ~20 ms of GPU work so it starts at full clock;
medians), and how far each variant's logits are from the first's.

  python bench/cache_swap.py --model llama31-gguf [--kinds concat,inplace,inplace16] [--depths 64,1024,4096]
      [--ts 1,2,4] [--mode helion|stock]
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "src"))

#: kind -> (in-place layers?, storage dtype for float32 keys and values)
KINDS = {"concat": (False, None), "inplace": (True, None), "inplace16": (True, torch.float16)}
LABEL = {"concat": "concat", "inplace": "in place", "inplace16": "in place, float16"}


@torch.inference_mode()
def main() -> None:
    import run_model

    from transformers_helion_kernels_hub import load_kernel

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", default="helion")
    ap.add_argument("--kinds", default="concat,inplace")
    ap.add_argument("--depths", default="64,1024,4096")
    ap.add_argument("--ts", default="1,2,4")
    ap.add_argument("--reps", type=int, default=9)
    args = ap.parse_args()
    kv = load_kernel("helion-attention").kv_cache
    tok, model, _ = run_model.load(args.model, args.mode)
    kinds = args.kinds.split(",")
    ids = tok(run_model.FILLER * 400, return_tensors="pt")["input_ids"].to(model.device)
    cond = torch.randn(4096, 4096, device=model.device, dtype=torch.float16)

    def timed(t, base):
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
    for depth in [int(x) for x in args.depths.split(",")]:
        bases = {}
        for kind in kinds:
            inplace, dtype = KINDS[kind]
            kv.install() if inplace else kv.uninstall()
            kv.store_as(model, dtype)
            bases[kind] = run_model._cache_of(model(ids[:, :depth], use_cache=True, logits_to_keep=1))
        kv.uninstall()
        kv.store_as(model, None)
        layer = {kind: f"{type(b.layers[0]).__name__}/{str(b.layers[0].keys.dtype)[6:]}" for kind, b in bases.items()}
        rest = ids[:, depth:]
        for t in [int(x) for x in args.ts.split(",")]:
            logits = {kind: timed(t, b)[1] for kind, b in bases.items()}
            first = logits[kinds[0]]
            diff = {kind: ((lg - first).abs().max() / first.abs().max()).item() for kind, lg in logits.items()}
            times = {kind: [] for kind in bases}
            for _ in range(args.reps):
                for kind, b in bases.items():
                    times[kind].append(timed(t, b)[0])
            ms = {kind: statistics.median(v) for kind, v in times.items()}
            res.append(dict(depth=depth, t=t, ms={LABEL[k]: v for k, v in ms.items()},
                            rel_logit_diff={LABEL[k]: v for k, v in diff.items()}, layers=layer))
            cells = "  ".join(f"{LABEL[k]} {ms[k]:6.2f} ms ({ms[kinds[0]] / ms[k]:.2f}x, dlogit {diff[k]:.1e})"
                              for k in kinds)
            print(f"{args.model}/{args.mode} depth {depth:5d} T={t:2d}: {cells}", flush=True)
    tag = "" if args.kinds == "concat,inplace" else "__" + args.kinds.replace(",", "-")
    (ROOT / "results" / f"cache_swap__{args.model}__{args.mode}{tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
