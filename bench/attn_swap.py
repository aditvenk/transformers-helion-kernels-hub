"""Which attention kernel the one-token (and few-token) forwards would want: the same helionized model with its
attention function switched between Helion's kernels and the stock kernels (ggml's vector kernel, torch SDPA),
timed in one process (paired, interleaved, each forward after ~20 ms of GPU work so it starts at full clock;
the median of the repetitions) at several cache depths.

  python bench/attn_swap.py --model llama31-gguf [--depths 1024,4096] [--ts 1,2,4]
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


def attention_impls(model):
    """name -> attention-interface function, all registered under one name the model then uses."""
    from kernels import get_kernel
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    from transformers_helion_kernels_hub import load_kernel

    hel = load_kernel("helion-attention").helion_attention_forward
    zeros: dict = {}

    def none(module, query, key, value, attention_mask, **kw):
        """No attention at all (a preallocated output): what the rest of the forward costs."""
        shape = (query.shape[0], query.shape[2], query.shape[1], value.shape[-1])
        out = zeros.get(shape)
        if out is None:
            out = zeros[shape] = torch.zeros(shape, dtype=query.dtype, device=query.device)
        return out, None

    impls = {"helion": hel, "sdpa": sdpa_attention_forward, "none": none}
    if model.dtype == torch.float32:
        ggml = get_kernel("ggml-org/ggml-attn", version=1)

        def ggml_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None, **kw):
            if sliding_window:
                return hel(module, query, key, value, attention_mask, scaling=scaling, sliding_window=sliding_window, **kw)
            mask = ggml._causal_mask(query, key.shape[2]) if query.shape[2] > 1 else None
            out = ggml.flash_attn(query, key, value, mask, scaling)
            return out.to(query.dtype), None

        impls["ggml"] = ggml_attn
    return impls


@torch.inference_mode()
def main() -> None:
    import run_model
    from transformers import AttentionInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, flash_attention_mask, sdpa_mask

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--depths", default="1024,4096")
    ap.add_argument("--ts", default="1,2,4")
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--inplace-cache", action="store_true")
    args = ap.parse_args()
    if args.inplace_cache:
        from transformers_helion_kernels_hub import cache

        cache.install()
    tok, model, _ = run_model.load(args.model, "helion")
    impls = attention_impls(model)
    current = {"fn": impls["helion"]}

    def dispatch(*a, **kw):
        return current["fn"](*a, **kw)

    AttentionInterface.register("swap", dispatch)
    ALL_MASK_ATTENTION_FUNCTIONS.register("swap", sdpa_mask)
    model.set_attn_implementation("swap")
    ids = tok(run_model.FILLER * 400, return_tensors="pt")["input_ids"].to(model.device)
    cond = torch.randn(4096, 4096, device=model.device, dtype=torch.float16)

    def condition():
        """~20 ms of GPU work right before a timed forward, so each starts at full clock."""
        for _ in range(6):
            cond @ cond
        torch.mps.synchronize()

    res = []
    for depth in [int(x) for x in args.depths.split(",")]:
        current["fn"] = impls["helion"]
        base = run_model._cache_of(model(ids[:, :depth], use_cache=True, logits_to_keep=1))
        rest = ids[:, depth:]
        for t in [int(x) for x in args.ts.split(",")]:
            times = {name: [] for name in impls}
            for name, fn in impls.items():  # warm-up: compiles
                current["fn"] = fn
                model(rest[:, :t], past_key_values=copy.deepcopy(base), use_cache=True)
            torch.mps.synchronize()
            for _ in range(args.reps):
                for name, fn in impls.items():
                    current["fn"] = fn
                    cache = copy.deepcopy(base)
                    torch.mps.synchronize()
                    condition()
                    t0 = time.perf_counter()
                    model(rest[:, :t], past_key_values=cache, use_cache=True)
                    torch.mps.synchronize()
                    times[name].append((time.perf_counter() - t0) * 1e3)
            best = {name: statistics.median(v) for name, v in times.items()}
            res.append(dict(depth=depth, t=t, ms=best))
            print(f"{args.model} depth {depth:5d} T={t:2d}: " + "  ".join(f"{k} {v:6.2f} ms" for k, v in best.items()),
                  flush=True)
    (ROOT / "results" / f"attn_swap__{args.model}{'__inplace' if args.inplace_cache else ''}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
