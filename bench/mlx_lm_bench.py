"""mlx-lm on the same mlx 4-bit checkpoint, as a reference.

  ~/github/muse-glimmer-et-helion/work/venv-mlx/bin/python bench/mlx_lm_bench.py --repo mlx-community/Meta-Llama-3.1-8B-Instruct-4bit --name llama31-mlx

Measures what run_model.py measures: decode (greedy steps, synced per token, after a short
prompt), a verify sweep (one forward of T tokens over a 1024-token cache, T = 1, 2, 4, 8, 16; T = 1, 4
over a ``--deep``-token cache) and prefill (512 and 2048 tokens, through mlx-lm's own prompt loop:
the last position's logits only, as run_model.py's prefill and llama-bench's ``pp`` compute).  Writes ``results/<name>__mlxlm.json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

ROOT = Path(__file__).resolve().parent.parent
FILLER = ("The quick brown fox jumps over the lazy dog while the GPU streams weights from unified memory. "
          "Each decode step reads every parameter once, so bandwidth sets the floor. ")


def timed(fn, reps=3):
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--deep", type=int, default=4096, help="also verify T = 1, 4 over a cache this deep (0: no)")
    args = ap.parse_args()
    model, tok = load(args.repo)
    ids = mx.array(tok.encode(FILLER * (max(args.deep, 1024) // 20 + 40)))
    res = {"model": args.name, "engine": "mlx-lm", "prefill": [], "verify": []}
    mx.eval(model(ids[None, :16], cache=make_prompt_cache(model)))
    cache = make_prompt_cache(model)
    nxt = mx.argmax(model(ids[None, :32], cache=cache)[:, -1], axis=-1)
    mx.eval(nxt)
    for _ in range(3):
        nxt = mx.argmax(model(nxt[None], cache=cache)[:, -1], axis=-1)
        mx.eval(nxt)
    steps = 64
    t = time.perf_counter()
    for _ in range(steps):
        nxt = mx.argmax(model(nxt[None], cache=cache)[:, -1], axis=-1)
        mx.eval(nxt)
    res["decode_ms_per_token"] = (time.perf_counter() - t) / steps * 1e3
    print(f"[mlx-lm] decode {res['decode_ms_per_token']:.1f} ms/token", flush=True)
    def verify(depth, ts):
        base = make_prompt_cache(model)
        mx.eval(model(ids[None, :depth], cache=base))
        mx.eval([c.state for c in base])
        rows = []
        for t_ in ts:
            best = 1e9
            for _ in range(3):
                c = copy.deepcopy(base)
                mx.eval([s.state for s in c])
                t0 = time.perf_counter()
                mx.eval(model(ids[None, depth:depth + t_], cache=c))
                best = min(best, time.perf_counter() - t0)
            rows.append(dict(t=t_, ms=best * 1e3))
            print(f"[mlx-lm] verify depth {depth} T={t_:3d}: {best * 1e3:8.1f} ms", flush=True)
        return rows

    res["verify"] = verify(1024, (1, 2, 4, 8, 16))
    if args.deep:
        res["verify_deep"] = dict(prompt=args.deep, rows=verify(args.deep, (1, 4)))
    for n in (512, 2048):
        def run():
            # mlx-lm's own prompt loop (generate_step): chunks of up to 2048 tokens that only fill the
            # cache, then the last token, whose logits alone are computed (model(ids)[:, -1] would
            # evaluate the LM head over every prompt position)
            c = make_prompt_cache(model)
            done = 0
            while done < n - 1:
                step = min(2048, n - 1 - done)
                model(ids[None, done:done + step], cache=c)
                mx.eval([e.state for e in c])
                done += step
            mx.eval(model(ids[None, n - 1:n], cache=c)[:, -1])
        s = timed(run, reps=2)
        res["prefill"].append(dict(tokens=n, seconds=s, tokens_per_s=n / s))
        print(f"[mlx-lm] prefill {n:5d}: {n / s:7.1f} tok/s", flush=True)
    (ROOT / "results" / f"{args.name}__mlxlm.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
