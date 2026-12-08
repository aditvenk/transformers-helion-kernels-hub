"""Paired next-token NLL and KL of two KV cache dtypes on WikiText-2: the same helionized model in one process,
each window run twice (float32 cache, float16 cache), so the difference is the cache's storage alone.

Windows: consecutive ``--length``-token windows of WikiText-2 raw train text (``--text``), the first ``--windows``.
Per window and arm: one forward over the window (attention reads the cache the forward writes, so every position
attends over cached keys and values in the arm's dtype), the NLL of each next token, and per position KL(float32
|| float16) and top-1 agreement.  Reports the mean NLL difference with a 95% interval over windows, over all
positions and over the window's second half (the longest contexts).

  python bench/nll_kv_dtype.py --model llama31-gguf [--windows 512] [--length 1024] [--text wiki.train.raw]
  python bench/nll_kv_dtype.py --model llama31-gguf --start 0 --count 64     # one chunk of the windows (a short
  python bench/nll_kv_dtype.py --model llama31-gguf --aggregate              # GPU hold); then the summary
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "src"))


def windows(tok, path: str, n: int, length: int) -> list[torch.Tensor]:
    text = Path(path).read_text()
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    out = []
    step = length - len(bos)
    for i in range(n):
        chunk = ids[i * step:(i + 1) * step]
        if len(chunk) < step:
            break
        out.append(torch.cat([torch.tensor(bos, dtype=ids.dtype), chunk]))
    return out


def interval(xs: list[float]) -> tuple[float, float, float]:
    m = statistics.fmean(xs)
    half = 1.96 * statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
    return m, m - half, m + half


KEYS = ("nll32", "nll16", "dnll", "dnll_late", "kl", "kl_late", "agree")


def chunk_path(model: str, start: int) -> Path:
    return ROOT / "results" / "nll_kv_dtype" / f"{model}__{start:04d}.json"


def aggregate(model: str, n: int, length: int, text: str) -> dict:
    per = {k: [] for k in KEYS}
    files = sorted(chunk_path(model, 0).parent.glob(f"{model}__*.json"))
    rows = [w for f in files for w in json.loads(f.read_text())["windows"] if w["i"] < n]
    for w in sorted(rows, key=lambda w: w["i"]):
        for k in KEYS:
            per[k].append(w[k])
    summary = {"model": model, "windows": len(rows), "length": length, "text": Path(text).name}
    for key in KEYS:
        m, lo, hi = interval(per[key])
        summary[key] = dict(mean=m, lo=lo, hi=hi)
    summary["ppl32"] = math.exp(summary["nll32"]["mean"])
    summary["ppl16"] = math.exp(summary["nll16"]["mean"])
    (ROOT / "results" / f"nll_kv_dtype__{model}.json").write_text(json.dumps(summary, indent=1))
    return summary


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--windows", type=int, default=512)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=0, help="windows in this run (0: all from --start)")
    ap.add_argument("--length", type=int, default=1024)
    ap.add_argument("--text", default="/tmp/thk/wiki.train.raw")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    if args.aggregate:
        print(json.dumps(aggregate(args.model, args.windows, args.length, args.text), indent=1))
        return
    import run_model

    from transformers_helion_kernels_hub import load_kernel

    kv = load_kernel("helion-attention").kv_cache
    tok, model, _ = run_model.load(args.model, "helion")
    wins = windows(tok, args.text, args.windows, args.length)
    stop = len(wins) if not args.count else min(len(wins), args.start + args.count)
    arms = {"float32": None, "float16": torch.float16}
    rows = []
    t0 = time.time()
    for i in range(args.start, stop):
        ids = wins[i][None].to(model.device)
        logp = {}
        for arm, dtype in arms.items():
            kv.store_as(model, dtype)
            logits = model(ids, use_cache=True).logits[0, :-1].float()
            logp[arm] = torch.log_softmax(logits, -1)
        target = ids[0, 1:]
        nll = {arm: -lp.gather(-1, target[:, None])[:, 0] for arm, lp in logp.items()}
        kl = (logp["float32"].exp() * (logp["float32"] - logp["float16"])).sum(-1).clamp_min(0)
        late = slice(len(target) // 2, None)
        d = nll["float16"] - nll["float32"]
        rows.append(dict(i=i, nll32=nll["float32"].mean().item(), nll16=nll["float16"].mean().item(),
                         dnll=d.mean().item(), dnll_late=d[late].mean().item(), kl=kl.mean().item(),
                         kl_late=kl[late].mean().item(),
                         agree=(logp["float32"].argmax(-1) == logp["float16"].argmax(-1)).float().mean().item()))
    kv.store_as(model, kv.default_dtype())
    path = chunk_path(args.model, args.start)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"start": args.start, "length": args.length, "windows": rows}, indent=1))
    m, lo, hi = interval([r["dnll"] for r in rows])
    print(f"[{args.model}] windows {args.start}-{stop - 1} ({time.time() - t0:.0f}s): dNLL {m:+.5f} [{lo:+.5f}, {hi:+.5f}], "
          f"KL {statistics.fmean(r['kl'] for r in rows):.2e}", flush=True)


if __name__ == "__main__":
    main()
