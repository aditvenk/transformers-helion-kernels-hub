"""Compare a model's logits across modes (dense reference, stock kernels, Helion).

  python bench/check_logits.py --model gemma3-gguf --mode dense|stock|helion   # writes results/logits/<model>__<mode>.pt
  python bench/check_logits.py --model gemma3-gguf --compare dense,stock,helion

Each mode runs the same token sequence: a prefill of ``--prompt`` tokens (past a sliding window
when the model has one), then ``--steps`` single-token decode steps on the cache, each fed the
reference token (teacher forcing, so every mode sees the same inputs).  Saved per position:
the full last-step logits and the top-1 of every prefill row and decode step.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
OUT = ROOT / "results" / "logits"


@torch.inference_mode()
def run(model_name: str, mode: str, prompt: int, steps: int) -> None:
    import run_model

    tok, model, _ = run_model.load(model_name, mode)
    ids = tok(run_model.FILLER * (prompt // 20 + 40), return_tensors="pt")["input_ids"].to(model.device)
    head, rest = ids[:, :prompt], ids[:, prompt:prompt + steps]
    out = model(head, use_cache=True)
    cache = run_model._cache_of(out)
    prefill_logits = out.logits[0].float()
    rows = {"prefill_top1": prefill_logits.argmax(-1).cpu(), "prefill_last": prefill_logits[-1].cpu()}
    step_logits = []
    for i in range(steps):
        o = model(rest[:, i:i + 1], past_key_values=cache, use_cache=True)
        cache = run_model._cache_of(o)
        step_logits.append(o.logits[0, -1].float().cpu())
    rows["steps"] = torch.stack(step_logits)
    rows["input_ids"] = ids[0, :prompt + steps].cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(rows, OUT / f"{model_name}__{mode}.pt")
    print(f"saved {model_name}/{mode}: prefill {prompt}, steps {steps}", flush=True)


def compare(model_name: str, modes: list[str]) -> None:
    ref_mode, *others = modes
    ref = torch.load(OUT / f"{model_name}__{ref_mode}.pt")
    for mode in others:
        cur = torch.load(OUT / f"{model_name}__{mode}.pt")
        agree = (ref["prefill_top1"] == cur["prefill_top1"]).float().mean().item()
        s_ref, s_cur = ref["steps"], cur["steps"]
        step_agree = (s_ref.argmax(-1) == s_cur.argmax(-1)).float().mean().item()
        lp_ref, lp_cur = torch.log_softmax(s_ref, -1), torch.log_softmax(s_cur, -1)
        kl = (lp_ref.exp() * (lp_ref - lp_cur)).sum(-1)
        scale = s_ref.abs().amax(-1)
        rel = ((s_ref - s_cur).abs().amax(-1) / scale)
        last = (ref["prefill_last"] - cur["prefill_last"]).abs().max().item() / ref["prefill_last"].abs().max().item()
        print(f"{model_name}: {mode} vs {ref_mode}: prefill top-1 agree {agree * 100:.1f}% "
              f"({len(ref['prefill_top1'])} rows), decode top-1 agree {step_agree * 100:.1f}% ({len(s_ref)} steps), "
              f"decode KL mean {kl.mean():.2e} max {kl.max():.2e}, max |dlogit|/max|logit| decode {rel.max():.2e} "
              f"prefill-last {last:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode")
    ap.add_argument("--compare")
    ap.add_argument("--prompt", type=int, default=1100)
    ap.add_argument("--steps", type=int, default=32)
    args = ap.parse_args()
    if args.compare:
        compare(args.model, args.compare.split(","))
    else:
        run(args.model, args.mode, args.prompt, args.steps)


if __name__ == "__main__":
    main()
