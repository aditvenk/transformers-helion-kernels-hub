"""Tables for the README from results/*.json: every number a speedup over stock transformers
(the same checkpoint with the kernels transformers ships for it), raw times in an appendix.

  python bench/summarize.py [--effort quick]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
MODELS = [
    ("llama31-gguf", "Llama 3.1 8B Instruct, GGUF Q4_K_M", "llamacpp", "llama.cpp"),
    ("llama31-mlx", "Llama 3.1 8B Instruct, mlx 4-bit", "mlxlm", "mlx-lm"),
    ("gemma3-gguf", "Gemma 3 12B it, GGUF Q4_K_M", "llamacpp", "llama.cpp"),
    ("glimmer-mlx", "Muse Glimmer 30B, mlx 4-bit", "mlxlm", "mlx-lm"),
]
TS = [1, 2, 4, 8, 16]
#: the same-session round each model's rows come from: the GGUF models' latest round runs the float16 KV cache
#: (helionize's default for float32 models); the mlx-lm checkpoints' code path did not change since round 3
ROUND = {"llama31-gguf": "4", "gemma3-gguf": "4", "llama31-mlx": "3", "glimmer-mlx": "3"}
DTS = [1, 4]
KEYS = ["decode", *[f"T{t}" for t in TS], *[f"D{t}" for t in DTS], "pp512", "pp2048"]


def load(*names: str):
    """The first of ``names`` with a results file (a same-session final round's names first)."""
    for name in names:
        path = RES / f"{name}.json"
        if path.exists():
            return json.loads(path.read_text())
    return None


def metrics(r: dict) -> dict:
    """Latencies (ms; lower is better) and prefill throughput (tok/s)."""
    out = {}
    if r is None:
        return out
    if "generate" in r:
        out["decode"] = r["generate"]["decode_ms_per_token"]
    elif "decode_ms_per_token" in r:
        out["decode"] = r["decode_ms_per_token"]
    rows = r["verify"]["rows"] if isinstance(r.get("verify"), dict) else r.get("verify", [])
    for row in rows:
        out[f"T{row['t']}"] = row["ms"]
    for row in (r.get("verify_deep") or {}).get("rows", []):
        out[f"D{row['t']}"] = row["ms"]
    for p in r.get("prefill", []):
        out[f"pp{p['tokens']}"] = p["tokens_per_s"]
    return out


def speedups(base: dict, cur: dict) -> list[str]:
    cells = []
    for key in KEYS:
        if key not in base or key not in cur:
            cells.append("–")
        elif key.startswith("pp"):
            cells.append(f"{cur[key] / base[key]:.2f}x")
        else:
            cells.append(f"{base[key] / cur[key]:.2f}x")
    return cells


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--effort", default="quick")
    args = ap.parse_args()
    head = ("| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | T=1, 4096 cached | T=4, 4096 cached | prefill 512 "
            "| prefill 2048 |\n|---|" + "---|" * 10)
    lines, raw = [], []
    for key, title, ref, ref_name in MODELS:
        r = ROUND[key]
        systems = [("stock transformers", (f"{key}__stock__final{r}",)),
                   ("stock + in-place KV cache", (f"{key}__stock__inplace{r}",)),
                   ("Helion, kernel defaults", (f"{key}__helion__default{r}",)),
                   (f"Helion, autotuned configs ({args.effort})", (f"{key}__helion__tuned{r}",)),
                   (ref_name, (f"{key}__{ref}{r}",))]
        stock = metrics(load(*systems[0][1]))
        if not stock:
            continue
        lines += [f"**{title}** (1.00x = stock transformers)", "", head]
        for label, names in systems[1:]:
            cur = metrics(load(*names))
            if cur:
                lines.append(f"| {label} | " + " | ".join(speedups(stock, cur)) + " |")
        lines.append("")
        for label, names in systems:
            m = metrics(load(*names))
            if m:
                cells = [f"{m[k]:.1f}" if k in m else "–" for k in KEYS[:-2]]
                cells += [f"{m[k]:.0f}" if k in m else "–" for k in ("pp512", "pp2048")]
                raw.append(f"| {title} | {label} | " + " | ".join(cells) + " |")
    print("\n".join(lines))
    print("Raw: decode and verify in ms, prefill in tokens/s.\n")
    print("| model | engine | decode | T=1 | T=2 | T=4 | T=8 | T=16 | T=1, 4096 | T=4, 4096 | prefill 512 | prefill 2048 |"
          "\n|---|---|" + "---|" * 10)
    print("\n".join(raw))


if __name__ == "__main__":
    main()
