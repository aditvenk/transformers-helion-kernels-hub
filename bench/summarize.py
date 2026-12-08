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
    for p in r.get("prefill", []):
        out[f"pp{p['tokens']}"] = p["tokens_per_s"]
    return out


def speedups(base: dict, cur: dict) -> list[str]:
    cells = []
    for key in ["decode", *[f"T{t}" for t in TS], "pp512", "pp2048"]:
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
    head = "| | decode | verify T=1 | T=2 | T=4 | T=8 | T=16 | prefill 512 | prefill 2048 |\n|---|" + "---|" * 8
    lines, raw = [], []
    for key, title, ref, ref_name in MODELS:
        stock = metrics(load(f"{key}__stock__final", f"{key}__stock"))
        if not stock:
            continue
        lines += [f"**{title}** (1.00x = stock transformers)", "", head]
        for label, names in [("Helion, kernel defaults", (f"{key}__helion__default", f"{key}__helion__none")),
                             (f"Helion, autotuned configs ({args.effort})", (f"{key}__helion__tuned", f"{key}__helion__{args.effort}")),
                             (ref_name, (f"{key}__{ref}",))]:
            cur = metrics(load(*names))
            if cur:
                lines.append(f"| {label} | " + " | ".join(speedups(stock, cur)) + " |")
        lines.append("")
        for label, names in [("stock transformers", (f"{key}__stock__final", f"{key}__stock")),
                             ("Helion, kernel defaults", (f"{key}__helion__default", f"{key}__helion__none")),
                             (f"Helion, autotuned ({args.effort})", (f"{key}__helion__tuned", f"{key}__helion__{args.effort}")),
                             (ref_name, (f"{key}__{ref}",))]:
            m = metrics(load(*names))
            if m:
                cells = [f"{m[k]:.1f}" if k in m else "–" for k in ["decode", *[f"T{t}" for t in TS]]]
                cells += [f"{m[k]:.0f}" if k in m else "–" for k in ("pp512", "pp2048")]
                raw.append(f"| {title} | {label} | " + " | ".join(cells) + " |")
    print("\n".join(lines))
    print("Raw: decode and verify in ms, prefill in tokens/s.\n")
    print("| model | engine | decode | T=1 | T=2 | T=4 | T=8 | T=16 | prefill 512 | prefill 2048 |\n|---|---|"
          + "---|" * 8)
    print("\n".join(raw))


if __name__ == "__main__":
    main()
