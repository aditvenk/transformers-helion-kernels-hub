"""llama.cpp on the same GGUF file, as a reference (llama-bench, Metal, all layers on the GPU).

  python bench/llama_cpp.py --model llama31-gguf [--bin ~/github/llama.cpp/build/bin/llama-bench]

Measures what run_model.py measures: decode (64 tokens), a verify sweep (T = 1, 2, 4, 8, 16 new
tokens in one batch at a depth of 1024 cached tokens: llama-bench's ``-p T -d 1024``; T = 1, 4 at
``--deep`` cached tokens) and prefill (512 and 2048 tokens).  Writes ``results/<model>__llamacpp.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from huggingface_hub import hf_hub_download

from run_model import MODELS

ROOT = Path(__file__).resolve().parent.parent


def bench(binary: str, path: str, extra: list[str]) -> list[dict]:
    cmd = [binary, "-m", path, "-ngl", "99", "-fa", "1", "-r", "3", "-o", "json", *extra]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bin", default=os.path.expanduser("~/github/llama.cpp/build/bin/llama-bench"))
    ap.add_argument("--deep", type=int, default=4096, help="also verify T = 1, 4 over a cache this deep (0: no)")
    args = ap.parse_args()
    spec = MODELS[args.model]
    path = hf_hub_download(spec["repo"], spec["file"])
    res = dict(model=args.model, engine="llama.cpp", verify=[], prefill=[])
    for row in bench(args.bin, path, ["-p", "0", "-n", "64"]):
        res["decode_ms_per_token"] = 1e3 / row["avg_ts"]
    for row in bench(args.bin, path, ["-p", "1,2,4,8,16", "-n", "0", "-d", "1024"]):
        t = row["n_prompt"]
        res["verify"].append(dict(t=t, ms=t / row["avg_ts"] * 1e3))
    if args.deep:
        res["verify_deep"] = dict(prompt=args.deep, rows=[])
        for row in bench(args.bin, path, ["-p", "1,4", "-n", "0", "-d", str(args.deep)]):
            t = row["n_prompt"]
            res["verify_deep"]["rows"].append(dict(t=t, ms=t / row["avg_ts"] * 1e3))
    for row in bench(args.bin, path, ["-p", "512,2048", "-n", "0"]):
        res["prefill"].append(dict(tokens=row["n_prompt"], tokens_per_s=row["avg_ts"]))
    print(json.dumps(res, indent=1))
    (ROOT / "results" / f"{args.model}__llamacpp.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
