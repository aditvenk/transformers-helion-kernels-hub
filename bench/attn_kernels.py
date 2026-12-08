"""Attention kernels at decode and verify sizes, per call: Helion (split + combine) against ggml's vector kernel
(vec + reduce: the Hub's ggml-attn, which stock transformers runs on GGUF models and llama.cpp runs itself) and
torch SDPA (stock transformers on mlx checkpoints).

Each system cycles through a pool of distinct caches, one per layer, as a forward reads a different cache in every
layer; systems are interleaved round by round and each keeps its best round.

  python bench/attn_kernels.py [--models llama31,gemma3,glimmer] [--ts 1,2,4,8,16] [--ss 1024,4096] [--dtypes float32,bfloat16]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

#: query heads, key/value heads, head dim, layers
SHAPES = {"llama31": (32, 8, 128, 32), "gemma3": (16, 8, 256, 48), "glimmer": (32, 2, 128, 52), "qwen35": (24, 4, 256, 16)}


def systems(dtype: torch.dtype):
    from kernels import get_kernel

    from transformers_helion_kernels_hub import load_kernel

    hel = load_kernel("helion-attention")
    attn = hel.attention
    ggml = get_kernel("ggml-org/ggml-attn", version=1)

    def helion(q, k, v, scale, mask):
        return attn.gqa_attention(q, k, v, scale)

    def helion_split_only(q, k, v, scale, mask):
        h, t, d = q.shape
        hkv, s, _ = k.shape
        g = h // hkv
        rows = t * g
        qr = q.view(hkv, g, d) if t == 1 else q.view(hkv, g, t, d).permute(0, 2, 1, 3).reshape(hkv, rows, d)
        bm = 8 if rows <= 8 else (16 if rows <= 16 else 32)
        nw = 4 if rows <= 8 else 8
        if rows <= 8:
            chunk, bn = (64 if s <= 2048 else 256), 64
        else:
            chunk, bn = (64 if s <= 2048 and rows <= 48 else 128), 32
        dt = str(q.dtype).removeprefix("torch.")
        tag = f"rows{bm}|d{d}|g{g}|c{chunk}|{dt}"
        return attn._run(attn.attn_split, (qr, k, v, chunk, g, scale * attn.LOG2E, attn.NO_WINDOW),
                         f"attn_split|{tag}", {"block_sizes": [1, bm, bn], "num_warps": nw, "metal_matmul": "mpp"})

    def ggml_vec(q, k, v, scale, mask):
        return ggml.flash_attn(q[None], k[None], v[None], mask, scale)

    def sdpa(q, k, v, scale, mask):
        return torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=mask, scale=scale,
                                                                enable_gqa=True)

    out = {"helion": helion, "helion split only": helion_split_only, "sdpa": sdpa}
    if dtype in (torch.float32, torch.float16):
        out["ggml (vec + reduce)"] = ggml_vec
    return out, ggml


def bench(model: str, dtype: torch.dtype, t: int, s: int, rounds: int = 7) -> dict:
    h, hkv, d, layers = SHAPES[model]
    fns, ggml = systems(dtype)
    pool = []
    for _ in range(min(layers, 32)):
        q = torch.randn(h, t, d, device="mps", dtype=dtype)
        k = torch.randn(hkv, s, d, device="mps", dtype=dtype)
        v = torch.randn(hkv, s, d, device="mps", dtype=dtype)
        pool.append((q, k, v))
    scale = 1.0 / math.sqrt(d)
    masks = {}
    if t > 1:
        future = torch.ones(t, s, dtype=torch.bool, device="mps").triu(1 + s - t)
        masks["ggml (vec + reduce)"] = torch.zeros(t, s, dtype=torch.float16, device="mps").masked_fill_(
            future, float("-inf"))[None, None]
        masks["sdpa"] = ~future[None, None]
    ref = None
    best = {}
    for name, fn in fns.items():
        q, k, v = pool[0]
        out = fn(q, k, v, scale, masks.get(name))
        if name in ("helion", "ggml (vec + reduce)", "sdpa"):
            o = out.float().reshape(-1)
            if ref is None:
                kk, vv = k.float().repeat_interleave(h // hkv, 0), v.float().repeat_interleave(h // hkv, 0)
                sc = torch.einsum("htd,hsd->hts", q.float(), kk) * scale
                if t > 1:
                    sc = sc.masked_fill(torch.ones(t, s, dtype=torch.bool, device="mps").triu(1 + s - t), float("-inf"))
                ref = torch.einsum("hts,hsd->thd", sc.softmax(-1), vv).reshape(-1)
            err = ((o - ref).abs().max() / ref.abs().max()).item()
            if err > 3e-2:
                print(f"  ! {name} rel err {err:.2e}", flush=True)
        best[name] = 1e9
    torch.mps.synchronize()
    for _ in range(rounds):
        for name, fn in fns.items():
            mask = masks.get(name)
            torch.mps.synchronize()
            t0 = time.perf_counter()
            for q, k, v in pool:
                fn(q, k, v, scale, mask)
            torch.mps.synchronize()
            best[name] = min(best[name], (time.perf_counter() - t0) / len(pool) * 1e6)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="llama31,gemma3,glimmer")
    ap.add_argument("--ts", default="1,2,4,8,16")
    ap.add_argument("--ss", default="1024,4096")
    ap.add_argument("--dtypes", default="float32,bfloat16")
    ap.add_argument("--out", default=str(ROOT / "results" / "attn_kernels.json"))
    args = ap.parse_args()
    rows = []
    for model in args.models.split(","):
        for dtype in [getattr(torch, x) for x in args.dtypes.split(",")]:
            for s in [int(x) for x in args.ss.split(",")]:
                for t in [int(x) for x in args.ts.split(",")]:
                    best = bench(model, dtype, t, s)
                    rows.append(dict(model=model, dtype=str(dtype)[6:], s=s, t=t, us=best))
                    cells = "  ".join(f"{k} {v:7.1f}" for k, v in best.items())
                    print(f"{model:8s} {str(dtype)[6:]:8s} S={s:5d} T={t:2d}: {cells}", flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
