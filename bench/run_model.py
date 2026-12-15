"""Run one model in transformers, stock or helionized, and time it on the Mac's GPU.

  python bench/run_model.py --model llama31-gguf --mode stock
  HELION_HUB_AUTOTUNE_EFFORT=quick python bench/run_model.py --model llama31-gguf --mode helion

Models (``MODELS``): GGUF checkpoints load through transformers' packed GGUF path (the stock
kernels are llama.cpp's Metal kernels from the kernels Hub; ``gguf_archs.register()`` adds Llama
and Gemma 3 to it), or with ``--mode dense`` as transformers 5.26 loads them by itself (dequantized
to a dense float32 model); mlx 4-bit checkpoints load into
transformers' Metal affine quantization (``MetalConfig``; the stock kernels are MLX's from the
kernels Hub) with ``transformers_helion_kernels_hub.mlx_checkpoint``.

Measured, in one process: greedy generation (the tokens and decode ms/token), a verify sweep
(a forward of T new rows against a 1024-token cache, T = 1, 2, 4, 8, 16) and prefill.  Writes
``results/<model>__<mode>[__<tag>].json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

MODELS = {
    "llama31-gguf": dict(kind="gguf", repo="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
                         file="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"),
    "llama31-mlx": dict(kind="mlx", repo="mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
    "gemma3-gguf": dict(kind="gguf", repo="unsloth/gemma-3-12b-it-GGUF", file="gemma-3-12b-it-Q4_K_M.gguf"),
    "glimmer-mlx": dict(kind="mlx", repo="mlx-community/Muse-Glimmer-30B-4bit"),
    "qwen35-gguf": dict(kind="gguf", repo="unsloth/Qwen3.5-27B-GGUF", file="Qwen3.5-27B-Q4_K_M.gguf"),
    "qwen35-mlx": dict(kind="mlx", repo="mlx-community/Qwen3.5-27B-4bit"),
}
PROMPT = "Explain in one paragraph why a GPU kernel launch has overhead."
FILLER = ("The quick brown fox jumps over the lazy dog while the GPU streams weights from unified memory. "
          "Each decode step reads every parameter once, so bandwidth sets the floor. ")


def sync() -> None:
    torch.mps.synchronize()


def load(name: str, mode: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = MODELS[name]
    t = time.time()
    if spec["kind"] == "gguf":
        if mode != "dense":
            # keep the linears packed (transformers 5.26 does so for Qwen3.5 / LFM2 only)
            from transformers_helion_kernels_hub import gguf_archs

            gguf_archs.register()
        tok = AutoTokenizer.from_pretrained(spec["repo"], gguf_file=spec["file"])
        model = AutoModelForCausalLM.from_pretrained(spec["repo"], gguf_file=spec["file"], device_map="mps")
        if mode != "dense":
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(spec["repo"], spec["file"])
            gguf_archs.pack_tied_lm_head(model, path)
            gguf_archs.apply_rope_freqs(model, path)
    else:
        from transformers_helion_kernels_hub.mlx_checkpoint import load_mlx

        if mode != "helion":
            # transformers 5.26 asks the Hub for version 1 of the MLX kernels, which has no build for
            # torch 2.15; version 2 has one (MLX's own kernels and dispatch, the version 1 API kept).
            # Helion's layers replace every MetalLinear forward, so a helionized model never calls it.
            import transformers.integrations.metal_quantization as mq
            from kernels import get_kernel

            mq._metal_kernel = get_kernel("kernels-community/mlx-quantization-metal-kernels", version=2)
        model, path = load_mlx(spec["repo"])
        tok = AutoTokenizer.from_pretrained(str(path))
    model.eval()
    load_s = time.time() - t
    helionize_s = 0.0
    if mode == "helion":
        from transformers_helion_kernels_hub import helionize

        t = time.time()
        helionize(model)
        helionize_s = time.time() - t
    print(f"[{name}/{mode}] loaded in {load_s:.0f}s (+{helionize_s:.1f}s helionize), dtype {model.dtype}, "
          f"attn {model.config._attn_implementation}, layers {getattr(model, '_helion_layers', {})}", flush=True)
    return tok, model, dict(load_s=load_s, helionize_s=helionize_s)


def _chat_ids(tok, device):
    msgs = [{"role": "user", "content": PROMPT}]
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = ids["input_ids"]
    except Exception:  # noqa: BLE001 - a tokenizer without a chat template
        ids = tok(PROMPT, return_tensors="pt")["input_ids"]
    return ids.to(device)


@torch.inference_mode()
def generate(tok, model, n_gen: int):
    ids = _chat_ids(tok, model.device)
    kw = dict(do_sample=False, pad_token_id=tok.eos_token_id)
    t = time.perf_counter()
    model.generate(ids, max_new_tokens=4, **kw)  # warm-up: kernel loads, compiles, autotunes
    sync()
    warm_s = time.perf_counter() - t
    t1s, tns, out = [], [], None
    for _ in range(2):
        t = time.perf_counter()
        model.generate(ids, max_new_tokens=1, **kw)
        sync()
        t1s.append(time.perf_counter() - t)
        t = time.perf_counter()
        out = model.generate(ids, max_new_tokens=n_gen, min_new_tokens=n_gen, **kw)
        sync()
        tns.append(time.perf_counter() - t)
    t1, tn = min(t1s), min(tns)
    gen = out[0, ids.shape[1]:].tolist()
    return dict(prompt_tokens=ids.shape[1], warmup_s=warm_s, ttft_s=t1,
                decode_ms_per_token=(tn - t1) / (n_gen - 1) * 1e3, gen_ids=gen, text=tok.decode(gen))


def _cache_of(out):
    return getattr(out, "past_key_values", None) or getattr(out, "cache", None)


@torch.inference_mode()
def verify(tok, model, prompt: int, ts: list[int], reps: int = 3):
    ids = tok(FILLER * (prompt // 20 + 40), return_tensors="pt")["input_ids"].to(model.device)
    head, rest = ids[:, :prompt], ids[:, prompt:]
    base = _cache_of(model(head, use_cache=True, logits_to_keep=1))
    t = time.perf_counter()
    for tt in ts:  # warm-up every T once (compiles, autotunes)
        model(rest[:, :tt], past_key_values=copy.deepcopy(base), use_cache=True)
    sync()
    warm_s = time.perf_counter() - t
    rows = []
    for tt in ts:
        times, logits = [], None
        for _ in range(reps):
            cache = copy.deepcopy(base)
            sync()
            t = time.perf_counter()
            logits = model(rest[:, :tt], past_key_values=cache, use_cache=True).logits
            sync()
            times.append(time.perf_counter() - t)
        rows.append(dict(t=tt, ms=min(times) * 1e3, argmax=logits[0].argmax(-1).tolist(),
                         logits_head=logits[0, :, :8].float().cpu().tolist()))
        print(f"  verify T={tt:3d}: {min(times) * 1e3:8.1f} ms", flush=True)
    return dict(prompt=prompt, warmup_s=warm_s, rows=rows)


@torch.inference_mode()
def prefill(tok, model, n: int, reps: int = 2):
    ids = tok(FILLER * (n // 20 + 2), return_tensors="pt")["input_ids"][:, :n].to(model.device)
    model(ids, use_cache=True, logits_to_keep=1)  # warm-up at this size (compiles, autotunes)
    sync()
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        model(ids, use_cache=True, logits_to_keep=1)
        sync()
        times.append(time.perf_counter() - t)
    return dict(tokens=n, seconds=min(times), tokens_per_s=n / min(times))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--mode", default="stock", choices=["stock", "helion", "dense"])
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--verify-prompt", type=int, default=1024)
    ap.add_argument("--ts", default="1,2,4,8,16")
    ap.add_argument("--prefill", default="512")
    ap.add_argument("--deep", type=int, default=0, help="also verify over a cache this deep (0: no)")
    ap.add_argument("--deep-ts", default="1,4")
    ap.add_argument("--cache", default="default", choices=["default", "inplace", "concat"],
                    help="KV cache layers: helionize's default (in place for helion), or forced either way; "
                         "HELION_HUB_KV_CACHE_DTYPE picks helionize's storage dtype for float32 models")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    tok, model, info = load(args.model, args.mode)
    from transformers import cache_utils

    from transformers_helion_kernels_hub import cache as inplace

    if args.cache == "inplace":
        inplace.install()
    elif args.cache == "concat":
        inplace.uninstall()
    info["cache"] = "in place" if cache_utils.DYNAMIC_LAYER_TYPE_MAPPING["full_attention"] is inplace.InPlaceLayer \
        else "concat"
    stored = model.__dict__.get("_helion_kv_dtype")
    info["kv_cache_dtype"] = str(stored or model.dtype).removeprefix("torch.")
    print(f"[{args.model}/{args.mode}] KV cache: {info['cache']}, {info['kv_cache_dtype']}", flush=True)
    effort = os.environ.get("HELION_HUB_AUTOTUNE_EFFORT", "none")
    res = dict(model=args.model, mode=args.mode, effort=effort, torch=torch.__version__, **info,
               layers=getattr(model, "_helion_layers", {}))
    t_all = time.time()
    if args.gen:
        g = generate(tok, model, args.gen)
        res["generate"] = g
        print(f"[{args.model}/{args.mode}] warm-up {g['warmup_s']:.1f}s, TTFT {g['ttft_s'] * 1e3:.0f} ms, decode "
              f"{g['decode_ms_per_token']:.1f} ms/token; text {g['text'][:120]!r}", flush=True)
    if args.ts:
        res["verify"] = verify(tok, model, args.verify_prompt, [int(v) for v in args.ts.split(",")])
    if args.deep:
        res["verify_deep"] = verify(tok, model, args.deep, [int(v) for v in args.deep_ts.split(",")])
    res["prefill"] = []
    for n in [int(v) for v in args.prefill.split(",") if v]:
        p = prefill(tok, model, n)
        res["prefill"].append(p)
        print(f"  prefill {n:5d}: {p['seconds'] * 1e3:8.0f} ms ({p['tokens_per_s']:7.1f} tok/s)", flush=True)
    res["measure_s"] = time.time() - t_all
    out = ROOT / "results" / f"{args.model}__{args.mode}{'__' + args.tag if args.tag else ''}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
