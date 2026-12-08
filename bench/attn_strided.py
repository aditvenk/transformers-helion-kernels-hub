"""Does an attention op read the in-place cache's views (a buffer's first S slots: strided over heads) in
place?  Times the Hub's ggml-attn (stock transformers' attention on GGUF models) on such a view and on a
contiguous copy, and the copy itself: a view that costs the copy more is being copied.

  python bench/attn_strided.py
"""

import time

import torch
from kernels import get_kernel


def per_call(fn, n=64):
    fn()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


def main() -> None:
    g = get_kernel("ggml-org/ggml-attn", version=1)
    torch.manual_seed(0)
    for s, cap in ((1024, 1280), (4096, 4352)):
        q = torch.randn(1, 32, 1, 128, device="mps")
        kb = torch.randn(1, 8, cap, 128, device="mps")
        vb = torch.randn_like(kb)
        k, v = kb[:, :, :s], vb[:, :, :s]
        kc, vc = k.contiguous(), v.contiguous()
        assert torch.equal(g.flash_attn(q, kc, vc, None, 0.088), g.flash_attn(q, k, v, None, 0.088))
        cont = min(per_call(lambda: g.flash_attn(q, kc, vc, None, 0.088)) for _ in range(2))
        view = min(per_call(lambda: g.flash_attn(q, k, v, None, 0.088)) for _ in range(2))
        copy = min(per_call(lambda: (k.contiguous(), v.contiguous())) for _ in range(2))
        print(f"ggml-attn, {s} cached tokens: contiguous {cont:.1f} us, view {view:.1f} us, "
              f"copying the view {copy:.1f} us")


if __name__ == "__main__":
    main()
