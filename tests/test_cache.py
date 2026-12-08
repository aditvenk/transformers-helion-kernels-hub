"""``transformers_helion_kernels_hub.cache`` is the helion-attention kernel's ``kv_cache`` module."""

from transformers_helion_kernels_hub import cache, load_kernel


def test_cache_reexports_the_kernels_kv_cache():
    kv = load_kernel("helion-attention").kv_cache
    assert cache.InPlaceLayer is kv.InPlaceLayer and cache.install is kv.install
