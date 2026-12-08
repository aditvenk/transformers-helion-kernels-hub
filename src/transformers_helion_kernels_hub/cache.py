"""The KV cache layers: the helion-attention kernel's ``kv_cache`` module (see its docstring), re-exported.
The first attribute access builds and loads that kernel."""


def __getattr__(name: str):
    from . import load_kernel

    return getattr(load_kernel("helion-attention").kv_cache, name)
