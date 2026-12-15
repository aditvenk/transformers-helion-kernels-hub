"""Configs and runtime autotuning for the Helion kernels of one kernel repository.

A call site asks :func:`compiled` for a compiled kernel under a key that names the kernel and
the shape it was specialized for (``"q4s_mm|8|5120|17408"``).  The kernel comes from, in order:

1. the kernels already compiled in this process;
2. a config for the key in this device's tables: the user's cache first
   (``$HELION_HUB_CACHE/<repo>/<device>.json``, which runtime autotuning writes), then the
   table shipped with the kernel (``configs/<device>.json`` beside this file);
3. Helion's autotuner, run on the call's own arguments (or on the arguments the call site gives
   to tune on: synthetic ones of a representative size), when ``HELION_HUB_AUTOTUNE_EFFORT`` is
   ``quick`` or ``full`` and the call site allows it (kernels that update a tensor in place
   are not tuned on live arguments), its search seeded with the call site's default configs;
   the pick goes to the user's cache;
4. the call site's default configs, the first that compiles.

Environment:

- ``HELION_HUB_AUTOTUNE_EFFORT``: ``none`` (default), ``quick`` or ``full``.
- ``HELION_HUB_AUTOTUNE_BUDGET_SECONDS``: wall-clock budget of one autotune (default: none).
- ``HELION_HUB_CACHE``: where tuned configs are kept (default ``~/.cache/helion-hub``).
- ``HELION_HUB_SHIPPED_CONFIGS``: ``0`` ignores the shipped tables (with an empty cache: what a model
  whose shapes are in no table gets).
- ``HELION_HUB_LOG``: ``1`` prints each autotune and its time to stderr.

This file is shared by every kernel of transformers-helion-kernels-hub (``common/_runtime.py``,
copied into each kernel by ``scripts/sync_common.py``).
"""

from __future__ import annotations

import functools
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

EFFORTS = ("none", "quick", "full")
_lock = threading.Lock()


def effort() -> str:
    value = os.environ.get("HELION_HUB_AUTOTUNE_EFFORT", "none").strip().lower() or "none"
    if value not in EFFORTS:
        raise ValueError(f"HELION_HUB_AUTOTUNE_EFFORT={value!r}: expected one of {EFFORTS}")
    return value


@functools.lru_cache(maxsize=1)
def device_name() -> str:
    """This machine's accelerator as a file name: ``apple-m4-max`` on an M4 Max Mac."""
    name = ""
    if sys.platform == "darwin":
        try:
            name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, check=False).stdout.strip()
        except OSError:
            name = ""
    if not name:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name()
    name = name or platform.machine()
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def cache_root() -> Path:
    return Path(os.environ.get("HELION_HUB_CACHE") or Path.home() / ".cache" / "helion-hub").expanduser()


def _log(message: str) -> None:
    if os.environ.get("HELION_HUB_LOG", "0") == "1":
        print(f"[helion-hub] {message}", file=sys.stderr, flush=True)


class ConfigTables:
    """The configs of one kernel repository on this device: the user's cache over the shipped
    table.  Keys are ``"<kernel>|<shape key>"``; values are ``helion.Config`` dicts."""

    def __init__(self, repo: str, package_dir: Path) -> None:
        self.repo = repo
        self.shipped_path = package_dir / "configs" / f"{device_name()}.json"
        self.cache_path = cache_root() / repo / f"{device_name()}.json"
        self._shipped: dict | None = None
        self._cache: dict | None = None

    @staticmethod
    def _read(path: Path) -> dict:
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return {}

    def shipped(self) -> dict:
        if self._shipped is None:
            off = os.environ.get("HELION_HUB_SHIPPED_CONFIGS", "1").strip() == "0"
            self._shipped = {} if off else self._read(self.shipped_path)
        return self._shipped

    def cache(self) -> dict:
        if self._cache is None:
            self._cache = self._read(self.cache_path)
        return self._cache

    def get(self, key: str) -> dict | None:
        return self.cache().get(key) or self.shipped().get(key)

    def put(self, key: str, config: dict) -> None:
        with _lock:
            fresh = self._read(self.cache_path)
            fresh[key] = config
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(fresh, indent=1, sort_keys=True))
            tmp.replace(self.cache_path)
            self._cache = fresh


def _normalized(bound, seed: object, name: str = "") -> object:
    """``seed`` as the compiler normalizes it for ``bound``: the options it leaves out get the
    values the compiled kernel would run with, among them those whose default depends on the
    others (num_warps under a fragment row split is 1).  The search transfers a seed into its
    own coordinates from the options the seed names, filling the rest with the search's
    defaults, and times what that decodes to: a shared-tile seed without num_warps took the
    search's 4, under which a row split and shared fragments are no options, and was timed
    without them (a config that does not compile).  A seed the spec refuses stays as given, which
    ``HELION_HUB_LOG`` reports with the error."""
    import helion

    cfg = dict(seed.config if isinstance(seed, helion.Config) else seed)
    try:
        bound.config_spec.normalize(cfg)
    except Exception as error:  # noqa: BLE001 - the search reports a seed it cannot transfer
        _log(f"seed {cfg} of {name}: not normalized ({type(error).__name__}: {error}); passed as given")
        return seed
    return helion.Config(**cfg)


def autotune(kernel, args: Sequence[object], level: str, seeds: Sequence[object] = ()) -> dict:
    """Helion's autotuner on ``args`` at effort ``level``, its initial population seeded with
    ``seeds`` (the call site's default configs: tiles its author knows serve the kernel, which a
    search stepping one key at a time from its own seeds may not reach), each normalized for the
    kernel first (``_normalized``); returns the best config as a dict."""
    settings = kernel.settings
    saved = (settings.autotune_effort, settings.autotune_budget_seconds, settings.autotune_seed_configs)
    budget = os.environ.get("HELION_HUB_AUTOTUNE_BUDGET_SECONDS")
    try:
        settings.autotune_effort = level
        if budget:
            settings.autotune_budget_seconds = int(budget)
        bound = kernel.bind(tuple(args))
        if seeds:
            settings.autotune_seed_configs = [_normalized(bound, s, kernel.name) for s in seeds]
        start = time.time()
        config = bound.autotune(tuple(args), force=True)
        _log(f"autotuned {kernel.name} at {level} in {time.time() - start:.1f}s: {dict(config)}")
        return dict(config)
    finally:
        settings.autotune_effort, settings.autotune_budget_seconds, settings.autotune_seed_configs = saved


def _static_spec(kernel, args: Sequence[object]) -> tuple | None:
    """A static-shape kernel's compiled code is specific to every argument's shape and dtype:
    those join the in-process key (a dynamic kernel's call site passes what it specializes on
    as ``memo``)."""
    import torch

    if not getattr(kernel.settings, "static_shapes", False):
        return None
    return tuple((tuple(a.shape), a.dtype) if isinstance(a, torch.Tensor) else type(a).__name__ for a in args)


class Compiler:
    """Compiled kernels of one repository, keyed by the call site's key."""

    def __init__(self, tables: ConfigTables) -> None:
        self.tables = tables
        self._compiled: dict = {}

    def compiled(
        self,
        kernel,
        args: Sequence[object],
        key: str,
        defaults: Sequence[object] | Callable[[], Sequence[object]],
        *,
        tunable: bool = True,
        memo: object = None,
        derive: Callable[[dict], Sequence[object]] | None = None,
        tune_args: Callable[[], Sequence[object]] | None = None,
    ):
        """The compiled kernel for ``key`` (see the module docstring), or ``None`` when no
        config compiles.  ``memo`` keys the in-process cache when the compiled code depends on
        more than ``key`` (a dynamic kernel's specialization).  ``derive`` maps a table config
        to the configs to try (a two-root kernel derives its configs from one root's).
        ``tune_args`` builds the arguments an autotune runs on instead of ``args`` (called only
        when it tunes); the pick is compiled for ``args``."""
        import helion

        memo_key = (kernel, key, memo, _static_spec(kernel, args))
        fn = self._compiled.get(memo_key)
        if fn is not None:
            return fn
        bound = kernel.bind(tuple(args))
        candidates: list[object] = []
        stored = self.tables.get(key)
        if stored is not None:
            candidates.extend(derive(stored) if derive else [stored])
        level = effort()
        fallback = list(defaults() if callable(defaults) else defaults)
        if stored is None and tunable and level != "none" and derive is None:
            try:
                tuned = autotune(kernel, tune_args() if tune_args else args, level, seeds=fallback)
                self.tables.put(key, tuned)
                candidates.append(tuned)
            except Exception as error:  # noqa: BLE001 - fall back to the defaults
                _log(f"autotune of {kernel.name} ({key}) failed: {type(error).__name__}: {error}")
        candidates.extend(fallback)
        fn = None
        for config in candidates:
            try:
                fn = bound.compile_config(config if isinstance(config, helion.Config) else helion.Config(**config))
                break
            except Exception as error:  # noqa: BLE001 - the next candidate
                _log(f"{kernel.name} ({key}): config {config} failed: {type(error).__name__}")
        self._compiled[memo_key] = fn if fn is not None else False
        return fn

    def tune_pair_base(self, kernel, args: Sequence[object], key: str,
                       seeds: Sequence[object] = ()) -> dict | None:
        """A one-root kernel's config for ``key``, tuned on ``args`` (``seeds`` its search's
        seeds) if allowed and absent: the base a two-root kernel derives its configs from."""
        stored = self.tables.get(key)
        level = effort()
        if stored is None and level != "none":
            try:
                stored = autotune(kernel, args, level, seeds=seeds)
                self.tables.put(key, stored)
            except Exception as error:  # noqa: BLE001
                _log(f"autotune of {kernel.name} ({key}) failed: {type(error).__name__}: {error}")
        return stored
