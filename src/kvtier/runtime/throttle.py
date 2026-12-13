"""Opt-in bandwidth limit for a storage tier, to evaluate policies under slower tiers than the hardware provides.

KVTIER_DISK_GBPS=<x> limits LMCache's local-disk reads to a shared link of x GB/s (token bucket: concurrent reads queue behind
each other, as they would on a real shared link). Installed by src/sitecustomize.py in every Python process that has src/ on
PYTHONPATH (including vLLM's engine-core subprocess), so baselines and our policy are throttled identically.
Only reads are limited (writes happen off the critical path).
KVTIER_READ_LOG=<file> appends the size of every disk-tier read, for per-tier byte counts. Neither set => nothing is patched.
"""
from __future__ import annotations

import importlib
import importlib.abc
import sys
import threading
import time


class _Bucket:
    def __init__(self, bytes_per_s: float):
        self.rate, self.lock, self.free_at = float(bytes_per_s), threading.Lock(), 0.0

    def wait(self, nbytes: int, started: float) -> None:
        with self.lock:
            start = max(time.perf_counter(), self.free_at)
            self.free_at = start + nbytes / self.rate
            until = self.free_at
        delay = until - time.perf_counter()
        if delay > 0:
            time.sleep(delay)


def _nbytes(buf) -> int:
    for attr in ("nbytes", "__len__"):
        v = getattr(buf, attr, None)
        if v is not None:
            return int(v() if callable(v) else v)
    return 0


def wrap_method(module, cls_name: str, method: str, bytes_per_s: float, buf_arg: int = 1, log_path: str = "") -> None:
    """Replace cls.method(self, *args) by a version that finishes no earlier than the shared link allows.
    `buf_arg` is the index (after self) of the argument holding the destination buffer whose size is the transfer size."""
    cls = getattr(module, cls_name)
    orig = getattr(cls, method)
    bucket = _Bucket(bytes_per_s) if bytes_per_s else None

    def throttled(self, *args, **kw):
        t0 = time.perf_counter()
        out = orig(self, *args, **kw)
        n = _nbytes(args[buf_arg])
        if bucket:
            bucket.wait(n, t0)
        if log_path:
            with open(log_path, "a") as f:
                print(n, file=f)
        return out
    throttled.__wrapped__ = orig
    setattr(cls, method, throttled)


class _PostImport(importlib.abc.MetaPathFinder):
    def __init__(self, name, action):
        self.name, self.action, self.busy = name, action, False

    def find_spec(self, fullname, path, target=None):
        if fullname != self.name or self.busy:
            return None
        self.busy = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self.busy = False
        if spec is None or spec.loader is None:
            return None
        loader, action = spec.loader, self.action
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            action(module)
        loader.exec_module = exec_module
        return spec


def install_disk_throttle(gbps: float, log_path: str = "") -> None:
    name = "lmcache.v1.storage_backend.local_disk_backend"
    sys.meta_path.insert(0, _PostImport(name, lambda m: wrap_method(m, "LocalDiskBackend", "read_file", gbps * 1e9, buf_arg=1, log_path=log_path)))
