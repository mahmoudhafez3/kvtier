"""Deterministic random streams.

Reproducibility rule: only the raw PCG64 double stream (`Generator.random`) is used. Higher-level samplers
(`integers`, `choice`, `permutation`, `poisson`, ...) are NOT used because NumPy does not guarantee their
streams across versions. Integer draws, shuffles, exponential gaps and Zipf sampling are built on top of
`random()` here, so a trace depends only on the PCG64 bit stream and IEEE arithmetic.

Each logical component has its own named stream; the name is hashed, so adding a stream never shifts the
others and changing e.g. the tenant count cannot change the prefix pool contents.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np


class Rng:
    def __init__(self, seed: int, name: str):
        key = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little")
        self._g = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=[int(seed), key])))
        self.name = name

    def u(self) -> float:
        """Uniform double in [0, 1)."""
        return float(self._g.random())

    def u_array(self, n: int) -> np.ndarray:
        return self._g.random(int(n))

    def randint(self, lo: int, hi: int) -> int:
        """Uniform integer in [lo, hi] (inclusive)."""
        return lo + int(self.u() * (hi - lo + 1))

    def log_uniform_int(self, lo: int, hi: int) -> int:
        """Integer whose logarithm is uniform on [log lo, log hi]."""
        if lo == hi:
            return lo
        x = math.exp(math.log(lo) + self.u() * (math.log(hi) - math.log(lo)))
        return max(lo, min(hi, int(round(x))))

    def exp_gap(self, rate: float) -> float:
        return -math.log1p(-self.u()) / rate

    def shuffled(self, items) -> list:
        """Fisher-Yates shuffle returning a new list."""
        out = list(items)
        for i in range(len(out) - 1, 0, -1):
            j = int(self.u() * (i + 1))
            out[i], out[j] = out[j], out[i]
        return out


def zipf_cdf(n: int, s: float) -> np.ndarray:
    """Cumulative distribution of p(rank i) proportional to (i+1)^-s, i = 0..n-1."""
    w = np.power(np.arange(1, n + 1, dtype=np.float64), -float(s))
    c = np.cumsum(w)
    return c / c[-1]


def sample_cdf(cdf: np.ndarray, u: float) -> int:
    return min(int(np.searchsorted(cdf, u, side="right")), len(cdf) - 1)
