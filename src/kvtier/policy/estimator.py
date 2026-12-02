"""Online reuse-rate estimator: an exponentially decayed event counter (an EWMA of the arrival rate).

    rate(t) = sum_i exp(-(t - t_i) / tau) / tau

For a Poisson stream of rate lambda this has expectation lambda (after a warm-up of a few tau), and it forgets
old popularity with time constant tau. Memory is bounded: when `max_entries` is exceeded the least recently
updated key is dropped and falls back to `prior_rate`. Keys are updated on every access, hit or miss, so a
prefix that was never admitted still accumulates evidence.
"""
from __future__ import annotations

import math
from collections import OrderedDict


class RateEstimator:
    def __init__(self, tau_s: float = 120.0, prior_rate: float = 1e-3, max_entries: int = 200_000):
        if tau_s <= 0 or prior_rate < 0 or max_entries <= 0:
            raise ValueError("tau_s > 0, prior_rate >= 0, max_entries > 0 required")
        self.tau, self.prior, self.max_entries = tau_s, prior_rate, max_entries
        self._s: "OrderedDict[object, tuple[float, float]]" = OrderedDict()  # key -> (decayed value, last time)

    def update(self, key, now: float) -> None:
        v, last = self._s.get(key, (self.prior, now))
        self._s[key] = (v * math.exp(-max(0.0, now - last) / self.tau) + 1.0 / self.tau, now)
        self._s.move_to_end(key)
        if len(self._s) > self.max_entries:
            self._s.popitem(last=False)

    def rate(self, key, now: float) -> float:
        item = self._s.get(key)
        if item is None:
            return self.prior
        v, last = item
        return v * math.exp(-max(0.0, now - last) / self.tau)

    def __len__(self) -> int:
        return len(self._s)

    def approx_bytes(self) -> int:
        """Rough metadata footprint (dict entry + tuple + two floats + key), for the overhead measurements."""
        return len(self._s) * 200
