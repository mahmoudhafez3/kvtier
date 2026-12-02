"""Cache policies behind one interface.

ValuePolicy (the proposed policy):  value = rate_hat x gain / bytes
    rate_hat : EWMA reuse rate of the prefix (estimator.py)
    gain     : critical-path seconds saved per hit = max(0, T_recompute(P) - T_restore(tier, bytes))
    bytes    : KV bytes the prefix occupies in that tier
It answers three questions with one number: is a restore worth doing (`should_restore`: gain > 0), is a prefix
worth admitting to a tier (gain > 0 and value above what it would evict), and what to evict (lowest value).

LRUPolicy is the baseline: always restore, always admit, evict the least recently used.
"""
from __future__ import annotations

from typing import Protocol

from .costmodel import PrefillModel, Tier, gain_seconds
from .estimator import RateEstimator


class Policy(Protocol):
    name: str
    def observe(self, key, now: float) -> None: ...
    def value(self, key, length: int, tier: Tier, now: float) -> float: ...
    def should_restore(self, length: int, tier: Tier) -> bool: ...
    def admits(self, length: int, tier: Tier) -> bool: ...


class ValuePolicy:
    name = "value"

    def __init__(self, prefill: PrefillModel, kv_bytes_per_token: float, tau_s: float = 120.0,
                 prior_rate: float = 1e-3, max_entries: int = 200_000):
        self.prefill, self.b = prefill, float(kv_bytes_per_token)
        self.est = RateEstimator(tau_s, prior_rate, max_entries)

    def observe(self, key, now: float) -> None:
        self.est.update(key, now)

    def gain(self, length: int, tier: Tier) -> float:
        return gain_seconds(self.prefill, tier, length, self.b)

    def value(self, key, length: int, tier: Tier, now: float) -> float:
        return self.est.rate(key, now) * self.gain(length, tier) / (length * self.b)

    def should_restore(self, length: int, tier: Tier) -> bool:
        return self.gain(length, tier) > 0.0

    def admits(self, length: int, tier: Tier) -> bool:
        return self.gain(length, tier) > 0.0


class LRUPolicy:
    name = "lru"

    def __init__(self):
        self._last: dict = {}

    def observe(self, key, now: float) -> None:
        self._last[key] = now

    def value(self, key, length: int, tier: Tier, now: float) -> float:
        return self._last.get(key, now)  # most recent use = most valuable

    def should_restore(self, length: int, tier: Tier) -> bool:
        return True

    def admits(self, length: int, tier: Tier) -> bool:
        return True
