"""Cost model: prefill time, restore time per tier, and the tier roofline.

Roofline view (Lecture 22, P = min(P_max, I x b_S)). Restoring a cached prefix replaces the FLOPs of prefilling
it with a byte transfer. Taking "work" = prefill FLOPs saved and "traffic" = KV bytes restored, the arithmetic
intensity of a restore is

    I(P) = [ 2 N P + 2 L d_attn P^2 ] / (P b)  =  (2 N + 2 L d_attn P) / b         [FLOP per KV byte]

(N = non-embedding parameters, L layers, d_attn = heads x head_dim, b = KV bytes per token). A tier with
sustained bandwidth BW and an achieved prefill rate P_pre has ridge point  R = P_pre / BW  [FLOP/byte]. A restore
pays off in bandwidth terms when I(P) > R; with a fixed per-restore latency alpha the exact criterion is
T_restore = alpha + P b / BW  <  T_recompute(P), which `breakeven_tokens` solves. Everything here is arithmetic on
MEASURED inputs (prefill timings, tier bandwidths); nothing is a datasheet value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..models import ModelFacts


@dataclass(frozen=True)
class Tier:
    name: str
    bandwidth_Bps: float          # sustained, measured; math.inf for tiers that need no transfer (GPU HBM)
    latency_s: float = 0.0        # fixed cost per restore (open/seek/queue/launch), measured
    capacity_bytes: float = math.inf

    def restore_time(self, nbytes: float) -> float:
        if math.isinf(self.bandwidth_Bps):
            return self.latency_s
        return self.latency_s + nbytes / self.bandwidth_Bps


@dataclass(frozen=True)
class PrefillModel:
    """T_prefill(P) = t0 + a P + c P^2 seconds, fitted to measured prefill timings."""
    t0: float
    a: float
    c: float = 0.0

    def time(self, tokens: float) -> float:
        return self.t0 + self.a * tokens + self.c * tokens * tokens

    @staticmethod
    def fit(tokens, seconds) -> "PrefillModel":
        p = np.asarray(tokens, dtype=float)
        A = np.stack([np.ones_like(p), p, p * p], axis=1)
        t0, a, c = np.linalg.lstsq(A, np.asarray(seconds, dtype=float), rcond=None)[0]
        return PrefillModel(float(t0), float(a), float(c))


@dataclass(frozen=True)
class Roofline:
    """Analytical FLOP and byte counts for one model (FP16 KV)."""
    facts: ModelFacts

    @property
    def dense_flops_per_token(self) -> float:
        return 2.0 * self.facts.nonembedding_params

    @property
    def attn_flops_coeff(self) -> float:
        """Prefill attention FLOPs = coeff x P^2 (QK^T and AV, causal: 4 L d t summed over t < P)."""
        return 2.0 * self.facts.layers * self.facts.attn_dim

    def prefill_flops(self, tokens: float) -> float:
        return self.dense_flops_per_token * tokens + self.attn_flops_coeff * tokens * tokens

    def kv_bytes(self, tokens: float) -> float:
        return tokens * self.facts.kv_bytes_per_token

    def intensity(self, tokens: float) -> float:
        """FLOP saved per KV byte restored for a prefix of `tokens` tokens."""
        return self.prefill_flops(tokens) / self.kv_bytes(tokens)

    @staticmethod
    def ridge(prefill_flops_per_s: float, tier: Tier) -> float:
        return 0.0 if math.isinf(tier.bandwidth_Bps) else prefill_flops_per_s / tier.bandwidth_Bps

    def pays_in_bandwidth(self, tokens: float, prefill_flops_per_s: float, tier: Tier) -> bool:
        """Latency-free roofline test: I(P) > ridge."""
        return self.intensity(tokens) > self.ridge(prefill_flops_per_s, tier)


def gain_seconds(prefill: PrefillModel, tier: Tier, tokens: float, kv_bytes_per_token: float) -> float:
    """Critical-path seconds saved by restoring `tokens` from `tier` instead of recomputing; never negative."""
    return max(0.0, prefill.time(tokens) - tier.restore_time(tokens * kv_bytes_per_token))


def breakeven_tokens(prefill: PrefillModel, tier: Tier, kv_bytes_per_token: float,
                     max_tokens: float = 1e7) -> float:
    """Smallest prefix length at which restoring beats recomputing; math.inf if it never does.

    T_re(P) - T_rs(P) is a quadratic in P, so we scan for its first positive crossing on a log grid and refine.
    """
    def f(p: float) -> float:
        return prefill.time(p) - tier.restore_time(p * kv_bytes_per_token)
    grid = np.logspace(0, math.log10(max_tokens), 4000)
    for lo, hi in zip(grid[:-1], grid[1:]):
        if f(hi) > 0 >= f(lo):
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
            return float(hi)
    return 1.0 if f(1.0) > 0 else math.inf
