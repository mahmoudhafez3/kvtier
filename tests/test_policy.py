"""Cost model, estimator, policies and tier capacity manager."""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

from kvtier.models import QWEN1_5_1_8B, QWEN2_5_1_5B
from kvtier.policy.costmodel import PrefillModel, Roofline, Tier, breakeven_tokens, gain_seconds
from kvtier.policy.estimator import RateEstimator
from kvtier.policy.policy import LRUPolicy, ValuePolicy
from kvtier.policy.tiercache import CacheTier

B25, B15 = QWEN2_5_1_5B.kv_bytes_per_token, QWEN1_5_1_8B.kv_bytes_per_token


# ---- roofline arithmetic (hand-checkable) -----------------------------------------------------
def test_nonembedding_params_match_model_cards():
    assert abs(QWEN2_5_1_5B.nonembedding_params / 1e9 - 1.31) < 0.01
    assert abs(QWEN1_5_1_8B.nonembedding_params / 1e9 - 1.214) < 0.01


def test_intensity_formula():
    r = Roofline(QWEN2_5_1_5B)
    assert abs(r.dense_flops_per_token / B25 - 91_380) < 300          # 2N / b
    assert abs(r.attn_flops_coeff / B25 - 3.0) < 1e-9                  # 2 L d_attn / b = 3.0 FLOP/B per token
    assert abs(r.intensity(8192) - (r.dense_flops_per_token / B25 + 3.0 * 8192)) < 1e-6
    r2 = Roofline(QWEN1_5_1_8B)
    assert abs(r2.attn_flops_coeff / B15 - 0.5) < 1e-9


def test_ridge_and_bandwidth_test_for_slow_disk():
    disk = Tier("disk", 0.73e9)
    ridge = Roofline.ridge(50e12, disk)
    assert abs(ridge - 50e12 / 0.73e9) < 1e-6
    assert Roofline(QWEN2_5_1_5B).pays_in_bandwidth(1024, 50e12, disk)          # 93k > 68.5k, narrowly
    assert not Roofline(QWEN1_5_1_8B).pays_in_bandwidth(32768, 50e12, disk)     # large-KV model never pays


def test_breakeven_matches_closed_form():
    pm = PrefillModel(t0=0.0, a=1 / 19_000)
    t = Tier("t", 1e9, latency_s=0.005)
    expect = 0.005 / (1 / 19_000 - B25 / 1e9)       # P > alpha / (a - b/BW)
    assert abs(breakeven_tokens(pm, t, B25) - expect) / expect < 0.01


def test_breakeven_infinite_when_transfer_slower_than_compute():
    pm = PrefillModel(0.0, 1 / 19_000)
    assert math.isinf(breakeven_tokens(pm, Tier("slow", 0.2e9), B15))


def test_prefill_fit_recovers_quadratic():
    P = np.array([128, 512, 1024, 2048, 4096, 8192, 16384], dtype=float)
    t = 0.004 + 5e-5 * P + 2e-9 * P * P
    m = PrefillModel.fit(P, t)
    assert abs(m.a - 5e-5) < 1e-7 and abs(m.c - 2e-9) < 1e-11 and abs(m.t0 - 0.004) < 1e-4


def test_gain_never_negative():
    pm = PrefillModel(0.0, 1 / 19_000)
    assert gain_seconds(pm, Tier("slow", 0.1e9), 1000, B15) == 0.0
    assert gain_seconds(pm, Tier("hbm", math.inf), 1000, B25) == pytest.approx(pm.time(1000))


# ---- estimator ---------------------------------------------------------------------------------
def test_estimator_tracks_poisson_rate_and_forgets():
    est, rng, t = RateEstimator(tau_s=100, prior_rate=0.0), random.Random(1), 0.0
    samples = []
    while t < 4000:
        t += rng.expovariate(0.5)
        est.update("k", t)
        if t > 500:
            samples.append(est.rate("k", t))
    assert abs(np.mean(samples) - 0.5) < 0.05
    assert est.rate("k", t + 2000) < 1e-6          # decays after silence


def test_estimator_memory_is_bounded():
    est = RateEstimator(max_entries=100)
    for i in range(1000):
        est.update(i, float(i))
    assert len(est) == 100 and est.rate(0, 1000.0) == est.prior


# ---- policies ----------------------------------------------------------------------------------
def make_value_policy(prior=1e-3):
    return ValuePolicy(PrefillModel(0.0, 1 / 19_000), B25, tau_s=100, prior_rate=prior)


def test_value_increases_with_rate_and_amortises_latency():
    p, tier = make_value_policy(), Tier("disk", 1e9, latency_s=0.005)
    for _ in range(5):
        p.observe("hot", 10.0)
    p.observe("cold", 10.0)
    assert p.value("hot", 2000, tier, 10.0) > p.value("cold", 2000, tier, 10.0)
    v_short, v_long = p.value("hot", 300, tier, 10.0), p.value("hot", 8000, tier, 10.0)
    assert v_long > v_short                      # the fixed restore latency is amortised over more bytes


def test_value_policy_declines_restore_when_recompute_is_faster():
    p = make_value_policy()
    slow = Tier("slow", 0.2e9, latency_s=0.01)
    assert not p.should_restore(256, slow) and p.value("x", 256, slow, 0.0) == 0.0
    assert p.should_restore(8000, Tier("ram", 12e9, latency_s=0.0005))


def test_lru_policy_always_restores():
    assert LRUPolicy().should_restore(1, Tier("slow", 1.0))


# ---- tier capacity manager -----------------------------------------------------------------------
def test_capacity_never_exceeded_for_either_policy():
    rng = random.Random(3)
    for policy in (LRUPolicy(), make_value_policy()):
        tier = Tier("ram", 12e9, 0.0005, capacity_bytes=50_000 * B25)
        c = CacheTier(tier, policy, B25)
        for step in range(3000):
            key, length = rng.randrange(200), rng.choice([128, 512, 2048, 8000])
            policy.observe(key, float(step))
            c.offer(key, length, float(step))
            assert c.used <= tier.capacity_bytes + 1e-6
            assert abs(c.used - sum(e.nbytes for e in c.entries.values())) < 1e-3


def test_lru_evicts_oldest():
    pol = LRUPolicy()
    c = CacheTier(Tier("t", math.inf, capacity_bytes=3 * 1000 * B25), pol, B25)
    for i, k in enumerate("abc"):
        pol.observe(k, float(i))
        assert c.offer(k, 1000, float(i))[0]
    pol.observe("a", 3.0)                              # a becomes most recent; b is now oldest
    pol.observe("d", 4.0)
    ok, ev = c.offer("d", 1000, 4.0)
    assert ok and ev == ["b"]


def test_value_policy_keeps_valuable_prefix_and_refuses_cheap_newcomer():
    pol = make_value_policy(prior=0.0)
    tier = Tier("ram", 12e9, 0.0005, capacity_bytes=2 * 8000 * B25)
    c = CacheTier(tier, pol, B25)
    for t in range(20):                                 # two hot prefixes
        pol.observe("hot1", float(t)); pol.observe("hot2", float(t))
    assert c.offer("hot1", 8000, 20.0)[0] and c.offer("hot2", 8000, 20.0)[0]
    pol.observe("once", 20.0)
    ok, ev = c.offer("once", 8000, 20.0)                # seen once: must not displace the hot ones
    assert not ok and ev == [] and "hot1" in c and "hot2" in c


def test_value_policy_refuses_prefix_that_cannot_pay_off():
    pol = make_value_policy()
    c = CacheTier(Tier("slow", 0.2e9, 0.01, capacity_bytes=1e12), pol, B25)
    pol.observe("short", 0.0)
    assert c.offer("short", 128, 0.0) == (False, [])
