"""Runtime policy engine: admission, restore-vs-recompute, tier inference, tenant quotas (no vLLM needed)."""
from __future__ import annotations

import pytest

from kvtier.models import QWEN1_5_1_8B, QWEN2_5_1_5B
from kvtier.runtime.engine import EngineConfig, PolicyEngine

B25, B15 = QWEN2_5_1_5B.kv_bytes_per_token, QWEN1_5_1_8B.kv_bytes_per_token


def cfg(b=B25, host_tokens=20_000, disk_bw=1.1e9, **kw):
    return EngineConfig(kv_bytes_per_token=b, prefill_t0=0.02, prefill_a=1.0e-4, prefill_c=2.0e-8, host_bw=10.9e9,
                        host_lat=0.002, host_capacity_tokens=host_tokens, disk_bw=disk_bw, disk_lat=0.01, tau_s=100,
                        prior_rate=0.0, **kw)


def toks(i, n):
    return [i * 1_000_003 % 150_000 + 1000 + k for k in range(n)]


def test_hot_prefix_stored_and_cold_scan_refused_under_pressure():
    e = PolicyEngine(cfg(host_tokens=8_000))
    hot = toks(1, 4000)
    for t in range(10):
        assert e.on_request(hot, 0, float(t)) in (True,)
    for i in range(2, 40):                                 # one-shot long scan, never repeated
        e.on_request(toks(i, 4000), 1, 20.0 + i)
    assert e.key(hot) in e.shadow                          # the hot prefix survives the scan (LRU would have lost it)


def test_short_prefix_not_stored_when_restore_cannot_pay():
    e = PolicyEngine(cfg())
    e.c.host_lat = 0.0
    e2 = PolicyEngine(EngineConfig(**{**cfg().__dict__, "host_bw": 0.1e9, "host_lat": 0.05}))   # very slow host tier
    assert not e2.on_request(toks(5, 200), 0, 0.0)          # 200 tokens: recompute (~0.04 s) beats 0.05 s latency


def test_restore_declined_when_recompute_is_faster_and_accepted_when_not():
    e = PolicyEngine(cfg(b=B15, disk_bw=0.2e9))              # slow disk, large KV
    k = toks(7, 3000)
    assert e.on_request(k, 0, 0.0)
    e.shadow.remove(e.key(k))                                # pretend it fell out of the host tier -> disk
    assert not e.should_restore(k, 0, 3000)                  # 3000 x 192 KiB over 0.2 GB/s = 2.9 s > recompute
    e2 = PolicyEngine(cfg())
    k2 = toks(8, 3000)
    e2.on_request(k2, 0, 0.0)
    assert e2.should_restore(k2, 0, 3000)                    # host tier: 86 MB at 10.9 GB/s << recompute


def test_tier_inference_follows_host_lru_residency():
    e = PolicyEngine(cfg(host_tokens=5_000, admission=False))
    a, b = toks(1, 4000), toks(2, 4000)
    e.on_request(a, 0, 0.0)
    assert e.tier_for(e.key(a)).name == "host"
    e.on_request(b, 0, 1.0)                                  # a evicted from the host LRU (capacity 5000)
    assert e.tier_for(e.key(a)).name == "disk"
    assert e.tier_for(e.key(b)).name == "host"


def test_tenant_quota_blocks_flooding_tenant_but_not_others():
    e = PolicyEngine(cfg(host_tokens=10_000, quota_fraction=0.5))
    for i in range(1, 30):
        e.policy.observe(e.key(toks(i, 2000)), 0.0)          # equal evidence for every prefix
    for i in range(1, 6):
        assert e.on_request(toks(i, 2000), 0, float(i))        # free space is usable by anyone (work-conserving)
    assert e.tenant_tokens[0] == 10_000
    assert not e.on_request(toks(50, 2000), 0, 10.0)          # over its share and full: may not evict others
    for _ in range(3):
        e.policy.observe(e.key(toks(100, 2000)), 19.0)         # tenant 1's prefix has more reuse evidence than the victims
    assert e.on_request(toks(100, 2000), 1, 20.0)             # under its share: may evict by value


def test_decisions_disabled_flags_reproduce_baseline_behaviour():
    e = PolicyEngine(cfg(admission=False, restore_decision=False))
    assert e.on_request(toks(1, 100), 0, 0.0) is True
    assert e.should_restore(toks(1, 100), 0, 100) is True


def test_expected_value_admission_uses_measured_overhead_and_online_reuse():
    c = {**cfg().__dict__, "overhead_s_per_token": 6e-5}
    e = PolicyEngine(EngineConfig(**c))
    assert e.on_request(list(range(300)), 0, 0.0) is False            # p_reuse~0.33 x ~47 ms gain < 18 ms overhead
    assert e.on_request(list(range(20_000, 30_000)), 0, 1.0) is True  # seconds of prefill: worth caching
    # a workload that repeats keys raises p_reuse, and then the same short prefix becomes worth storing
    e2 = PolicyEngine(EngineConfig(**c))
    for k in range(40):
        e2.on_request(list(range(50_000, 50_300)), 0, float(k))
    assert e2.p_reuse() > 0.9
    assert e2.on_request(list(range(60_000, 60_300)), 0, 41.0) is True


def test_lookup_bypass_only_for_keys_never_stored():
    e = PolicyEngine(cfg(lookup_bypass=True))
    p = toks(7, 3000)
    assert not e.may_hit(p)                                 # first sight: nothing can be in LMCache
    assert e.on_request(p, 0, 0.0)                          # admitted and stored
    assert e.may_hit(p)                                     # from now on a lookup can hit
    q = toks(8, 3000)
    assert not e.may_hit(q)
    off = PolicyEngine(cfg(lookup_bypass=False))
    assert off.may_hit(q)                                   # disabled: always look up


def test_link_aware_restore_waits_for_queued_restores():
    # 8k tokens of Qwen2.5 KV = 235 MB; at 0.5 GB/s the disk restore is ~0.47 s against ~3 s recompute: pays on an idle link
    e = PolicyEngine(cfg(disk_bw=0.5e9, host_tokens=1000, link_aware=True))
    p = toks(3, 8000)
    e.on_request(p, 0, 0.0)
    assert e.should_restore(p, 0, 8000, now=0.0)
    waits = [e.should_restore(p, 0, 8000, now=0.0) for _ in range(12)]   # 12 more at the same instant pile up on the link
    assert waits[0] and not waits[-1]                        # the queue eventually makes recompute the better choice
    e2 = PolicyEngine(cfg(disk_bw=0.5e9, host_tokens=1000, link_aware=False))
    e2.on_request(p, 0, 0.0)
    assert all(e2.should_restore(p, 0, 8000, now=0.0) for _ in range(13))  # blind to the queue


def test_admission_against_host_plus_disk():
    """A prefix larger than the host tier is refused by host-only admission but admitted when the disk counts."""
    base = dict(kv_bytes_per_token=196608.0, prefill_t0=0.01, prefill_a=4e-5, prefill_c=4e-8, host_bw=10.9e9, host_lat=0.002,
                host_capacity_tokens=5000, disk_bw=2e9, disk_lat=0.005)
    toks = list(range(8000))
    assert not PolicyEngine(EngineConfig(**base)).on_request(toks, 0, 0.0)
    assert PolicyEngine(EngineConfig(**base, disk_capacity_tokens=300000)).on_request(toks, 0, 0.0)
