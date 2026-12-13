"""Policy decisions for the runtime connector (pure Python, no vLLM import, unit-testable).

Two decisions per request, both from the same value function  value = rate_hat x gain / bytes:
  * on_request  -> store? (admission). The prefix is stored only if it would be admitted by a shadow of the host tier that
                   evicts by value; a prefix whose restore cannot beat recompute, or that is less valuable than everything
                   it would displace, is not stored (LMCache's own LRU then holds only prefixes that pay).
  * should_restore -> restore or recompute? When LMCache reports a hit, the restore time of the hit tokens (tier inferred
                   from a shadow LRU of what the host tier still holds) is compared with the prefill time of the same tokens;
                   a restore that does not win is declined and the engine recomputes.
Optional per-tenant soft quotas on the host-tier shadow (admission only): a tenant over its share is refused when the
tier is under pressure, so one tenant cannot flush the others.
Prefix identity = hash of the first `key_tokens` prompt tokens (the generator guarantees distinct heads).
"""
from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass

from ..policy.costmodel import PrefillModel, Tier
from ..policy.estimator import RateEstimator
from ..policy.policy import ValuePolicy
from ..policy.tiercache import CacheTier


@dataclass
class EngineConfig:
    kv_bytes_per_token: float
    prefill_t0: float
    prefill_a: float
    prefill_c: float
    host_bw: float                 # B/s, measured restore throughput of the host tier (incl. LMCache overheads)
    host_lat: float
    host_capacity_tokens: int
    disk_bw: float = 0.0           # 0 => no disk tier
    disk_lat: float = 0.0
    tau_s: float = 300.0
    prior_rate: float = 1e-3
    key_tokens: int = 256
    admission: bool = True
    restore_decision: bool = True
    quota_fraction: float = 0.0    # 0 = off; else max share of host tier per tenant when the tier is >90% full
    min_gain_s: float = 0.0        # restore decision: decline a restore that saves less than this
    # store-path overhead of a miss that is stored: overhead(P) = s0 + s1 * P seconds, MEASURED by bench/overhead_micro.py
    overhead_s0: float = 0.0
    overhead_s_per_token: float = 0.0
    lookup_bypass: bool = False    # skip LMCache's lookup for keys this engine never let it store (they cannot hit)
    link_aware: bool = False       # restore decision also waits for the restores already queued on the shared disk link
    eviction: str = "value"         # recorded only: "lru" keeps LMCache's own eviction (ablation)
    disk_capacity_tokens: int = 0  # >0: admission ranks prefixes against host + disk capacity, not the host tier alone
    tail_first: bool = False       # recorded only: tail-first tie-break in the VALUE chunk policy (lmcache_policy.py)


class PolicyEngine:
    def __init__(self, c: EngineConfig):
        self.c = c
        pm = PrefillModel(c.prefill_t0, c.prefill_a, c.prefill_c)
        self.pm = pm
        self.host = Tier("host", c.host_bw, c.host_lat)
        self.disk = Tier("disk", c.disk_bw, c.disk_lat) if c.disk_bw > 0 else None
        self.policy = ValuePolicy(pm, c.kv_bytes_per_token, tau_s=c.tau_s, prior_rate=c.prior_rate)
        cap = c.host_capacity_tokens * c.kv_bytes_per_token
        self.shadow = CacheTier(Tier("host", c.host_bw, c.host_lat, capacity_bytes=cap), self.policy, c.kv_bytes_per_token)
        self.shadow_all = None                                  # whole-cache (host + disk) shadow, used for admission when enabled
        if c.disk_capacity_tokens > 0 and self.disk is not None:
            allcap = (c.host_capacity_tokens + c.disk_capacity_tokens) * c.kv_bytes_per_token
            self.shadow_all = CacheTier(Tier("disk", c.disk_bw, c.disk_lat, capacity_bytes=allcap), self.policy, c.kv_bytes_per_token)
        self.lru: "OrderedDict[bytes, int]" = OrderedDict()     # what LMCache's own host LRU still holds (tokens)
        self.lru_tokens = 0
        self.owner: dict = {}
        self.seen: "OrderedDict[bytes, None]" = OrderedDict()   # bounded set of keys seen before (reuse-probability estimate)
        self.repeats = 0
        self.stored: "OrderedDict[bytes, None]" = OrderedDict()  # keys whose KV this engine allowed LMCache to store
        self.link_free = 0.0                                      # time at which the disk link finishes its queued restores
        self.tenant_tokens: dict = {}
        self.stats = dict(requests=0, stored=0, skipped_save=0, restores=0, declined=0)

    # ---- identity ---------------------------------------------------------------------------
    def key(self, token_ids) -> bytes:
        head = token_ids[: self.c.key_tokens]
        return hashlib.blake2b(repr(tuple(head)).encode(), digest_size=8).digest()

    def p_reuse(self) -> float:
        """Smoothed fraction of requests so far whose key had been seen before (1 - compulsory-miss rate)."""
        return (self.repeats + 1.0) / (self.stats["requests"] + 2.0)

    # ---- admission ----------------------------------------------------------------------------
    def on_request(self, token_ids, tenant, now: float) -> bool:
        """Returns True if the request's KV should be STORED (skip_save = not result)."""
        self.stats["requests"] += 1
        key, length = self.key(token_ids), len(token_ids)
        self.policy.observe(key, now)
        if key in self.seen:
            self.repeats += 1
            self.seen.move_to_end(key)
        else:
            self.seen[key] = None
            if len(self.seen) > 200_000:
                self.seen.popitem(last=False)
        if not self.c.admission:
            self._mark_stored(key)
            self._lru_touch(key, length, store=True)
            return True
        known = self.shadow_all if self.shadow_all is not None else self.shadow
        if key in known:
            if known is not self.shadow and key not in self.shadow:
                self.shadow.offer(key, known.entries[key].length, now)   # a hotter prefix may move up to the host tier
            self._lru_touch(key, known.entries[key].length, store=False)
            return True                                   # already stored: nothing to decide
        if self.c.overhead_s0 > 0 or self.c.overhead_s_per_token > 0:
            # expected-value admission: a stored prefix pays the measured store overhead once and is reused with the
            # online-estimated probability p_reuse (fraction of requests that repeat an earlier key)
            gain = self.pm.time(length) - self.host.restore_time(length * self.c.kv_bytes_per_token)
            if self.p_reuse() * gain <= self.c.overhead_s0 + self.c.overhead_s_per_token * length:
                self.stats["skipped_save"] += 1
                return False
        if self.c.quota_fraction > 0 and tenant is not None:
            cap = self.c.host_capacity_tokens
            if self.shadow.used >= 0.9 * cap * self.c.kv_bytes_per_token and \
               self.tenant_tokens.get(tenant, 0) + length > self.c.quota_fraction * cap:
                self.stats["skipped_save"] += 1
                return False
        ok, victims = self.shadow.offer(key, length, now)       # host placement (what tier_for infers restores from)
        if self.shadow_all is not None:                         # admission: does it beat what the whole cache would drop?
            ok, victims = self.shadow_all.offer(key, length, now)
            for v in victims:
                self.shadow.remove(v)
            if not ok:
                self.shadow.remove(key)
        for v in victims:
            t, l = self.owner.pop(v, (None, 0))
            if t is not None:
                self.tenant_tokens[t] = self.tenant_tokens.get(t, 0) - l
        if ok:
            self._mark_stored(key)
            self.owner[key] = (tenant, length)
            self.tenant_tokens[tenant] = self.tenant_tokens.get(tenant, 0) + length
            self.stats["stored"] += 1
            self._lru_touch(key, length, store=True)
        else:
            self.stats["skipped_save"] += 1
        return ok

    def _mark_stored(self, key):
        self.stored[key] = None
        self.stored.move_to_end(key)
        if len(self.stored) > 200_000:
            self.stored.popitem(last=False)

    def may_hit(self, token_ids) -> bool:
        """False if LMCache cannot hold this prefix because no earlier request of this key was ever allowed to store it.
        Call BEFORE on_request (which may mark the key as stored)."""
        return (not self.c.lookup_bypass) or self.key(token_ids) in self.stored

    def _lru_touch(self, key, length, store):
        if key in self.lru:
            self.lru.move_to_end(key)
        elif store:
            self.lru[key] = length
            self.lru_tokens += length
            while self.lru_tokens > self.c.host_capacity_tokens and len(self.lru) > 1:
                _, l = self.lru.popitem(last=False)
                self.lru_tokens -= l

    # ---- restore vs recompute -------------------------------------------------------------------
    def tier_for(self, key) -> Tier:
        """Where would LMCache restore this prefix from? With value eviction the host tier holds the top-valued prefixes,
        which is what the value shadow tracks; without admission control we mirror LMCache's LRU instead."""
        resident = (key in self.shadow) if self.c.admission else (key in self.lru)
        return self.host if (resident or self.disk is None) else self.disk

    def should_restore(self, token_ids, computed_tokens: int, hit_tokens: int, now: float = 0.0) -> bool:
        """hit_tokens = total tokens LMCache can supply (beyond vLLM's own cache starts at computed_tokens)."""
        n = hit_tokens - computed_tokens
        if n <= 0 or not self.c.restore_decision:
            return True
        key = self.key(token_ids)
        tier = self.tier_for(key)
        nbytes = n * self.c.kv_bytes_per_token
        t_restore = tier.restore_time(nbytes)
        on_link = self.c.link_aware and tier is self.disk
        if on_link:                                                   # restores share one disk link: wait for the queue
            t_restore += max(0.0, self.link_free - now)
        t_recompute = self.pm.time(hit_tokens) - self.pm.time(computed_tokens)
        go = (t_recompute - t_restore) > self.c.min_gain_s
        self.stats["restores" if go else "declined"] += 1
        if go and on_link:
            self.link_free = max(now, self.link_free) + tier.restore_time(nbytes)
        if go and key in self.lru:
            self.lru.move_to_end(key)
        return go
