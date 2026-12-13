"""Capacity manager for ONE cache tier with policy-driven admission and eviction.

`offer` evicts the lowest-value entries needed to make room and admits the newcomer only if its value beats
every victim it would displace (and the policy says a restore from this tier can pay off at all). With the LRU
policy a newcomer always wins, which reproduces plain LRU. The simulator and the runtime adapter compose tiers
with the hierarchy semantics of the system under study.
"""
from __future__ import annotations

from dataclasses import dataclass

from .costmodel import Tier
from .policy import Policy


@dataclass
class Entry:
    length: int
    nbytes: float


class CacheTier:
    def __init__(self, tier: Tier, policy: Policy, kv_bytes_per_token: float):
        self.tier, self.policy, self.b = tier, policy, float(kv_bytes_per_token)
        self.entries: dict = {}
        self.used = 0.0

    def __contains__(self, key) -> bool:
        return key in self.entries

    def remove(self, key) -> None:
        e = self.entries.pop(key, None)
        if e:
            self.used -= e.nbytes

    def offer(self, key, length: int, now: float):
        """Try to admit `key`. Returns (admitted, evicted_keys). The tier is unchanged when not admitted."""
        if key in self.entries:
            return True, []
        nbytes = length * self.b
        if nbytes > self.tier.capacity_bytes or not self.policy.admits(length, self.tier):
            return False, []
        victims, freed = [], 0.0
        if self.used + nbytes > self.tier.capacity_bytes:
            ranked = sorted(self.entries, key=lambda k: self.policy.value(k, self.entries[k].length, self.tier, now))
            new_value = self.policy.value(key, length, self.tier, now)
            for k in ranked:
                if self.used - freed + nbytes <= self.tier.capacity_bytes:
                    break
                if self.policy.value(k, self.entries[k].length, self.tier, now) > new_value:
                    return False, []  # would have to evict something strictly more valuable
                victims.append(k)
                freed += self.entries[k].nbytes
            if self.used - freed + nbytes > self.tier.capacity_bytes:
                return False, []
        for k in victims:
            self.remove(k)
        self.entries[key] = Entry(length, nbytes)
        self.used += nbytes
        return True, victims
