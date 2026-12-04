"""Value-based eviction policy for LMCache's storage backends (host RAM and local disk).

LMCache's backends obtain their eviction policy from `lmcache.v1.storage_backend.cache_policy.POLICY_MAPPING` by the
name in the `cache_policy` setting. Importing this module registers "VALUE". Chunks are all the same size (one LMCache
chunk), so within a tier value = rate_hat x gain / bytes reduces to ranking chunks by their decayed reuse rate rate_hat
(an exponentially decayed hit counter). A chunk that has only ever been stored (its request's unique tail, one-shot
prefixes) has the lowest rate and is evicted first; LRU would instead keep it until it ages out.
"""
from __future__ import annotations

import heapq
import math
import os
import time
from collections import OrderedDict
from typing import Any

from lmcache.v1.storage_backend import cache_policy as _cp
from lmcache.v1.storage_backend.cache_policy.base_policy import BaseCachePolicy

from ..policy.estimator import RateEstimator


def _id(key) -> Any:
    return getattr(key, "chunk_hash", key)


class ValueCachePolicy(BaseCachePolicy):
    def __init__(self):
        tau = float(os.environ.get("KVTIER_TAU_S", "300"))
        self.est = RateEstimator(tau_s=tau, prior_rate=0.0, max_entries=2_000_000)
        self.evictions = 0
        # LMCache restores a prefix chunk by chunk from the head, so a chunk is only reachable while all earlier chunks of
        # its prefix are present. Evicting the TAIL of a prefix first (equal rates, later insertion first) keeps the head
        # reachable and loses only the tail; evicting the head (what LRU and insertion-order ties do) strands the rest.
        self.tail_first = os.environ.get("KVTIER_TAIL_FIRST", "1") != "0"

    def init_mutable_mapping(self) -> OrderedDict:
        return OrderedDict()

    def update_on_hit(self, key, cache_dict) -> None:
        self.est.update(_id(key), time.monotonic())
        cache_dict.move_to_end(key)

    def update_on_put(self, key) -> None:
        self.est.update(_id(key), time.monotonic())

    def update_on_force_evict(self, key) -> None:
        pass

    def get_evict_candidates(self, cache_dict, num_candidates: int = 1) -> list:
        now = time.monotonic()
        if self.tail_first:
            # rates of chunks of one prefix differ only by the ms between their updates: compare them on a log grid
            ranked = ((round(math.log(self.est.rate(_id(k), now) + 1e-12) * 50), -i, k)
                      for i, (k, v) in enumerate(cache_dict.items()) if v.can_evict)
        else:
            ranked = ((self.est.rate(_id(k), now), i, k) for i, (k, v) in enumerate(cache_dict.items()) if v.can_evict)
        out = [k for _, _, k in heapq.nsmallest(num_candidates, ranked)]   # lowest rate; ties -> newest (tail) or oldest
        self.evictions += len(out)
        return out


_cp.POLICY_MAPPING["VALUE"] = ValueCachePolicy
