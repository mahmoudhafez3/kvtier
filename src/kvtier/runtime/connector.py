"""vLLM KV connector = LMCache's connector + our decisions.

Use:  KVTransferConfig(kv_connector="PolicyConnector", kv_role="kv_both",
                       kv_connector_module_path="kvtier.runtime.connector",
                       kv_connector_extra_config={"kvtier_cfg": "/path/engine.json"})
with LMCACHE_CACHE_POLICY=VALUE so the storage backends evict by value (see lmcache_policy.py).

Scheduler side, per request:
  * admission: if the policy engine says the prefix is not worth storing, the request is marked lmcache.skip_save.
  * restore-vs-recompute: after LMCache reports its hit, a restore that is slower than recomputing is declined by
    re-running the (idempotent) lookup with min_retrieve_tokens raised, which is LMCache's own skip-retrieve path.
Everything else (chunking, pinned buffers, copy kernels, storage) is LMCache unchanged.
"""
from __future__ import annotations

import json
import time

from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector import LMCacheConnectorV1

from . import lmcache_policy  # noqa: F401  (registers the VALUE cache policy in this process)
from .engine import EngineConfig, PolicyEngine


def _tenant_of(request_id: str):
    # replay request ids look like "r<id>_t<tenant>"
    try:
        return int(request_id.rsplit("_t", 1)[1].split("-")[0])
    except (IndexError, ValueError):
        return None


class PolicyConnector(LMCacheConnectorV1):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        path = vllm_config.kv_transfer_config.get_from_extra_config("kvtier_cfg", None)
        self._pe = None
        if path:
            self._pe = PolicyEngine(EngineConfig(**json.load(open(path))))
        self._decided: dict[str, bool] = {}
        self._bypass: set[str] = set()
        self.decision_log: list[tuple] = []

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        pe = self._pe
        rid = request.request_id
        if pe is None or rid.startswith("mock_req"):
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        tokens = request.prompt_token_ids
        if rid not in self._decided:                       # first look at this request (lookups repeat while queued)
            if not pe.may_hit(tokens):                     # never stored: LMCache cannot hit, skip its lookup round trip
                self._bypass.add(rid)
            store = pe.on_request(tokens, _tenant_of(rid), time.monotonic())
            self._decided[rid] = store
            if not store:
                sp = request.sampling_params
                extra = dict(sp.extra_args or {})
                ktp = dict(extra.get("kv_transfer_params") or {})
                ktp["lmcache.skip_save"] = True
                extra["kv_transfer_params"] = ktp
                sp.extra_args = extra
        if rid in self._bypass:
            return 0, False
        n, flag = super().get_num_new_matched_tokens(request, num_computed_tokens)
        if n and n > 0:
            hit_total = num_computed_tokens + n
            if not pe.should_restore(tokens, num_computed_tokens, hit_total, time.monotonic()):
                cfg = self._lmcache_engine.config
                old = cfg.min_retrieve_tokens
                cfg.min_retrieve_tokens = 1 << 30
                try:
                    n, flag = super().get_num_new_matched_tokens(request, num_computed_tokens)
                finally:
                    cfg.min_retrieve_tokens = old
        return n, flag

    def request_finished(self, request, block_ids):
        self._decided.pop(request.request_id, None)
        self._bypass.discard(request.request_id)
        return super().request_finished(request, block_ids)
