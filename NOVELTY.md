# Novelty statement

**What this project adds.**
1. A *tier roofline*: a ridge point and break-even prefix length per storage tier, from bandwidths and prefill rates
   measured on the same node, applied to the restore-or-recompute decision and checked against a direct sweep.
2. An implementation inside an unmodified runtime (vLLM connector and LMCache eviction interface) with a store-overhead
   term measured without any workload trace.
3. A controlled account of when caching helps, ties or loses on generated multi-tenant workloads, including the
   negative results: the loss on short prefixes is only partly removed, tenant quotas do not improve fairness,
   three refinements to the policy had no measurable effect, and on a large-KV model the policy's admission rule
   (judged against the host tier only) makes it worse than LMCache, which a variant counting disk capacity
   recovers (though that variant is worse with a 4 GB disk). Switching off each decision shows where the gain
   comes from: value-ranked eviction under capacity pressure, the restore check on a slow disk.

**Closest work and how this differs.**

| Work | What it does | Difference here |
|---|---|---|
| PagedAttention (vLLM), SGLang | reuse prefix KV in GPU memory | adds host and disk tiers and asks when restoring pays |
| CachedAttention / AttentionStore | host and disk KV tiers for multi-turn chat | shared-prefix, multi-tenant workloads; reports where tiering loses |
| Mooncake | disaggregated KV-centric serving architecture | single node; per-tier break-even analysis, not an architecture |
| LMCache (repository) | open KV layer with CPU and disk backends | used as the baseline; admission, restore choice and eviction order changed |
| Marconi | admission and eviction by reuse and saved compute, hybrid models | related idea with a different score; adds restore-versus-recompute on measured tier bandwidths |
| RAGCache | cost-aware replacement over GPU and host for retrieved documents | three tiers including disk, with store-path cost measured |

**Not new.** Prefix reuse, multi-tier KV storage and cost-aware cache replacement all exist (PagedAttention, SGLang,
AttentionStore, Mooncake, LMCache, Marconi, RAGCache). The roofline model is Williams et al. The value policy is a
simple instance of cost-aware admission and eviction; I do not claim a new policy class.
