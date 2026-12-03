# kvtier

Tiered prefix KV caching for shared LLM services: a measured **tier roofline**, a value-based
restore-versus-recompute policy, a deterministic multi-tenant workload generator, and real replay
experiments (vLLM 0.19.1 + LMCache 0.5.0) on a V100 cluster node. Course project (COSC 738, Khalifa University).

**All workloads are generated** from public datasets (LongBench, WikiText-103) with a documented seed.
They are not production traces.

## Reproduce the main figure (no GPU needed)

```
uv sync --frozen
make main-figure      # raw CSVs in results/raw -> results/tables/summary_all.csv, main_table.csv, results/figures/main_p95.png
make figures          # every figure and table (roofline, loss figure, tier sweep, LaTeX tables)
make test             # unit tests (workload determinism, policy, runtime engine, throttle)
```

`make traces` regenerates the 12 traces (4 scenarios x seeds 0-2); their SHA-256 are in `data/manifests/`.
Datasets are fetched at pinned revisions by `scripts/fetch_data.py` (hashes in `data/datasets.lock.json`).

## Layout

| Path | Purpose |
|---|---|
| `src/kvtier/workload/` | seeded generator and trace manifest |
| `src/kvtier/policy/`, `src/kvtier/runtime/` | cost model, value policy, LMCache admission/eviction adapter, disk-bandwidth throttle |
| `bench/` | open-loop replay, correctness, kernel/bandwidth/overhead/tier-sweep microbenchmarks |
| `slurm/` | the exact job scripts used on the cluster (exclusive GPU nodes) |
| `scripts/` | analysis, figures, tables, calibration |
| `results/raw/` | per-request CSVs, policy configs, environment metadata per run (cluster paths redacted; verbose engine logs omitted) |
| `data/calibration/` | measured prefill timings, bandwidths, store-overhead fit |

## Systems compared
No reuse; GPU-only LRU (vLLM prefix cache); LMCache (CPU, CPU+disk); value policy (+ optional per-tenant quota).
Scenarios: S1 popular long prefixes vs many short, S2 uniform short prefixes (caching loses), S3 burst, S4 noisy neighbour.

## Known limits
One GPU generation (V100) and one primary model (Qwen2.5-1.5B); three seeds; generated workloads; the network
file system tier has server-side caching (upper bound); the NVMe tier is emulated.
