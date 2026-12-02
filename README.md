# kvtier

Tiered prefix KV caching for shared LLM services: a measured tier roofline, a restore-versus-recompute
policy, a deterministic multi-tenant workload generator, and reproducible experiments on a V100 cluster.

Status: work in progress (course project, COSC 738, Khalifa University). Nothing here is a production trace:
all workloads are **generated** from public datasets (LongBench, WikiText-103) with a documented seed.

## Layout

| Path | Purpose |
|---|---|
| `src/kvtier/workload/` | seeded multi-tenant request generator and trace manifest |
| `src/kvtier/policy/` | cost model and value-density policy (value = lambda_hat x time saved / bytes) |
| `src/kvtier/sim/` | discrete-event simulator for sweeps that cannot be run for real |
| `src/kvtier/runtime/` | vLLM + LMCache adapter and per-request logger |
| `src/kvtier/analysis/` | confidence intervals, fairness metrics, figure and table scripts |
| `native/restore_engine/` | C++ (pthreads/OpenMP) parallel NVMe-to-pinned-memory restore engine |
| `bench/` | bandwidth microbenchmarks and kernel roofline |
| `slurm/` | sbatch templates for Almesbar |
| `tests/` | determinism, byte-exact restore, and reuse-vs-recompute equivalence tests |
| `results/raw/` | raw CSVs, profiler traces, hardware/software metadata per run |
| `data/manifests/` | trace manifests (seed, parameters, dataset revisions, SHA-256) |
| `docs/` | cluster how-to and notes |

## Reproduce

Laptop side (workloads, analysis, figures; no GPU needed):

```
uv sync --frozen
uv run pytest
```

The one-command main-figure target will be added with the first real results.
Cluster side: see `docs/almesbar.md`.
