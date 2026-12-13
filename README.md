# kvtier

Tiered prefix KV caching for shared LLM services: which prefixes to keep on the GPU, in host RAM or on disk, and
when restoring one is worse than recomputing it. Contains a measured tier roofline, a value-based policy plugged into
vLLM 0.19.1 and LMCache 0.5.0, a seeded multi-tenant workload generator and real replays on V100 nodes.
Course project for COSC 738, Khalifa University.

All workloads are **generated** from public datasets (see `data/README.md`). They are not production traces.

## Reproduce the figures (no GPU needed)

```
uv sync --frozen --extra dev
make main-figure      # raw CSVs in results/raw -> summary tables and results/figures/main_p95.png
make figures          # every figure and table
make test             # workload determinism, policy, runtime engine, throttle
make traces           # regenerate the 12 traces; hashes in data/manifests/
```

The same figures and tables are in the notebook `reproduce.ipynb`, saved next to this file:

```
uv run --with jupyterlab jupyter lab reproduce.ipynb
```

Without `uv`: create a virtual environment, run `pip install -e ".[dev]" jupyterlab` in it, and select that environment as
the notebook kernel. A `ModuleNotFoundError` means the kernel is a different Python.

## Models and data

| Model | Hugging Face revision |
|---|---|
| Qwen/Qwen2.5-1.5B-Instruct (primary) | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Qwen/Qwen1.5-1.8B (large KV) | `7846de7ed421727b318d6605a0bfab659da2c067` |

Dataset revisions are pinned in `data/datasets.lock.json`; `data/README.md` describes the workloads.

## Re-run the experiments (Slurm cluster with V100 GPUs)

The job scripts are set up for the Khalifa University Slurm cluster. Environments, the model cache and job files live
under `KV_BASE` (see `scripts/cluster_env.sh`), and `uv` must be on the path. One-time setup from the repository root,
waiting for each job to finish before the next:

```
sbatch slurm/01_env.sbatch             # serving environment (versions used: envs/serve-v100.txt)
sbatch slurm/04_lmcache.sbatch         # matching LMCache release
sbatch slurm/06_lmcache_build.sbatch   # LMCache kernels built from source for the V100
uv sync --frozen --extra dev && make traces
```

| Job | Command |
|---|---|
| Baselines | `sbatch slurm/10_baselines.sbatch s1,s2,s3,s4 0` |
| Value policy | `SYSTEMS=policy_disk sbatch slurm/10_baselines.sbatch s1,s2,s3,s4 0` |
| Disk-size sweep | `SYSTEMS="lmcache_disk policy_disk" DISKS="4 16 32" sbatch slurm/10_baselines.sbatch s1 0` |
| Throttled disk | `KVTIER_DISK_GBPS=0.05 SYSTEMS="lmcache_disk policy_disk" sbatch slurm/10_baselines.sbatch s1 0` |
| Larger KV (Qwen1.5-1.8B) | `MODEL=q15 sbatch slurm/12_overhead.sbatch`, then `MODEL=q15 sbatch slurm/10_baselines.sbatch s1 0` |
| Correctness | `sbatch slurm/11_correctness.sbatch` |
| Profiler traces | `sbatch slurm/16_profile.sbatch` |
| Restore engine (C++) | `sbatch slurm/15_restore_engine.sbatch` |

Ablations are switched with `NOADMIT`, `NORESTORE` and `LRUEVICT` (one decision of the policy each, give `VARIANT=name`),
`V1`, `NOBYPASS`, `NOLINK` and `NOTAIL` (refinements), `QUOTA` (tenant quota) and `DISK_CFG` (disk bandwidth the policy
assumes). `ALLTIERS=1` admits against host plus disk capacity instead of the host tier only; see the header of `slurm/10_baselines.sbatch`. Seeds are 0, 1 and 2.

## Layout

| Path | Contents |
|---|---|
| `src/kvtier/workload/` | seeded trace generator |
| `src/kvtier/policy/`, `src/kvtier/runtime/` | cost model, value policy, vLLM connector, LMCache eviction, disk throttle |
| `bench/` | open-loop replay, correctness and microbenchmarks |
| `native/restore_engine/` | pipelined disk-to-GPU restore in C++ (standalone benchmark) |
| `slurm/`, `scripts/` | job scripts; analysis, figures and tables |
| `results/raw/` | per-request CSVs, policy configs and environment records per run (cluster paths redacted) |
| `data/` | calibration measurements, dataset lock file, trace manifests |
| `reproduce.ipynb` | notebook that rebuilds the figures and tables |
| `NOVELTY.md` | comparison with the closest papers and repositories |

## Limits

One GPU generation (V100), models below 2B parameters, three seeds, generated workloads. The network file system
caches on the server, so its measured bandwidth is an upper bound.

## AI declaration

AI tools were used for code generation and environment setup, and helped in writing the paper.
