# How to run on Almesbar

Facts below come from the Almesbar wiki and are marked **(verify)** until confirmed by `slurm/00_probe.sbatch`.

## Connect

- Off campus: connect the KU VPN first.
- `ssh <login-id>@kunet.ae@login.almesbar.ku.ac.ae` (password is the KU login password).
- The login node is only for editing, `git`, `sbatch`, `squeue`, `sinfo`, `sacct`. Never run experiments there and never ssh into compute nodes.

## Always

- `--account=teach0030` (jobs are rejected without it), `--time=...` (default 2 h, max 72 h), `--mem=...`, `--gres=gpu:1`.
- GPU partition: `--partition=gpu` (verified with `sinfo`, 2026-12-02). 6 nodes: `gpu-10-[1,3-4]`, `gpu-11-[1-3]`; three nodes with 2x V100 and three with 4x V100 (`gres=gpu:v100:N`), 52 CPUs and about 586 GB RAM per node, 3-day limit. The default partition is `prod` (CPU only), `devel` has a 3 h limit.
- The only association shown for the course user is account `teach0030`.
- Use `--exclusive` for any timing or bandwidth measurement so other jobs do not disturb it.
- Project space: `/dpc/teach0030/<login-id>/` (parallel filesystem; **not** a local-NVMe tier).

## Interactive session

```
salloc --partition=<GPU_PARTITION> --account=teach0030 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=02:00:00
# the prompt should now show a compute node (cn-*); if it still says login-*, run: srun --pty bash
```

## Batch, monitor, cancel

```
sbatch --partition=<GPU_PARTITION> slurm/<script>.sbatch
squeue --me
sacct -j <jobid> --format=jobid,state,elapsed,nodelist,maxrss
scancel <jobid>
```

Job arrays: `#SBATCH --array=1-100%2` and read `$SLURM_ARRAY_TASK_ID` (the `%2` caps concurrent tasks).
