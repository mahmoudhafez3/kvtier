#!/bin/bash
# Milestone 0, step 3: measured bandwidths for the tier roofline (GPU memory, PCIe pinned/pageable,
# NUMA-local vs remote, FP16 GEMM, local disk and the parallel filesystem at several queue depths).
# Requires the torch27 environment from 01_env.sbatch. Exclusive node => the local disk and PCIe are ours.
#
#   sbatch slurm/02_char.sbatch          (or: sbatch --dependency=afterany:<01_env jobid> slurm/02_char.sbatch)
#
#SBATCH --job-name=kv_char
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=char_%j.out

set +e
cd "$SLURM_SUBMIT_DIR" || exit 1
source scripts/cluster_env.sh
OUT="results/raw/m0_char_${SLURM_JOB_ID}"
mkdir -p "$OUT"
module purge > /dev/null 2>&1
module load gcc/9.4 cuda/12.6 > "$OUT/modules.log" 2>&1
PY="$KV_ENVS/torch27/bin/python"

{ date -Is; hostname; nvidia-smi; nvidia-smi topo -m; numactl -H; lscpu; df -hT /tmp "$KV_BASE"; } > "$OUT/hardware.log" 2>&1
cp "$0" "$OUT/job_script.sbatch" 2>/dev/null

echo "== GPU / PCIe / GEMM"
export CUDA_VISIBLE_DEVICES=0
# GPU0 is on NUMA node 0 on the probed node (see hardware.log topo); run local and remote memory binding
numactl --cpunodebind=0 --membind=0 "$PY" bench/bw_memcpy.py --out "$OUT/gpu_numa_local.csv"  --tag numa_local  2>&1 | tee "$OUT/gpu_local.log"
numactl --cpunodebind=0 --membind=1 "$PY" bench/bw_memcpy.py --out "$OUT/gpu_numa_remote.csv" --tag numa_remote 2>&1 | tee "$OUT/gpu_remote.log"

echo "== build disk benchmark"
gcc -O2 -Wall -pthread -o bench/disk_bw bench/disk_bw.c > "$OUT/build.log" 2>&1 && echo "build ok" || { echo "BUILD FAILED"; cat "$OUT/build.log"; }

if [ -x bench/disk_bw ]; then
  echo "== local disk (/tmp is node-local ext4 on rotational RAID)"
  numactl --cpunodebind=0 --membind=0 "$PY" bench/run_disk_grid.py --dir "/tmp/kvbench_$SLURM_JOB_ID" --label local_ext4 --out "$OUT/disk.csv" --gib 32 2>&1 | tee "$OUT/disk_local.log"
  echo "== parallel filesystem (/dpc)"
  numactl --cpunodebind=0 --membind=0 "$PY" bench/run_disk_grid.py --dir "$KV_BASE/kvbench_$SLURM_JOB_ID" --label dpc --out "$OUT/disk.csv" --gib 32 2>&1 | tee "$OUT/disk_dpc.log"
fi
echo "DONE $(date -Is)"
