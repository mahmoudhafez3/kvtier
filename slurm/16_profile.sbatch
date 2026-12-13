#!/bin/bash
# Nsight Systems traces of a short replay (first 150 requests of S1, seed 0) with LMCache and with the value policy.
# Keeps the summary tables; the .nsys-rep timelines stay on the cluster if they are too large to commit.
#   sbatch slurm/16_profile.sbatch
#SBATCH --job-name=kv_prof
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=200G
#SBATCH --time=00:50:00
#SBATCH --output=prof_%j.out
set +e
cd "$SLURM_SUBMIT_DIR" || exit 1
source scripts/cluster_env.sh
module purge >/dev/null 2>&1; module load gcc/9.4 cuda/12.6 >/dev/null 2>&1
A="$KV_ENVS/vllmA/bin/python"
export TMPDIR="/tmp/kv$SLURM_JOB_ID"; mkdir -p "$TMPDIR"
export PYTHONPATH="$PWD/src:$PYTHONPATH"
OUT="results/raw/profile_${SLURM_JOB_ID}"; mkdir -p "$OUT"
{ hostname; date -Is; nsys --version; git rev-parse HEAD; } > "$OUT/env.txt" 2>&1
"$A" scripts/make_policy_cfg.py --prefill-csv data/calibration/prefill_qwen2.5-1.5b.csv --cpu-gb 4 --disk-gbps 0.9 --out "$OUT/policy_cfg.json" >/dev/null
for SYS in lmcache_disk policy_disk; do
  numactl --cpunodebind=0 --membind=0 timeout 1200 nsys profile --trace=cuda,osrt --sample=none --cpuctxsw=none --cuda-flush-interval=500 --trace-fork-before-exec=true -o "$OUT/$SYS" \
    "$A" bench/replay.py --trace data/traces/s1_popular_long_vs_many_short_seed0 --system $SYS --out "$OUT/replay_$SYS.csv" \
    --policy-cfg "$OUT/policy_cfg.json" --gpu-kv-tokens 100000 --cpu-gb 4 --disk-gb 64 --disk-path "$TMPDIR/lmc_$SYS" \
    --max-requests 150 > "$OUT/replay_$SYS.log" 2>&1
  echo "$SYS rc=$?"
  for R in cuda_gpu_kern_sum cuda_gpu_mem_time_sum cuda_gpu_mem_size_sum osrt_sum; do
    nsys stats --report $R --format csv --force-export=true "$OUT/$SYS.nsys-rep" 2>/dev/null | grep -v -E '^(Generating|Processing)' | sed -n '1,26p' > "$OUT/${SYS}_$R.csv"
  done
  rm -rf "$TMPDIR/lmc_$SYS" "$OUT/$SYS.sqlite"
done
ls -la "$OUT"
echo "DONE $(date -Is)"
