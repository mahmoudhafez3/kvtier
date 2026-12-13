#!/bin/bash
# Store-path overhead microbenchmark (no trace): connector OFF vs ON on unique random prompts.
#   MODEL=q15 sbatch slurm/12_overhead.sbatch also writes data/calibration/store_overhead_qwen1.5-1.8b.csv
#   sbatch slurm/12_overhead.sbatch ; then: cat results/raw/overhead_<jobid>/summary.txt
#SBATCH --job-name=kv_ovh
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=128G
#SBATCH --time=00:50:00
#SBATCH --output=ovh_%j.out
set +e
cd "$SLURM_SUBMIT_DIR" || exit 1
source scripts/cluster_env.sh
export PATH="$HOME/.local/bin:$PATH"
module purge >/dev/null 2>&1; module load gcc/9.4 cuda/12.6 >/dev/null 2>&1
A="$KV_ENVS/vllmA/bin/python"
OUT="results/raw/overhead_${SLURM_JOB_ID}"; mkdir -p "$OUT"; SUM="$OUT/summary.txt"; : > "$SUM"
export TMPDIR="/tmp/kv$SLURM_JOB_ID"; mkdir -p "$TMPDIR"
{ hostname; date -Is; uv pip freeze --python "$A" 2>/dev/null | grep -E "^(vllm|torch|lmcache)=="; git rev-parse HEAD; } > "$OUT/env.txt" 2>&1
MARGS=(); [ "$MODEL" = q15 ] && MARGS=(--model Qwen/Qwen1.5-1.8B --revision 7846de7ed421727b318d6605a0bfab659da2c067)
for C in none lmcache; do
  timeout 1100 numactl --cpunodebind=0 --membind=0 "$A" bench/overhead_micro.py --connector $C --out "$OUT/overhead_$C.csv" "${MARGS[@]}" > "$OUT/overhead_$C.log" 2>&1
  echo "rc=$? connector=$C" | tee -a "$SUM"
done
"$A" scripts/fit_overhead.py "$OUT/overhead_none.csv" "$OUT/overhead_lmcache.csv" --out "$OUT/store_overhead.csv" 2>&1 | tee -a "$SUM"
[ "$MODEL" = q15 ] && cp "$OUT/store_overhead.csv" data/calibration/store_overhead_qwen1.5-1.8b.csv
echo "DONE $(date -Is)" | tee -a "$SUM"
