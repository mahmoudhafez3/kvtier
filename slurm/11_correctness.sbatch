#!/bin/bash
# Correctness of restored prefixes (CPU and disk tiers): token-exact greedy decode and logprob deltas.
#   sbatch slurm/11_correctness.sbatch ; then: cat results/raw/correct_<jobid>/summary.txt
#SBATCH --job-name=kv_correct
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=correct_%j.out
set +e
cd "$SLURM_SUBMIT_DIR" || exit 1
source scripts/cluster_env.sh
export PATH="$HOME/.local/bin:$PATH"
module purge >/dev/null 2>&1; module load gcc/9.4 cuda/12.6 >/dev/null 2>&1
A="$KV_ENVS/vllmA/bin/python"
OUT="results/raw/correct_${SLURM_JOB_ID}"; mkdir -p "$OUT"; SUM="$OUT/summary.txt"; : > "$SUM"
export TMPDIR="/tmp/kv$SLURM_JOB_ID"; mkdir -p "$TMPDIR"
{ hostname; date -Is; uv pip freeze --python "$A" 2>/dev/null | grep -E "^(vllm|torch|lmcache|transformers)=="; git rev-parse HEAD; } > "$OUT/env.txt" 2>&1
for M in cpu disk; do
  timeout 1500 "$A" bench/correctness.py --mode $M --out "$OUT/correct_$M.csv" --disk-path "$TMPDIR/disk" > "$OUT/correct_$M.log" 2>&1
  echo "rc=$? mode=$M" | tee -a "$SUM"
  grep -E "^RESULT" "$OUT/correct_$M.log" | sed 's/^/   /' | tee -a "$SUM"
  grep -E "^\{'tier'" "$OUT/correct_$M.log" | sed 's/^/   /' | tee -a "$SUM"
  rm -rf "$TMPDIR/disk"
done
echo "DONE $(date -Is)" | tee -a "$SUM"
