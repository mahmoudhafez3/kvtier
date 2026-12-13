#!/bin/bash
# Short, independent experiments back to back on one exclusive node (each is its own fresh process):
#  (1) per-tier restore-vs-recompute sweep, Qwen2.5-1.5B and Qwen1.5-1.8B (validates the tier roofline / loss regime)
#  (2) store-path decomposition: connector with skip_save (lookup only)
#  (3) correctness controls: logprob noise from merely changing the prefill chunking, vs the restored-prefix difference
#   sbatch slurm/14_extra.sbatch ; then: cat results/raw/extra_<jobid>/summary.txt
#SBATCH --job-name=kv_extra
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=200G
#SBATCH --time=02:30:00
#SBATCH --output=extra_%j.out
set +e
cd "$SLURM_SUBMIT_DIR" || exit 1
source scripts/cluster_env.sh
export PATH="$HOME/.local/bin:$PATH"
module purge >/dev/null 2>&1; module load gcc/9.4 cuda/12.6 >/dev/null 2>&1
A="$KV_ENVS/vllmA/bin/python"
OUT="results/raw/extra_${SLURM_JOB_ID}"; mkdir -p "$OUT"; SUM="$OUT/summary.txt"; : > "$SUM"
export TMPDIR="/tmp/kv$SLURM_JOB_ID"; mkdir -p "$TMPDIR"
export PYTHONPATH="$PWD/src:$PYTHONPATH"
{ hostname; date -Is; uv pip freeze --python "$A" 2>/dev/null | grep -E "^(vllm|torch|lmcache|transformers)=="; git rev-parse HEAD; } > "$OUT/env.txt" 2>&1
step() { local name=$1; shift; local t0=$(date +%s); timeout 1500 "$@" > "$OUT/$name.log" 2>&1; local rc=$?
  echo "$([ $rc -eq 0 ] && echo PASS || echo FAIL) $name rc=$rc secs=$(( $(date +%s)-t0 ))" | tee -a "$SUM"
  [ $rc -ne 0 ] && grep -E "Error|error" "$OUT/$name.log" | tail -2 | cut -c1-200 | tee -a "$SUM"; rm -rf "$TMPDIR/disk"; }
Q25="--model Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --kv-bytes-per-token 28672"
Q15="--model Qwen/Qwen1.5-1.8B --revision 7846de7ed421727b318d6605a0bfab659da2c067 --kv-bytes-per-token 196608"
for T in cpu disk; do
  step sweep_q25_$T numactl --cpunodebind=0 --membind=0 "$A" bench/tier_sweep.py $Q25 --tier $T --out "$OUT/sweep_q25_$T.csv" --disk-path "$TMPDIR/disk"
  step sweep_q15_$T numactl --cpunodebind=0 --membind=0 "$A" bench/tier_sweep.py $Q15 --tier $T --out "$OUT/sweep_q15_$T.csv" --disk-path "$TMPDIR/disk" --lengths 256 512 1024 2048 3072 4096
done
step overhead_nosave numactl --cpunodebind=0 --membind=0 "$A" bench/overhead_micro.py --connector lmcache_nosave --out "$OUT/overhead_lmcache_nosave.csv"
step ctrl_none_2048  "$A" bench/correctness.py --mode none --max-batched 2048  --out "$OUT/c_none_2048.csv"  --dump "$OUT/dump_none_2048.json"
step ctrl_none_16384 "$A" bench/correctness.py --mode none --max-batched 16384 --out "$OUT/c_none_16384.csv" --dump "$OUT/dump_none_16384.json"
step ctrl_cpu_16384  "$A" bench/correctness.py --mode cpu  --max-batched 16384 --out "$OUT/c_cpu_16384.csv"  --dump "$OUT/dump_cpu_16384.json"
{ echo "== cold vs cold with different prefill chunking (none, 2048 vs 16384 batched tokens)"
  "$A" scripts/compare_dumps.py "$OUT/dump_none_2048.json" "$OUT/dump_none_16384.json"
  echo "== determinism: cold run vs its repeat (none, 16384)"; "$A" scripts/compare_dumps.py "$OUT/dump_none_16384.json" --self
  echo "== restored (cpu tier) vs cold (none), both 16384"; "$A" scripts/compare_dumps.py "$OUT/dump_none_16384.json" "$OUT/dump_cpu_16384.json"
} 2>&1 | tee -a "$SUM"
echo "DONE $(date -Is)" | tee -a "$SUM"
