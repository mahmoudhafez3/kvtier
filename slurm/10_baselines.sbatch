#!/bin/bash
# Real replay runs for one or more scenarios of one seed. SYSTEMS defaults to the four baselines; add policy_disk etc.
#   sbatch slurm/10_baselines.sbatch s1 0            one scenario, full 1800 s trace
#   sbatch slurm/10_baselines.sbatch s1,s2,s3,s4 1   several scenarios back to back in ONE job (same node, same disk)
#   KVTIER_DISK_GBPS=0.25 sbatch ...             limit local-disk reads to 0.25 GB/s (baselines and policy alike; see src/kvtier/runtime/throttle.py)
#   DISK_GB=8 sbatch ...                         shrink the local-disk tier to 8 GB (capacity pressure; default 64)
#   VARIANT=name V1=1|NOBYPASS=1|NOLINK=1|NOTAIL=1 ablate one policy component (name goes into the result directory)
#   NOADMIT=1 | NORESTORE=1 | LRUEVICT=1 ...    switch off one of the three decisions of the policy (give VARIANT too)
#   ALLTIERS=1 VARIANT=alltiers ...              admission judged against host + disk capacity (default: host tier alone)
#   DISK_CFG=2.2 sbatch ...                      disk bandwidth (GB/s) the policy assumes, when not throttled (default 0.9)
#   MODEL=q15 sbatch ...                         the large-KV model Qwen1.5-1.8B instead of Qwen2.5-1.5B (same traces)
#   DISKS="4 16 32" sbatch ...                   run every system at each of these disk-tier sizes, one after another
#   QUICK=120 sbatch slurm/10_baselines.sbatch s1 0  first 120 requests only (validation)
# Exclusive node: the local disk and PCIe belong to this job. One GPU. Each (scenario, system) is a separate engine process
# with its own temp directory, so running scenarios back to back in one job is equivalent to separate jobs.
#SBATCH --job-name=kv_base
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=base_%j.out
set +e
cd "$SLURM_SUBMIT_DIR" || exit 1
SCS=${1:-s1}; SEED=${2:-0}
source scripts/cluster_env.sh
export PATH="$HOME/.local/bin:$PATH"
module purge >/dev/null 2>&1; module load gcc/9.4 cuda/12.6 >/dev/null 2>&1
A="$KV_ENVS/vllmA/bin/python"
export TMPDIR="/tmp/kv$SLURM_JOB_ID"; mkdir -p "$TMPDIR"
GPU_TOK=${GPU_TOK:-100000}; CPU_GB=${CPU_GB:-4}
export KVTIER_TAIL_FIRST=1; [ -n "$V1$NOTAIL" ] && export KVTIER_TAIL_FIRST=0
export PYTHONPATH="$PWD/src:$PYTHONPATH"
MARGS=(); CFGM=(--prefill-csv data/calibration/prefill_qwen2.5-1.5b.csv); MTAG=""
if [ "$MODEL" = q15 ]; then
  MARGS=(--model Qwen/Qwen1.5-1.8B --revision 7846de7ed421727b318d6605a0bfab659da2c067); MTAG=_q15
  CFGM=(--prefill-csv data/calibration/prefill_qwen1.5-1.8b.csv --model qwen1.5-1.8b --overhead-csv data/calibration/store_overhead_qwen1.5-1.8b.csv)
  [ -f data/calibration/store_overhead_qwen1.5-1.8b.csv ] || { echo "missing Qwen1.5 store-overhead calibration"; exit 1; }
fi
for SC in ${SCS//,/ }; do
 for D in ${DISKS:-${DISK_GB:-default}}; do
  DG=$D; [ "$D" = default ] && DG=""
  case $SC in s1) NAME=s1_popular_long_vs_many_short;; s2) NAME=s2_uniform_short_loses;; s3) NAME=s3_burst;; s4) NAME=s4_noisy_neighbour;; esac
  TAG="${SC}${MTAG}${KVTIER_DISK_GBPS:+_thr$KVTIER_DISK_GBPS}${DG:+_d$DG}${VARIANT:+_$VARIANT}_seed${SEED}${QUICK:+_quick}"
  OUT="results/raw/base_${TAG}_${SLURM_JOB_ID}"; mkdir -p "$OUT"; SUM="$OUT/summary.txt"; : > "$SUM"
  { hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; date -Is; uv pip freeze --python "$A" 2>/dev/null | grep -E "^(vllm|torch|lmcache|transformers)=="; git rev-parse HEAD; } > "$OUT/env.txt" 2>&1
  "$A" scripts/make_policy_cfg.py "${CFGM[@]}" --cpu-gb "$CPU_GB" --out "$OUT/policy_cfg.json" ${QUOTA:+--quota $QUOTA} ${DISK_CFG:+--disk-gbps $DISK_CFG} ${KVTIER_DISK_GBPS:+--disk-gbps $KVTIER_DISK_GBPS} ${V1:+--v1} ${NOBYPASS:+--no-bypass} ${NOLINK:+--no-link-aware} ${NOTAIL:+--no-tail-first} ${NOADMIT:+--no-admission} ${ALLTIERS:+--disk-gb ${DG:-64}} ${NORESTORE:+--no-restore-check} ${LRUEVICT:+--lru-eviction} ${OVERHEAD_JOB:+--overhead-csv results/raw/overhead_$OVERHEAD_JOB/store_overhead.csv} > /dev/null 2>&1
  for SYS in ${SYSTEMS:-noreuse gpulru lmcache_cpu lmcache_disk}; do
    t0=$(date +%s)
    export KVTIER_READ_LOG="$PWD/$OUT/disk_reads_$SYS.log"; rm -f "$KVTIER_READ_LOG"
    numactl --cpunodebind=0 --membind=0 timeout 5400 "$A" bench/replay.py --trace "data/traces/${NAME}_seed${SEED}" --system "$SYS" \
       --out "$OUT/replay_$SYS.csv" --policy-cfg "$OUT/policy_cfg.json" --gpu-kv-tokens "$GPU_TOK" --cpu-gb "$CPU_GB" --disk-gb "${DG:-64}" "${MARGS[@]}" ${LRUEVICT:+--lmcache-env LMCACHE_CACHE_POLICY=LRU} --disk-path "/tmp/kv$SLURM_JOB_ID/lmc_disk" \
       ${QUICK:+--max-requests $QUICK} > "$OUT/replay_$SYS.log" 2>&1
    rc=$?
    echo "$([ $rc -eq 0 ] && echo PASS || echo FAIL) $SYS rc=$rc secs=$(( $(date +%s)-t0 ))" | tee -a "$SUM"
    grep '^RESULT' "$OUT/replay_$SYS.log" | sed "s/^/   /" | tee -a "$SUM"
    [ $rc -ne 0 ] && grep -E "Error|error" "$OUT/replay_$SYS.log" | tail -3 | cut -c1-250 | tee -a "$SUM"
    rm -rf "/tmp/kv$SLURM_JOB_ID/lmc_disk"
    # disk-tier reads of this run: count,bytes
    [ -f "$KVTIER_READ_LOG" ] && awk '{b+=$1; n++} END {printf "%d,%.0f\n", n, b}' "$KVTIER_READ_LOG" > "$OUT/disk_reads_$SYS.csv"; rm -f "$KVTIER_READ_LOG"
    sed 's/\x1b\[[0-9;]*m//g' "$OUT/replay_$SYS.log" | grep -E "Retrieved .* tokens" | sed 's/.*req_id=\([^]]*\)\].*Retrieved \([0-9]*\) out of \([0-9]*\).*cost \([0-9.]*\) ms.*/\1,\2,\3,\4/' > "$OUT/lmcache_retrievals_$SYS.csv"
  done
  echo "DONE $(date -Is)" | tee -a "$SUM"
 done
done
