#!/bin/bash
# Milestone 0/1: (a) LMCache install + smoke test, (b) prefill/decode timing sweeps for both models (cost-model
# calibration), (c) kernel micro-benchmarks (kernel roofline), (d) does vLLM run with CUDA graphs on V100.
# Uses the environments built by 01_env.sbatch (torch27, vllmA). Exclusive node: timings are not disturbed.
#
#   sbatch slurm/03_calibrate.sbatch ; then:  cat results/raw/m0_cal_<jobid>/summary.txt
#
#SBATCH --job-name=kv_cal
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=cal_%j.out

set +e
cd "$SLURM_SUBMIT_DIR" || exit 1
source scripts/cluster_env.sh
OUT="results/raw/m0_cal_${SLURM_JOB_ID}"; mkdir -p "$OUT"
SUM="$OUT/summary.txt"; : > "$SUM"
export PATH="$HOME/.local/bin:$PATH"
module purge > /dev/null 2>&1
module load gcc/9.4 cuda/12.6 > "$OUT/modules.log" 2>&1
pyof() { echo "$KV_ENVS/$1/bin/python"; }
A="$(pyof vllmA)"; T="$(pyof torch27)"
step() {
  local name=$1; shift; local t0=$(date +%s)
  "$@" > "$OUT/$name.log" 2>&1; local rc=$?
  printf '%s %s rc=%s secs=%s\n' "$([ $rc -eq 0 ] && echo PASS || echo FAIL)" "$name" "$rc" "$(( $(date +%s) - t0 ))" | tee -a "$SUM"
  return $rc
}
{ hostname; nvidia-smi --query-gpu=name,driver_version --format=csv; date -Is; } > "$OUT/node.log" 2>&1

# ---- (c) kernel micro-benchmarks (fast, torch only) ----
step kernel_micro "$T" bench/kernel_micro.py --out "$OUT/kernel_micro.csv"

# ---- (b) prefill / decode sweeps, prefix caching off ----
step prefill_qwen25 "$A" bench/prefill_sweep.py --model Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --out "$OUT/prefill_qwen2.5-1.5b.csv"
step prefill_qwen15 "$A" bench/prefill_sweep.py --model Qwen/Qwen1.5-1.8B --revision 7846de7ed421727b318d6605a0bfab659da2c067 --out "$OUT/prefill_qwen1.5-1.8b.csv" --max-len 16640

# ---- (d) CUDA graphs / torch.compile on V100 ----
step graphs_smoke timeout 900 "$A" bench/smoke_vllm.py --graphs
grep '^RESULT' "$OUT/graphs_smoke.log" | sed 's/^/   graphs: /' | tee -a "$SUM"

# ---- (a) LMCache: install against the exact vLLM/torch pins, then smoke test ----
"$KV_ENVS/vllmA/bin/python" -m pip --version > /dev/null 2>&1
uv pip freeze --python "$A" 2>/dev/null | grep '==' > "$OUT/constraints.txt"
step lmcache_install uv pip install --python "$A" lmcache -c "$OUT/constraints.txt"
if [ $? -ne 0 ]; then step lmcache_install_nodeps uv pip install --python "$A" --no-deps lmcache; fi
step lmcache_version "$A" -c "import importlib.metadata as m; print('lmcache', m.version('lmcache')); print(m.requires('lmcache'))"
uv pip freeze --python "$A" 2>/dev/null > "$OUT/vllmA_after_lmcache.freeze"
diff <(grep -E '^(torch|vllm|transformers)==' "$OUT/constraints.txt") <(grep -E '^(torch|vllm|transformers)==' "$OUT/vllmA_after_lmcache.freeze") > "$OUT/pins_changed.diff" 2>&1
step lmcache_layout "$A" -c "
import lmcache, pkgutil, os
print('package dir', os.path.dirname(lmcache.__file__))
print([m.name for m in pkgutil.iter_modules(lmcache.__path__)])
import lmcache.integration as i; print(os.listdir(os.path.dirname(i.__file__)))
"
( cd "$(dirname "$A")/.." && grep -rhoE "kv_connector[^,)]{0,60}|class [A-Za-z]*Connector[A-Za-z]*" lib/python3.11/site-packages/lmcache lib/python3.11/site-packages/vllm/distributed/kv_transfer 2>/dev/null | sort | uniq -c | sort -rn | head -40 ) > "$OUT/connector_names.txt"
step lmcache_smoke timeout 1200 "$A" bench/smoke_lmcache.py
grep '^RESULT' "$OUT/lmcache_smoke.log" | sed 's/^/   lmcache: /' | tee -a "$SUM"
grep -iE "error|Traceback|not found|unknown|unsupported" "$OUT/lmcache_smoke.log" | tail -6 | sed 's/^/   lmcache smoke: /' >> "$SUM"
echo "DONE $(date -Is)" | tee -a "$SUM"
