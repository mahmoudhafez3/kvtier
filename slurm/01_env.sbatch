#!/bin/bash
# Milestone 0, step 2: build candidate software stacks and find out which one runs on a V100 (sm_70).
# Builds: torch27 (plain PyTorch for benchmarks), vllmA (latest vLLM < 0.20 + LMCache attempt),
#         vllmB (vLLM 0.10.2), vllmC (vLLM 0.9.2, V0/xformers path).
# For each vLLM env it tries attention backends until one serves Qwen2.5-1.5B and prints a cold/warm latency.
#
#   sbatch slurm/01_env.sbatch                      (from the repository root on /dpc)
#   cat results/raw/m0_env_<jobid>/summary.txt      (one PASS/FAIL line per step; paste this back)
#
#SBATCH --job-name=kv_env
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=env_%j.out

set +e
cd "$SLURM_SUBMIT_DIR" || exit 1
source scripts/cluster_env.sh
OUT="results/raw/m0_env_${SLURM_JOB_ID}"
mkdir -p "$OUT" "$KV_ENVS" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$HF_HOME"
SUM="$OUT/summary.txt"; : > "$SUM"

step() {  # step <name> <command...>: run, log to $OUT/<name>.log, record PASS/FAIL
  local name=$1; shift; local t0=$(date +%s)
  "$@" > "$OUT/$name.log" 2>&1; local rc=$?
  printf '%s %s rc=%s secs=%s\n' "$([ $rc -eq 0 ] && echo PASS || echo FAIL)" "$name" "$rc" "$(( $(date +%s) - t0 ))" | tee -a "$SUM"
  return $rc
}

module purge > "$OUT/modules.log" 2>&1
module load gcc/9.4 cuda/12.6 miniconda/3 >> "$OUT/modules.log" 2>&1
module list >> "$OUT/modules.log" 2>&1
{ hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; python --version; which python; } > "$OUT/node.log" 2>&1

step uv_install python -m pip install --user --upgrade uv
export PATH="$HOME/.local/bin:$PATH"
step uv_version uv --version

mkenv() {  # mkenv <name> <python-version>
  uv venv --python "$2" "$KV_ENVS/$1" || uv venv --python "$(which python)" "$KV_ENVS/$1"
}
pyof() { echo "$KV_ENVS/$1/bin/python"; }
pipin() { local n=$1; shift; uv pip install --python "$(pyof $n)" "$@"; }

# ---- plain PyTorch (benchmarks, restore-engine tests): the PyPI default build for 2.7.1 targets CUDA 12.6 ----
step torch27_venv mkenv torch27 3.11
step torch27_install pipin torch27 torch==2.7.1 numpy
step torch27_smoke "$(pyof torch27)" bench/smoke_torch.py

# ---- vLLM candidates ----
try_env() {  # try_env <env> <pip spec> <candidate settings...>   (each candidate = space-separated VAR=val pairs or "-")
  local name=$1 spec=$2; shift 2
  step ${name}_venv mkenv $name 3.11 || return
  step ${name}_install pipin $name "$spec" || return
  step ${name}_freeze uv pip freeze --python "$(pyof $name)"
  cp "$OUT/${name}_freeze.log" "$OUT/${name}.freeze"
  step ${name}_torch "$(pyof $name)" bench/smoke_torch.py
  local i=0 cand
  for cand in "$@"; do
    i=$((i+1))
    local envs=""; [ "$cand" != "-" ] && envs="$cand"
    step ${name}_run${i} env $envs timeout 600 "$(pyof $name)" bench/smoke_vllm.py
    if grep -q '^RESULT' "$OUT/${name}_run${i}.log"; then
      echo "   [$name] settings='$cand'  $(grep '^RESULT' "$OUT/${name}_run${i}.log")" | tee -a "$SUM"
      step ${name}_nocache env $envs timeout 600 "$(pyof $name)" bench/smoke_vllm.py --no-prefix-cache
      grep '^RESULT' "$OUT/${name}_nocache.log" | sed "s/^/   [$name] no-prefix-cache: /" | tee -a "$SUM"
      return 0
    fi
    grep -iE "error|not supported|no kernel image|backend" "$OUT/${name}_run${i}.log" | tail -4 | sed "s/^/   [$name run$i] /" >> "$SUM"
  done
  return 1
}

try_env vllmA "vllm<0.20" "-" "VLLM_ATTENTION_BACKEND=TRITON_ATTN" "VLLM_ATTENTION_BACKEND=XFORMERS" "VLLM_ATTENTION_BACKEND=FLEX_ATTENTION"

# LMCache on top of vllmA, constrained to the already-resolved vLLM/torch pins so it cannot swap them
step vllmA_lmcache pipin vllmA lmcache -c "$OUT/vllmA.freeze"
step vllmA_lmcache_import "$(pyof vllmA)" -c "import lmcache, importlib.metadata as m; print('lmcache', m.version('lmcache'))"

try_env vllmB "vllm==0.10.2" "-" "VLLM_ATTENTION_BACKEND=XFORMERS" "VLLM_ATTENTION_BACKEND=TRITON_ATTN_VLLM_V1"
try_env vllmC "vllm==0.9.2" "VLLM_USE_V1=0 VLLM_ATTENTION_BACKEND=XFORMERS" "VLLM_USE_V1=0" "-"

echo "DONE $(date -Is)" | tee -a "$SUM"
