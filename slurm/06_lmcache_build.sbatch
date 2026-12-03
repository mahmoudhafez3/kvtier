#!/bin/bash
# Build LMCache's compiled kernels (lmcache.c_ops) for sm_70 / CUDA 12.6 from the 0.5.0 sdist (the wheel's kernels need
# libcudart.so.13 and fall back to slow PyTorch copies), then compare restore throughput: wheel fallback vs built kernels,
# CPU tier and disk tier. Self-correcting: each stage logs PASS/FAIL and later stages still run.
#SBATCH --job-name=kv_lmcb
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=lmcb_%j.out
set +e
cd "$SLURM_SUBMIT_DIR" || exit 1
source scripts/cluster_env.sh
export PATH="$HOME/.local/bin:$PATH"
OUT="results/raw/m0_lmcb_${SLURM_JOB_ID}"; mkdir -p "$OUT"; SUM="$OUT/summary.txt"; : > "$SUM"
module purge >/dev/null 2>&1; module load gcc/9.4 cuda/12.6 >/dev/null 2>&1
A="$KV_ENVS/vllmA/bin/python"
export TMPDIR="/tmp/kv$SLURM_JOB_ID"; mkdir -p "$TMPDIR"; export PYTHONHASHSEED=0
step() { local n=$1; shift; local t0=$(date +%s); "$@" > "$OUT/$n.log" 2>&1; local rc=$?
  printf '%s %s rc=%s secs=%s\n' "$([ $rc -eq 0 ] && echo PASS || echo FAIL)" "$n" "$rc" "$(( $(date +%s)-t0 ))" | tee -a "$SUM"; return $rc; }
smoke() { # name, extra args
  local n=$1; shift
  step "smoke_$n" timeout 1200 "$A" bench/smoke_lmcache.py "$@"
  grep '^RESULT' "$OUT/smoke_$n.log" | sed "s/^/   $n: /" | tee -a "$SUM"
  sed 's/\x1b\[[0-9;]*m//g' "$OUT/smoke_$n.log" | grep -E "Retrieved|Stored" | sed 's/.*\] //' | cut -c1-200 | tail -4 | sed "s/^/   $n: /" >> "$SUM"
}
nvcc --version > "$OUT/nvcc.log" 2>&1; which nvcc >> "$OUT/nvcc.log"
# 0. baseline: wheel as installed (PyTorch-fallback copies)
smoke wheel_cpu --mode cpu
smoke wheel_disk --mode disk --disk-path "/tmp/kvlmc_$SLURM_JOB_ID"
# 1. build from sdist
URL=$(curl -sL https://pypi.org/pypi/lmcache/0.5.0/json | python3 -c "import sys,json; print([u['url'] for u in json.load(sys.stdin)['urls'] if u['packagetype']=='sdist'][0])")
mkdir -p "$TMPDIR/src" && curl -sL "$URL" -o "$TMPDIR/src/lmcache.tar.gz" && tar xzf "$TMPDIR/src/lmcache.tar.gz" -C "$TMPDIR/src"
SRC=$(ls -d "$TMPDIR"/src/lmcache-*/ | head -1); echo "src=$SRC" >> "$SUM"
ls "$SRC" > "$OUT/sdist_layout.txt"; grep -n -iE "cuda|BUILD_WITH|arch|ext_modules" "$SRC/setup.py" 2>/dev/null | head -40 > "$OUT/setup_py_cuda_lines.txt"
uv pip freeze --python "$A" 2>/dev/null | grep '==' > "$OUT/before.freeze"
uv pip install --python "$A" setuptools wheel ninja packaging setuptools_scm > "$OUT/build_deps.log" 2>&1
export CUDA_HOME="$(dirname "$(dirname "$(which nvcc)")")" TORCH_CUDA_ARCH_LIST="7.0" MAX_JOBS=16
for tag in "" "BUILD_WITH_HIP=0" ; do
  step build "$A" -m pip --version >/dev/null 2>&1
  step build_sdist env $tag uv pip install --python "$A" --no-deps --no-build-isolation --reinstall-package lmcache "$SRC"
  [ $? -eq 0 ] && break
done
step c_ops_import "$A" -c "import lmcache.c_ops as c; print('c_ops ok', c.__file__)"
if [ $? -eq 0 ]; then
  smoke built_cpu --mode cpu
  smoke built_disk --mode disk --disk-path "/tmp/kvlmc_$SLURM_JOB_ID"
else
  echo "c_ops unavailable; restoring wheel" | tee -a "$SUM"
  uv pip install --python "$A" --no-deps --reinstall-package lmcache "lmcache==0.5.0" > "$OUT/restore_wheel.log" 2>&1
fi
uv pip freeze --python "$A" 2>/dev/null | grep '==' > "$OUT/after.freeze"; diff "$OUT/before.freeze" "$OUT/after.freeze" > "$OUT/pins_changed.diff"
echo "DONE $(date -Is)" | tee -a "$SUM"
