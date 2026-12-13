#!/bin/bash
# Remove optional NIXL/CUDA-13 packages that LMCache 0.5.0 dragged in (vLLM 0.19.1 tries to load nixl_ep and fails on them),
# then run the LMCache CPU-tier smoke test. Requires 04_lmcache.sbatch to have installed lmcache 0.5.0.
#SBATCH --job-name=kv_lmc2
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=lmc2_%j.out
set +e
cd "$SLURM_SUBMIT_DIR" || exit 1
source scripts/cluster_env.sh
export PATH="$HOME/.local/bin:$PATH"
OUT="results/raw/m0_lmc2_${SLURM_JOB_ID}"; mkdir -p "$OUT"; SUM="$OUT/summary.txt"; : > "$SUM"
module purge >/dev/null 2>&1; module load gcc/9.4 cuda/12.6 >/dev/null 2>&1
A="$KV_ENVS/vllmA/bin/python"
# Slurm's default TMPDIR contains the login id and exceeds the 107-char AF_UNIX path limit used by LMCache's ZMQ sockets
export TMPDIR="/tmp/kv$SLURM_JOB_ID"; mkdir -p "$TMPDIR"
export PYTHONHASHSEED=0
uv pip freeze --python "$A" 2>/dev/null | grep -iE "^(nixl|cupy|cuda-|nvidia-.*cu13)" > "$OUT/removed.txt"
uv pip uninstall --python "$A" $(grep -ioE "^[a-z0-9_.-]+" "$OUT/removed.txt" | grep -iE "^(nixl|cupy)") > "$OUT/uninstall.log" 2>&1
"$A" -c "import vllm, torch; print(vllm.__version__, torch.__version__)" 2>&1 | tail -1 | tee -a "$SUM"
timeout 1200 "$A" bench/smoke_lmcache.py > "$OUT/smoke.log" 2>&1; echo "smoke rc=$?" | tee -a "$SUM"
grep '^RESULT' "$OUT/smoke.log" | tee -a "$SUM"
grep -E "ERROR|Error" "$OUT/smoke.log" | sed 's/.*\] //' | cut -c1-250 | tail -8 | tee -a "$SUM"
grep -iE "LMCache (INFO|WARNING)" "$OUT/smoke.log" | cut -c1-250 | tail -15 >> "$SUM"
uv pip freeze --python "$A" 2>/dev/null > "$OUT/final.freeze"
echo "DONE $(date -Is)" | tee -a "$SUM"
