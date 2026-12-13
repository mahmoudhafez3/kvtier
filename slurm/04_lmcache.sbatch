#!/bin/bash
# Find an LMCache release whose vLLM-v1 adapter imports under vllm 0.19.1, then run the CPU-tier smoke test.
# 0.5.9 (installed by 03) no longer ships lmcache.integration.vllm.vllm_v1_adapter, which vLLM's LMCacheConnectorV1 imports.
#SBATCH --job-name=kv_lmc
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=lmc_%j.out
set +e
cd "$SLURM_SUBMIT_DIR" || exit 1
source scripts/cluster_env.sh
export PATH="$HOME/.local/bin:$PATH"
OUT="results/raw/m0_lmc_${SLURM_JOB_ID}"; mkdir -p "$OUT"; SUM="$OUT/summary.txt"; : > "$SUM"
module purge >/dev/null 2>&1; module load gcc/9.4 cuda/12.6 >/dev/null 2>&1
A="$KV_ENVS/vllmA/bin/python"
uv pip freeze --python "$A" 2>/dev/null | grep '==' > "$OUT/before.freeze"
FOUND=""
grep -E "^(torch|torchvision|torchaudio|vllm|transformers|tokenizers|numpy|triton)==" "$OUT/before.freeze" > "$OUT/overrides.txt"
for v in 0.5.5 0.5.0 0.4.3 0.3.12 0.3.9; do
  uv pip install --python "$A" --override "$OUT/overrides.txt" "lmcache==$v" > "$OUT/install_$v.log" 2>&1 || { echo "FAIL install $v" | tee -a "$SUM"; continue; }
  if "$A" -c "import lmcache.integration.vllm.vllm_v1_adapter" > "$OUT/import_$v.log" 2>&1; then
    echo "PASS adapter import lmcache==$v" | tee -a "$SUM"; FOUND=$v; break
  else
    echo "FAIL adapter import lmcache==$v: $(tail -1 "$OUT/import_$v.log" | cut -c1-200)" | tee -a "$SUM"
  fi
done
[ -z "$FOUND" ] && { echo "NO LMCache version works" | tee -a "$SUM"; exit 1; }
uv pip freeze --python "$A" 2>/dev/null | grep '==' > "$OUT/after.freeze"
diff "$OUT/before.freeze" "$OUT/after.freeze" > "$OUT/pins_changed.diff"
timeout 1200 "$A" bench/smoke_lmcache.py > "$OUT/smoke.log" 2>&1; echo "smoke rc=$?" | tee -a "$SUM"
grep '^RESULT' "$OUT/smoke.log" | tee -a "$SUM"
grep -iE "error|Traceback|ModuleNotFound" "$OUT/smoke.log" | tail -6 | cut -c1-300 | tee -a "$SUM"
echo "DONE $(date -Is)" | tee -a "$SUM"
