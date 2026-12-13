#!/bin/bash
# Build and run native/restore_engine on one node's local disk, for both models' KV bytes per token.
#   sbatch slurm/15_restore_engine.sbatch
#SBATCH --job-name=kv_restore
#SBATCH --account=teach0030
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=restore_%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
module purge >/dev/null 2>&1; module load gcc/9.4 cuda/12.6 >/dev/null 2>&1
OUT="results/raw/restore_${SLURM_JOB_ID}"; mkdir -p "$OUT"
DIR="/tmp/kv$SLURM_JOB_ID"; mkdir -p "$DIR"
g++ -O2 -std=c++17 -pthread native/restore_engine/restore.cpp -o "$DIR/restore" -I"$CUDA_HOME/include" -L"$CUDA_HOME/lib64" -lcudart
{ hostname; date -Is; g++ --version | head -1; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; df -T /tmp | tail -1; } > "$OUT/env.txt"
for BPT in 28672 196608; do                       # Qwen2.5-1.5B, Qwen1.5-1.8B
  for TOK in 2048 8192; do
    numactl --cpunodebind=0 --membind=0 "$DIR/restore" "$DIR" --bytes-per-token $BPT --tokens $TOK > "$OUT/restore_b${BPT}_t${TOK}.csv"
  done
done
rm -rf "$DIR"
echo "DONE $(date -Is)"
