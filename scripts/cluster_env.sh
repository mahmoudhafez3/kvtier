# Source me from sbatch scripts: shared paths for Almesbar jobs. No credentials, no hard-coded user id.
export KV_BASE="${KV_BASE:-/dpc/teach0030/${USER%@*}}"   # project space on the parallel filesystem
export KV_ENVS="$KV_BASE/envs"                           # virtual environments (persistent)
export UV_CACHE_DIR="$KV_BASE/.cache/uv"
export PIP_CACHE_DIR="$KV_BASE/.cache/pip"
export HF_HOME="$KV_BASE/hf"                             # model weights cache
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false
