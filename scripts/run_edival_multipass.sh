#!/usr/bin/env bash
set -euo pipefail
runtime=$(cd -- "$(dirname -- "$0")/.." && pwd)
gpu=$1
shift
scratch=$(mktemp -d /tmp/umm-edival-multipass-worker.XXXXXX)
export TMPDIR="$scratch" XDG_CACHE_HOME="$scratch/cache" VLLM_CACHE_ROOT="$scratch/vllm"
export TORCHINDUCTOR_CACHE_DIR="$scratch/inductor" TRITON_CACHE_DIR="$scratch/triton" MPLCONFIGDIR="$scratch/matplotlib"
export CUDA_VISIBLE_DEVICES="$gpu" CUDA_HOME=/usr/local/cuda-13.0
export LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat:/home/chs/conda/envs/lance/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$runtime/src" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cleanup() {
  code=$?
  rm -rf -- "$scratch"
  # Burn switching is owned by the outer lifecycle; this script never kills unknown processes.
  exit "$code"
}
trap cleanup EXIT
/home/chs/conda/envs/lance/bin/python -B "$runtime/scripts/edival_multipass.py" "$@"
