#!/usr/bin/env bash
# Owned worker lifecycle; the existing burn panes and monitors are retained.
set -euo pipefail
runtime=$1
root=$2
gpu=$3
host_alias=$4
work="$root/workers/gpu$gpu"
mkdir -p "$work"
scratch=$(mktemp -d /tmp/umm-imug-gpu.XXXXXX)
cleanup() {
  rc=$?
  trap - EXIT
  # Backend.close handles model children. Never start burn over a residual task.
  for attempt in $(seq 1 12); do
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$used" -lt 256 ] && break
    sleep 2
  done
  if [ "$used" -lt 256 ]; then
    burn=/media/damoxing/tangzecong/llamafactory_burn.sh
    [ "$host_alias" = a800_1 ] && burn=/home/chs/tools/gpu-burn/llamafactory_burn.sh
    tmux send-keys -t "$gpu:0.0" "BURN_STEPS=2000 BURN_BATCH=8 BURN_CUTOFF_LEN=4096 BURN_IMAGE_PIXELS=1572864 BURN_LORA_RANK=128 bash $burn $gpu" C-m
    printf 'burn_restore_requested\n' > "$work/lifecycle.txt"
  else
    printf 'residual_gpu_memory_mib=%s; burn_not_started\n' "$used" > "$work/lifecycle.txt"
  fi
  rm -rf -- "$scratch"
  exit "$rc"
}
trap cleanup EXIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$runtime/src"
export TMPDIR="$scratch" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor" TRITON_CACHE_DIR="$scratch/triton"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
/home/chs/conda/envs/lance/bin/python -B -u -m lance_mice.imug_worker --root "$root" --work "$work" --gpu "$gpu"
