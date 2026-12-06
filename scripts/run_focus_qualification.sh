#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 2 ]] || { echo 'Usage: run_focus_qualification.sh OUTPUT GPU_UUID [qualification options]' >&2; exit 2; }
output=$1
gpu_uuid=$2
shift 2
[[ "$gpu_uuid" == GPU-* ]] || exit 2
task_root=/media/datasets/lihaoran/chs
runtime=$(cd "$(dirname "$0")/.." && pwd)
[[ ! -e "$output" ]] || { echo 'Fresh qualification output required' >&2; exit 2; }
[[ $(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | awk -v uuid="$gpu_uuid" '$0==uuid {n++} END {print n+0}') == 0 ]] || exit 2
task_tmp=$(mktemp -d /tmp/umm-focus-qualification.XXXXXX)
compat="$task_root/exp0_attention/Lance-infer-on-EdiVal/runtime/multinode_gemma31b_20261029_v1"
export LD_LIBRARY_PATH="$compat/compat-libs/usr/lib/x86_64-linux-gnu:$compat/rdma-libs/usr/lib/x86_64-linux-gnu:$compat/rdma-libs/usr/lib/x86_64-linux-gnu/libibverbs:${LD_LIBRARY_PATH:-}"
cleanup() {
  result=$?
  rm -rf -- "$task_tmp"
  if [[ $(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | awk -v uuid="$gpu_uuid" '$0==uuid {n++} END {print n+0}') == 0 ]]; then
    tmux send-keys -t 0:0.0 "cd /media/damoxing/tangzecong && LD_LIBRARY_PATH='$LD_LIBRARY_PATH' BURN_STEPS=2000 BURN_BATCH=8 BURN_CUTOFF_LEN=4096 BURN_IMAGE_PIXELS=1572864 BURN_LORA_RANK=128 bash ./llamafactory_burn.sh 0" C-m
  fi
  exit "$result"
}
trap cleanup EXIT
export TMPDIR="$task_tmp" XDG_CACHE_HOME="$task_tmp/cache" TRITON_CACHE_DIR="$task_tmp/triton"
export TORCHINDUCTOR_CACHE_DIR="$task_tmp/inductor" CUDA_CACHE_PATH="$task_tmp/cuda"
export VLLM_CACHE_ROOT="$task_tmp/vllm" TORCH_EXTENSIONS_DIR="$task_tmp/extensions"
export CUDA_VISIBLE_DEVICES="$gpu_uuid" PYTHONPATH="$runtime/src" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 VLLM_NO_USAGE_STATS=1
"$task_root/conda/envs/lance/bin/python" "$runtime/scripts/qualify_quality_focus.py" --output "$output" "$@"
