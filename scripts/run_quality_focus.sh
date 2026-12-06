#!/usr/bin/env bash
# Run one prepared Lance worker alongside the already resident Qwen service.
set -euo pipefail
[[ $# -ge 3 ]] || { echo 'Usage: run_quality_focus.sh OUTPUT RUN_ID GPU_UUID [run options]' >&2; exit 2; }
output=$1
run_id=$2
gpu_uuid=$3
shift 3
[[ "$gpu_uuid" == GPU-* && "$gpu_uuid" != *,* ]] || exit 2
[[ -f "$output/plan.json" ]] || { echo 'Prepare the output plan first' >&2; exit 2; }
task_root=/media/datasets/lihaoran/chs
runtime=$(cd "$(dirname "$0")/.." && pwd)
task_tmp=$(mktemp -d /tmp/umm-quality-focus.XXXXXX)
trap 'rm -rf -- "$task_tmp"' EXIT
compat="$task_root/exp0_attention/Lance-infer-on-EdiVal/runtime/multinode_gemma31b_20261029_v1"
export LD_LIBRARY_PATH="$compat/compat-libs/usr/lib/x86_64-linux-gnu:$compat/rdma-libs/usr/lib/x86_64-linux-gnu:$compat/rdma-libs/usr/lib/x86_64-linux-gnu/libibverbs:${LD_LIBRARY_PATH:-}"
export TMPDIR="$task_tmp" XDG_CACHE_HOME="$task_tmp/cache" TRITON_CACHE_DIR="$task_tmp/triton"
export TORCHINDUCTOR_CACHE_DIR="$task_tmp/inductor" CUDA_CACHE_PATH="$task_tmp/cuda"
export VLLM_CACHE_ROOT="$task_tmp/vllm" TORCH_EXTENSIONS_DIR="$task_tmp/extensions"
export CUDA_VISIBLE_DEVICES="$gpu_uuid" PYTHONPATH="$runtime/src" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 VLLM_NO_USAGE_STATS=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
# Qwen owns processes on this GPU too; burn restoration belongs to the operator
# after BOTH services exit, never to this per-worker cleanup trap.
"$task_root/conda/envs/lance/bin/python" "$runtime/scripts/quality_focus.py" run \
    --output "$output" --run-id "$run_id" "$@"
