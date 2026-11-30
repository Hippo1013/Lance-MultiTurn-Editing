#!/usr/bin/env bash
# One exp1 Lance worker on its planned GPU (A100), restarted after crashes.
# Usage: exp1_lance_worker.sh RUN_DIR WORKER [run options]
set -uo pipefail
[[ $# -ge 2 ]] || { echo 'Usage: exp1_lance_worker.sh RUN_DIR WORKER [run options]' >&2; exit 2; }
run=$1
worker=$2
shift 2
repo=$(cd "$(dirname "$0")/.." && pwd)
root=/home/chs/umm_image_edit
py=$root/envs/quality-judge/bin/python
log_dir=$run/workers/w$worker
mkdir -p "$log_dir"
uuid=$("$py" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["workers"][int(sys.argv[2])]["gpu_uuid"])' \
  "$run/plan.json" "$worker") || exit 2
task_tmp=$(mktemp -d "/tmp/umm-exp1-lance-w$worker.XXXXXX")
trap 'rm -rf -- "$task_tmp"' EXIT
export TMPDIR="$task_tmp" XDG_CACHE_HOME="$task_tmp/cache" TRITON_CACHE_DIR="$task_tmp/triton"
export TORCHINDUCTOR_CACHE_DIR="$task_tmp/inductor" CUDA_CACHE_PATH="$task_tmp/cuda"
export VLLM_CACHE_ROOT="$task_tmp/vllm" TORCH_EXTENSIONS_DIR="$task_tmp/extensions"
export FLASHINFER_WORKSPACE_BASE="$task_tmp/flashinfer"
export LD_LIBRARY_PATH="$root/tools/cuda-compat/compat:$root/envs/quality-judge/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONPATH="$repo/src" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost

gpu_busy() {
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -qx "$uuid"
}

args=("$@")
restarts=0
while :; do
  waited=0
  while gpu_busy; do
    (( waited >= 600 )) && { echo "$(date -Is) GPU $uuid still busy; not starting" >> "$log_dir/worker.log"; exit 4; }
    sleep 15; waited=$((waited + 15))
  done
  echo "$(date -Is) start worker $worker on $uuid (restart $restarts)" >> "$log_dir/worker.log"
  "$py" -B -u "$repo/scripts/exp1_lance.py" run --output "$run" --worker "$worker" "${args[@]}" >> "$log_dir/worker.log" 2>&1
  code=$?
  # Retry flags apply to the first start only; a crash must not loop on the same unit.
  kept=()
  for a in "${args[@]}"; do [[ $a == --retry-failed || $a == --retry-paused ]] || kept+=("$a"); done
  args=("${kept[@]}")
  echo "$(date -Is) worker $worker exited $code" >> "$log_dir/worker.log"
  [[ $code == 0 || $code == 3 ]] && exit "$code"
  restarts=$((restarts + 1))
  echo "{\"time\":\"$(date -Is)\",\"exit\":$code,\"restart\":$restarts}" >> "$log_dir/restarts.jsonl"
  (( restarts >= 8 )) && exit "$code"
  sleep 30
done
