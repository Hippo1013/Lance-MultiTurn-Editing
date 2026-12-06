#!/usr/bin/env bash
# Run one TP2 x PP2 model replica across two two-GPU hosts.
# Start the same script once on each host, with node ranks 0 and 1.
set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo "Usage: $0 NODE_RANK MASTER_ADDR RUN_ROOT" >&2
  exit 2
fi
node_rank=$1
master_addr=$2
run_root=$3
[[ "$node_rank" == 0 || "$node_rank" == 1 ]] || exit 2
python_bin=${PYTHON_BIN:-/media/datasets/lihaoran/chs/conda/envs/lance/bin/python}
model_path=${MODEL_PATH:-/media/datasets/lihaoran/chs/model/gemma-4-31B-it}
host_root="$run_root/hosts/a800_$node_rank"
mkdir -p "$host_root"
[[ ! -e "$host_root/server.log" ]] || { echo "Refusing to overwrite existing server log" >&2; exit 2; }
task_tmp=$(mktemp -d /tmp/umm-vllm-multinode.XXXXXX)
printf '%s\n' "$task_tmp" > "$host_root/temp-directory.txt"
trap 'rm -rf -- "$task_tmp"' EXIT
export TMPDIR="$task_tmp" XDG_CACHE_HOME="$task_tmp/cache"
export TRITON_CACHE_DIR="$task_tmp/triton" TORCHINDUCTOR_CACHE_DIR="$task_tmp/inductor"
export CUDA_CACHE_PATH="$task_tmp/cuda" VLLM_CACHE_ROOT="$task_tmp/vllm"
export FLASHINFER_WORKSPACE_BASE="$task_tmp/flashinfer" TORCH_EXTENSIONS_DIR="$task_tmp/torch-extensions"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=4
export VLLM_HOST_IP=${VLLM_HOST_IP:?Set the current host private IP}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0}
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,P2P
export NCCL_DEBUG_FILE="$host_root/nccl-server.%h.%p.log"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?Bind the two verified GPU UUIDs}
hostname > "$host_root/hostname.txt"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv > "$host_root/gpus-before.csv"
printf '%s\n' "$$" > "$host_root/launcher.pid"
args=(
  -m vllm.entrypoints.cli.main serve "$model_path"
  --served-model-name multinode-gemma31b
  --tensor-parallel-size 2 --pipeline-parallel-size 2
  --distributed-executor-backend mp --nnodes 2 --node-rank "$node_rank"
  --master-addr "$master_addr" --master-port "${MASTER_PORT:-38271}"
  --dtype bfloat16 --max-model-len 8192 --max-num-seqs 1
  --max-num-batched-tokens 4096 --kv-cache-memory-bytes 4294967296
  --limit-mm-per-prompt '{"image":8,"video":0}'
  --enforce-eager
)
if [[ "$node_rank" == 0 ]]; then
  args+=(--host 127.0.0.1 --port "${API_PORT:-38272}")
else
  args+=(--headless)
fi
printf '%q ' "$python_bin" "${args[@]}" > "$host_root/command.txt"
printf '\n' >> "$host_root/command.txt"
set +e
"$python_bin" "${args[@]}" > "$host_root/server.log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" > "$host_root/server.pid"
trap 'kill -TERM "$server_pid" 2>/dev/null || true' TERM INT
wait "$server_pid"
result=$?
if kill -0 "$server_pid" 2>/dev/null; then
  wait "$server_pid"
  result=$?
fi
printf '%s\n' "$result" > "$host_root/server.exit"
exit "$result"
