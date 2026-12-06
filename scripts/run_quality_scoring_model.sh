#!/usr/bin/env bash
# One TP4/PP1 selector replica across the two approved two-GPU instances.
set -euo pipefail
[[ $# == 3 ]] || { echo 'Usage: run_quality_scoring_model.sh NODE_RANK MASTER_ADDR OUTPUT' >&2; exit 2; }
node_rank=$1
master_addr=$2
run_root=$3
[[ "$node_rank" == 0 || "$node_rank" == 1 ]] || exit 2
task_root=/media/datasets/lihaoran/chs
python_bin=${PYTHON_BIN:-$task_root/conda/envs/quality-focus-vlm/bin/python}
model_path=${MODEL_PATH:-$task_root/model/Qwen3.8-Flash-Next-FP8}
host_root="$run_root/hosts/a800_$node_rank"
mkdir -p "$host_root"
[[ ! -e "$host_root/server.log" ]] || { echo 'Existing launch evidence; use a new directory' >&2; exit 2; }
task_tmp=$(mktemp -d /tmp/umm-focus-vlm.XXXXXX)
printf '%s\n' "$task_tmp" > "$host_root/temp-directory.txt"
trap 'rm -rf -- "$task_tmp"' EXIT
export TMPDIR="$task_tmp" XDG_CACHE_HOME="$task_tmp/cache"
export TRITON_CACHE_DIR="$task_tmp/triton" TORCHINDUCTOR_CACHE_DIR="$task_tmp/inductor"
export CUDA_CACHE_PATH="$task_tmp/cuda" VLLM_CACHE_ROOT="$task_tmp/vllm"
export FLASHINFER_WORKSPACE_BASE="$task_tmp/flashinfer" TORCH_EXTENSIONS_DIR="$task_tmp/extensions"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?Bind both verified GPU UUIDs on this instance}
export VLLM_HOST_IP=${VLLM_HOST_IP:?Set this instance RDMA/bootstrap IP}
export NCCL_SOCKET_IFNAME=eth0 GLOO_SOCKET_IFNAME=eth0
export NCCL_NET=IB NCCL_IB_HCA='^mlx5_0' NCCL_IB_ADDR_RANGE=25.190.0.0/16 IBV_DRIVERS=mlx5
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,P2P
export NCCL_DEBUG_FILE="$host_root/nccl.%h.%p.log"
compat="$task_root/exp0_attention/Lance-infer-on-EdiVal/runtime/multinode_gemma31b_20261029_v1"
export LD_LIBRARY_PATH="$compat/compat-libs/usr/lib/x86_64-linux-gnu:$compat/rdma-libs/usr/lib/x86_64-linux-gnu:$compat/rdma-libs/usr/lib/x86_64-linux-gnu/libibverbs:${LD_LIBRARY_PATH:-}"
args=(-m vllm.entrypoints.cli.main serve "$model_path"
  --served-model-name qwen38
  --tensor-parallel-size 4 --pipeline-parallel-size 1
  --enable-expert-parallel --all2all-backend naive
  --distributed-executor-backend mp --nnodes 2 --node-rank "$node_rank"
  --master-addr "$master_addr" --master-port "${MASTER_PORT:-38371}"
  --dtype bfloat16 --moe-backend marlin --engram-config '{"cpu_offload":true}'
  --gpu-memory-utilization 0.80
  --kv-cache-dtype bfloat16 --attention-config '{"indexer_kv_dtype":"bf16"}'
  --max-model-len 32768 --max-num-seqs 24 --max-num-batched-tokens 8192
  --limit-mm-per-prompt '{"image":12,"video":0}'
  --mm-processor-kwargs '{"max_pixels":1048576}' --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking":false}' --no-enable-prefix-caching --enforce-eager)
if [[ "$node_rank" == 0 ]]; then
  args+=(--host 127.0.0.1 --port "${API_PORT:-38372}")
else
  args+=(--headless)
fi
hostname > "$host_root/hostname.txt"
"$python_bin" -c 'import importlib.metadata as m,json,sys; print(json.dumps({"python":sys.version,"packages":{n:m.version(n) for n in ["vllm","torch","transformers","huggingface_hub"]}}))' > "$host_root/packages.json"
sha256sum "$0" > "$host_root/launcher.sha256"
nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv > "$host_root/gpus-before.csv"
printf '%s\n' "$$" > "$host_root/launcher.pid"
printf '%q ' "$python_bin" "${args[@]}" > "$host_root/command.txt"
printf '\n' >> "$host_root/command.txt"
"$python_bin" "${args[@]}" > "$host_root/server.log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" > "$host_root/server.pid"
trap 'kill -TERM "$server_pid" 2>/dev/null || true' TERM INT
set +e
wait "$server_pid"
result=$?
printf '%s\n' "$result" > "$host_root/server.exit"
exit "$result"
