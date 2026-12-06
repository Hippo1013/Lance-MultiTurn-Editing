#!/usr/bin/env bash
# Run only after the corresponding authorized burn has stopped and the GPU is free.
set -Eeuo pipefail
mode=${1:?bare or chat}
gpu=${2:?GPU index}
output=${3:?experiment output directory}
[[ "$mode" = bare || "$mode" = chat ]]
[[ "$gpu" = 0 || "$gpu" = 1 ]]
runtime=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=/home/chs/conda/envs/lance/bin/python
scratch=$(mktemp -d /tmp/umm-custom10-worker.XXXXXX)
export TMPDIR="$scratch" TRITON_CACHE_DIR="$scratch/triton" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$runtime/src"
cleanup() {
  code=$?
  trap - EXIT
  rm -rf -- "$scratch"
  # The exited Python owns its children; a surviving GPU process requires inspection.
  if "$python" -B - "$gpu" <<'PY'
import subprocess,sys
gpu_uuid=subprocess.check_output(['nvidia-smi','-i',sys.argv[1],'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
raise SystemExit(1 if any(line.split(',')[0].strip()==gpu_uuid for line in processes.splitlines()) else 0)
PY
  then
    tmux send-keys -t "${gpu}:0.0" "cd /media/damoxing/tangzecong && BURN_STEPS=2000 BURN_BATCH=8 BURN_CUTOFF_LEN=4096 BURN_IMAGE_PIXELS=1572864 BURN_LORA_RANK=128 bash ./llamafactory_burn.sh $gpu" C-m
    restored=true
  else
    restored=false
    echo 'GPU still has a compute process; burn restoration requires inspection' >&2
  fi
  "$python" -B - "$output" "$mode" "$code" "$restored" <<'PY'
import json,sys,time
from pathlib import Path
path=Path(sys.argv[1])/f'worker-exit-{sys.argv[2]}.json'
path.write_text(json.dumps(dict(exit_code=int(sys.argv[3]),burn_restart_sent=sys.argv[4]=='true',time=time.time())))
PY
  exit "$code"
}
trap cleanup EXIT
cd "$runtime"
"$python" -B scripts/custom10_eval.py run --output "$output" --protocol "$mode" --gpus "$gpu"
"$python" -B scripts/custom10_eval.py validate --output "$output" --protocol "$mode" > "$output/validation-$mode.json"
