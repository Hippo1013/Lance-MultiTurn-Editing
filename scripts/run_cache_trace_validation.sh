#!/usr/bin/env bash
# Validation only; invoke on an idle, explicitly identified GPU0.
set -Eeuo pipefail
runtime=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
output=${1:?validation output}
uuid=${2:?GPU0 UUID}
expected_host=${3:?hostname}
python=/media/datasets/lihaoran/chs/conda/envs/lance/bin/python
[[ $(hostname) == "$expected_host" ]]
[[ $(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
[[ $(tmux display-message -p -t 0:0.0 '#{pane_current_command}') =~ ^(bash|zsh)$ ]]
idle() {
  "$python" -B - "$uuid" <<'PY'
import subprocess,sys
rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
raise SystemExit(any(r.split(',')[0].strip()==sys.argv[1] for r in rows.splitlines()))
PY
}
idle
scratch=$(mktemp -d /tmp/umm-cache-trace.XXXXXX)
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$runtime/src"
export TMPDIR="$scratch" TRITON_CACHE_DIR="$scratch/triton" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cleanup() {
  code=$?
  trap - EXIT
  rm -rf -- "$scratch"
  restored=false
  if idle; then
    tmux send-keys -t 0:0.0 'cd /media/damoxing/tangzecong && BURN_STEPS=2000 BURN_BATCH=8 BURN_CUTOFF_LEN=4096 BURN_IMAGE_PIXELS=1572864 BURN_LORA_RANK=128 bash ./llamafactory_burn.sh 0' C-m
    restored=true
  fi
  "$python" -B - "$output" "$code" "$restored" "$scratch" <<'PY'
import json,sys,time
from pathlib import Path
with (Path(sys.argv[1])/'lifecycle-exit.json').open('x') as f:
 json.dump(dict(exit_code=int(sys.argv[2]),burn_restart_sent=sys.argv[3]=='true',temporary_directory=sys.argv[4],temporary_directory_removed=not Path(sys.argv[4]).exists(),time=time.time()),f,indent=2)
PY
  exit "$code"
}
trap cleanup EXIT
cd "$runtime"
"$python" -B scripts/validate_quality_cache_trace.py run --output "$output" --model /media/datasets/lihaoran/chs/model/Lance
