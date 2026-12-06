#!/usr/bin/env bash
# 0号机 GPU0 only. Start only after its burn and GPU processes have exited.
set -Eeuo pipefail
runtime=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
root=/media/datasets/lihaoran/chs
python="$root/conda/envs/lance/bin/python"
preflight=${1:?preflight output}
formal=${2:?formal output}
expected_uuid=GPU-5f944dd5-931a-ee7b-5e03-1d08337602ee
[[ $(hostname) == aibox-r61097f954fe-d4ccd69cb-bgsrf ]]
[[ $(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader) == "$expected_uuid" ]]
export CUDA_VISIBLE_DEVICES="$expected_uuid" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$runtime/src"
scratch=$(mktemp -d /tmp/umm-quality-baseline.XXXXXX)
export TMPDIR="$scratch" TRITON_CACHE_DIR="$scratch/triton" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cleanup() {
  code=$?
  trap - EXIT
  rm -rf -- "$scratch"
  restored=false
  if "$python" -B - "$expected_uuid" <<'PY'
import subprocess,sys
rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
raise SystemExit(any(row.split(',')[0].strip()==sys.argv[1] for row in rows.splitlines()))
PY
  then
    tmux send-keys -t 0:0.0 'cd /media/damoxing/tangzecong && BURN_STEPS=2000 BURN_BATCH=8 BURN_CUTOFF_LEN=4096 BURN_IMAGE_PIXELS=1572864 BURN_LORA_RANK=128 bash ./llamafactory_burn.sh 0' C-m
    restored=true
  fi
  "$python" -B - "$formal" "$code" "$restored" "$scratch" <<'PY'
import json,sys,time
from pathlib import Path
p=Path(sys.argv[1])/'lifecycle-exit.json'
p.write_text(json.dumps(dict(exit_code=int(sys.argv[2]),burn_restart_sent=sys.argv[3]=='true',temporary_directory=sys.argv[4],temporary_directory_removed=not Path(sys.argv[4]).exists(),time=time.time()),indent=2))
PY
  exit "$code"
}
trap cleanup EXIT
cd "$runtime"
"$python" -B scripts/quality_eval.py run --output "$preflight" --run-id quality_preflight_20261029_v1 --resume
"$python" -B scripts/quality_eval.py validate --output "$preflight"
"$python" -B scripts/quality_eval.py run --output "$formal" --run-id quality_baseline_20261029_v1 --resume
"$python" -B scripts/quality_eval.py validate --output "$formal"
