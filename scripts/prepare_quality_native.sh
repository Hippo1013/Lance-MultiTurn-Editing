#!/usr/bin/env bash
# Install on A100; never copy model weights or environments from another host.
set -euo pipefail
source /home/chs/net_proxy/a100/proxy-on.sh
export PYTHONDONTWRITEBYTECODE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_CONFIG_FILE=/dev/null
export PIP_INDEX_URL=https://pypi.org/simple
export PIP_EXTRA_INDEX_URL=
export HF_HUB_DISABLE_XET=1
export HF_HOME=/home/chs/models/native-evaluation/hf-cache
export TORCH_HOME=/home/chs/models/native-evaluation/torch
export LD_LIBRARY_PATH=/home/chs/tools/cuda-compat/compat:/home/chs/envs/quality-judge/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=4
RUN=/home/chs/outputs/quality_native_pilot_20261030_v1
SOURCES=/home/chs/tools/native-evaluator-sources
ENV=/home/chs/envs/quality-native-metrics
mkdir -p "$RUN" "$SOURCES" "$HF_HOME" "$TORCH_HOME"
if [ ! -x "$ENV/bin/python" ]; then
  /home/chs/envs/quality-judge/bin/python -m venv --system-site-packages "$ENV"
fi
"$ENV/bin/python" -m pip install --retries 2 --timeout 20 'transformers==4.57.6' 'torchmetrics==1.8.2' 'lpips==0.1.4' 'timm==1.0.24' 'flask==3.1.2' 'pandas==2.3.3' 'ftfy==6.3.1' 'termcolor==3.2.0' 'addict==2.4.0' 'yapf==0.43.0' 'supervision==0.27.0.post1' 'pycocotools==2.0.11'
for specification in 'clip https://github.com/openai/CLIP.git' 'dino https://github.com/facebookresearch/dino.git' 'groundingdino https://github.com/IDEA-Research/GroundingDINO.git'; do
  read -r directory url <<< "$specification"
  if [ ! -d "$SOURCES/$directory/.git" ]; then
    git clone --depth 1 "$url" "$SOURCES/$directory"
  fi
done
export PYTHONPATH="$SOURCES/clip:${PYTHONPATH:-}"
"$ENV/bin/python" "$(dirname "$0")/quality_native_assets.py" --run "$RUN" --sources "$SOURCES"
"$ENV/bin/python" -m pip freeze --local > "$RUN/metrics-environment.txt"
