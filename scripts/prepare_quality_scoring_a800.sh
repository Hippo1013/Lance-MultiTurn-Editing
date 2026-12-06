#!/usr/bin/env bash
set -euo pipefail
base=/media/datasets/lihaoran/chs
repo=$base/exp0_attention/Lance-infer-on-EdiVal
run=$repo/outputs/quality_scoring_20261031_v1
source "$base/net_proxy/a800_0/proxy-on.sh"
mkdir -p "$run" "$base/model/native-evaluation"
export QUALITY_METRIC_MODELS=$base/model/native-evaluation
export TORCH_HOME=$QUALITY_METRIC_MODELS/torch
export HF_HOME=$QUALITY_METRIC_MODELS/hf-cache
export PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_CONFIG_FILE=/dev/null
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt PIP_CERT=/etc/ssl/certs/ca-certificates.crt
export PIP_INDEX_URL=https://pypi.org/simple PIP_EXTRA_INDEX_URL=
export PYTHONPATH=$base/tools/native-evaluator-sources/clip
python=$base/conda/envs/quality-native-metrics/bin/python
if [[ ! -x "$python" ]]; then "$base/conda/envs/lance/bin/python" -m venv --system-site-packages "$base/conda/envs/quality-native-metrics"; fi
"$python" -m pip install 'transformers==4.57.6' 'torchmetrics==1.8.2' 'lpips==0.1.4' 'timm==1.0.24' 'flask==3.1.2' 'pandas==2.3.3' 'ftfy==6.3.1' 'termcolor==3.2.0' 'addict==2.4.0' 'yapf==0.43.0' 'supervision==0.27.0.post1' 'pycocotools==2.0.11' retry
"$python" -m pip install --ignore-installed --no-deps opencv-python-headless==5.0.0.93
"$python" -B "$repo/scripts/quality_scoring_assets.py" --run "$run" --sources "$base/tools/native-evaluator-sources"
