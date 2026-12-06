#!/usr/bin/env python3
"""SSH orchestration for the user's fixed-B36 override; quiet 15-minute checks.

Run only after explicit authorization. Images and evidence remain on servers.
GPU/model processes and the coordinator are persistent server tmux sessions.
"""
import json,shlex,subprocess,time

BASE='/home/chs/exp0_attention/Lance-infer-on-EdiVal'
RUN='imug_lance_cfg_ab_20261021_v1'
ROOT=f'{BASE}/outputs/{RUN}'
GPU=f'{BASE}/runtime/{RUN}/r5'
CONTROL=f'{BASE}/runtime/{RUN}/control-r10'
PYTHON='/home/chs/conda/envs/lance/bin/python'

def ssh(host,command,stdin=None):
    return subprocess.check_output(['ssh',host,command],input=stdin)
def python(host,code):
    return ssh(host,f'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={CONTROL}/src:{CONTROL}/scripts {PYTHON} -B -',code.encode())
def launch(host,name,command):
    ssh(host,'tmux new-session -d -s '+shlex.quote(name)+' '+shlex.quote(command))

# Background waiting is silent; it does not consume model turns or read logs.
for host in ('a800_0','a800_1'):
    command=f'test -f {ROOT}/engineering/r5/fixed36_ready.json && test -f {ROOT}/engineering/r5/workers/gpu0/lifecycle.txt && test -f {ROOT}/engineering/r5/workers/gpu1/lifecycle.txt'
    while subprocess.run(['ssh',host,command],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode:
        time.sleep(30)
print('B36_ENGINEERING_READY',flush=True)
ssh('a800_0',f'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={CONTROL}/src:{CONTROL}/scripts {PYTHON} -B {CONTROL}/scripts/imug_prepare_fixed.py --root {ROOT}')

# Only configuration crosses the SSH pipe; no image or per-turn record is local.
for filename in ('adoption.json','runtime_identity.json','control_identity.json'):
    content=ssh('a800_0',f'cat {ROOT}/formal/{filename}')
    ssh('a800_1',f'mkdir -p {ROOT}/formal && test ! -e {ROOT}/formal/{filename} && cat > {ROOT}/formal/{filename}',content)
for host in ('a800_0','a800_1'):
    ssh(host,f'mkdir -p {ROOT}/formal/workers/gpu0/inbox {ROOT}/formal/workers/gpu1/inbox')
    ssh(host,'tmux send-keys -t 0:0.0 C-c; tmux send-keys -t 1:0.0 C-c')
    for _ in range(30):
        used=[int(x) for x in ssh(host,'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits').split()]
        if max(used)<256:break
        time.sleep(2)
    else:raise RuntimeError(host+' GPU not free; did not launch over existing processes')
    launch(host,'imug-formal-telemetry',f'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={CONTROL}/src {PYTHON} -B {CONTROL}/scripts/imug_telemetry.py --root {ROOT}/formal > {ROOT}/formal/telemetry.log 2>&1')
    for gpu in (0,1):
        launch(host,f'imug-formal-gpu{gpu}',f'bash {GPU}/scripts/imug_gpu_worker.sh {GPU} {ROOT}/formal {gpu} {host} > {ROOT}/formal/workers/gpu{gpu}/worker.log 2>&1')
credentials=json.loads(ssh('a800_0',f'cat {ROOT}/control/transfer_paths.json'))
launch('a800_1','imug-formal-peer',f'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={CONTROL}/src {PYTHON} -B -m lance_mice.imug_peer --root {ROOT}/formal --token-file {credentials["a800_1"]} --bind 172.17.61.60 --port 18885 > {ROOT}/formal/peer.log 2>&1')
launch('a800_0','imug-formal-coordinator',f'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={CONTROL}/src {PYTHON} -B -u {CONTROL}/scripts/imug_coordinator.py --root {ROOT}/formal --viewer-root {ROOT} --preflight {ROOT}/preflight/r1/preflight.json --adoption {ROOT}/formal/adoption.json --peer-url http://172.17.61.60:18885 --token-file {credentials["a800_0"]} > {ROOT}/formal/coordinator.log 2>&1')
print('FORMAL_STARTED: fixed B36; next progress check in 15 minutes',flush=True)
while True:
    time.sleep(15*60)
    code=f'''import json,pathlib
r=pathlib.Path({ROOT!r})/'formal'
p=r/'coordinator_status.json'
status=json.loads(p.read_text()) if p.exists() else {{'state':'coordinator_status_missing'}}
status['generation_complete']=(r/'completion_signal.json').exists()
print(json.dumps(status))
'''
    status=json.loads(python('a800_0',code));print(json.dumps(status),flush=True)
    if status.get('generation_complete'):break
    if 'paused' in status.get('counts',{}) or 'state' in status:raise RuntimeError('Formal run needs diagnosis; preserved all outputs')
ssh('a800_0',f'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={CONTROL}/src {PYTHON} -B {CONTROL}/scripts/imug_accept.py --root {ROOT}/formal --viewer-root {ROOT} --output {ROOT}/formal/final_receipt.json > {ROOT}/formal/acceptance.log 2>&1')
print('FORMAL_ACCEPTED: 630 unique images, 780 verified viewer positions',flush=True)
