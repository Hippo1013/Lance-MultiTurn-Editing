"""Owned-card process supervision with machine-specific burn restoration."""
from __future__ import annotations
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
from .common import *


def memory(gpu):
    return int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())


def pane_children(gpu):
    pid=subprocess.check_output(['tmux','display-message','-p','-t',f'{gpu}:0.0','#{pane_pid}'],text=True).strip()
    result=subprocess.run(['ps','--ppid',pid,'-o','args='],text=True,capture_output=True)
    return [x.strip() for x in result.stdout.splitlines() if x.strip()]


def wait_empty(gpu,seconds=90):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        if memory(gpu)<=64 and not pane_children(gpu):return
        time.sleep(2)
    raise RuntimeError(f'Assigned GPU {gpu} did not become empty')


def release(gpu):
    children=pane_children(gpu)
    if children:
        if not all('llamafactory_burn.sh' in x for x in children):raise RuntimeError(f'Assigned pane has unrelated children: {children}')
        subprocess.run(['tmux','send-keys','-t',f'{gpu}:0.0','C-c'],check=True)
    wait_empty(gpu)


def restore(gpu,host):
    wait_empty(gpu)
    script='/media/damoxing/tangzecong/llamafactory_burn.sh' if host=='a800_0' else '/home/chs/tools/gpu-burn/llamafactory_burn.sh'
    command=f'BURN_STEPS=2000 BURN_BATCH=8 BURN_CUTOFF_LEN=4096 BURN_IMAGE_PIXELS=1572864 BURN_LORA_RANK=128 bash {script} {gpu}'
    subprocess.run(['tmux','send-keys','-t',f'{gpu}:0.0',command,'C-m'],check=True)
    end=time.monotonic()+180
    while time.monotonic()<end:
        if memory(gpu)>10000 and len(pane_children(gpu))==1:
            return dict(status='loaded',gpu=gpu,memory_mib=memory(gpu),pane_children=pane_children(gpu),at=now())
        time.sleep(3)
    raise RuntimeError('Burn did not actually load within 180 seconds')


def environment(gpu,stage,tmp):
    name='EdiVal-judge' if stage in ('if','benchmark') else 'EdiVal'
    env=os.environ.copy()
    env.update(EFFECTS_MIRROR_ROOT=str(DEFAULT_OUTPUT/'inputs/project'),CUDA_VISIBLE_DEVICES=str(gpu),CUDA_HOME='/usr/local/cuda-13.0',
        LD_LIBRARY_PATH=f'/usr/local/cuda-13.0/compat:/home/chs/conda/envs/{name}/lib',
        TMPDIR=str(tmp),XDG_CACHE_HOME=str(tmp/'cache'),VLLM_CACHE_ROOT=str(tmp/'vllm'),
        TORCHINDUCTOR_CACHE_DIR=str(tmp/'inductor'),TRITON_CACHE_DIR=str(tmp/'triton'),
        MPLCONFIGDIR=str(tmp/'matplotlib'),PYTHONDONTWRITEBYTECODE='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        DO_NOT_TRACK='1',VLLM_NO_USAGE_STATS='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',
        VLLM_USE_V2_MODEL_RUNNER='0',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',TOKENIZERS_PARALLELISM='false')
    return name,env


def job(args):
    m=manifest(args.output);host=f'a800_{args.shard//2}'
    if socket.gethostname()!=m['hostnames'][host] or args.gpu!=args.shard%2:raise RuntimeError('Wrong host/card')
    stamp=f'{args.kind}_{args.shard}'+('_pilot' if args.pilot else '')+('_'+args.attempt if args.attempt else '')
    folder=args.output/'jobs'/stamp;folder.mkdir(parents=True,exist_ok=False)
    child=None;released=False;temporary=Path(subprocess.check_output(['mktemp','-d','/tmp/umm-effects.XXXXXX'],text=True).strip())
    status=dict(state='preflight',runtime=runtime_identity(),host=host,gpu=args.gpu,kind=args.kind,pid=os.getpid(),at=now())
    def update(**kw):
        status.update(kw,updated_at=now());write(folder/'state.json',status,replace=True)
    def interrupted(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGINT,interrupted);signal.signal(signal.SIGTERM,interrupted)
    try:
        with lock(args.output,f'owned-card:{args.shard}'):
            update(state='releasing');release(args.gpu);released=True
            stages=['benchmark'] if args.kind=='benchmark' else ['if','cc']
            for stage in stages:
                wait_empty(args.gpu)
                name,env=environment(args.gpu,stage,temporary)
                entrypoint='analyze_local_intervention_effects.py' if m['run'].startswith('edival_local_') else 'analyze_intervention_effects.py'
                command=[f'/home/chs/conda/envs/{name}/bin/python','-B',str(SOURCE/'scripts'/entrypoint),
                    'benchmark' if stage=='benchmark' else 'score','--output',str(args.output),
                    '--shard',str(args.shard),'--gpu',str(args.gpu)]
                if stage!='benchmark':command+=['--stage',stage]
                if args.card_check:command+=['--card-check']
                if args.requests_only:command+=['--requests-only']
                if args.flows_only:command+=['--flows-only']
                if args.attempt:command+=['--attempt',args.attempt]
                if args.pilot:command+=['--pilot']
                update(state='running',stage=stage)
                with (folder/f'{stage}.log').open('x') as log:
                    child=subprocess.Popen(command,env=env,cwd=temporary,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    update(child_pid=child.pid)
                    rc=child.wait();child=None
                if rc:raise RuntimeError(f'{stage} exited {rc}; evidence: {folder}')
            update(state='completed',child_pid=None)
    except BaseException as exc:
        update(state='failed',error=f'{type(exc).__name__}: {exc}')
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=45)
            except subprocess.TimeoutExpired:update(child_cleanup='timeout; card ownership retained')
        raise
    finally:
        if child is None or child.poll() is not None:
            shutil.rmtree(temporary);update(temporary_removed=True)
            if released:
                try:update(burn=restore(args.gpu,host))
                except BaseException as exc:update(burn=dict(status='failed',error=str(exc)))
        else:update(remaining_temporary=str(temporary))
