#!/usr/bin/env python3
"""Detached full-run supervisor; generation is delegated to the frozen runtime."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

BASE=Path('/media/datasets/lihaoran/chs/exp0_attention/Lance-infer-on-EdiVal')
PYTHON='/media/datasets/lihaoran/chs/conda/envs/lance/bin/python'


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)


def read(path):return json.loads(path.read_text())


def retry_command(command,log_path,attempts=3):
    """Validation/reporting retries never dispatch model requests."""
    for attempt in range(attempts):
        with log_path.open('a') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode==0:return True
        if attempt+1<attempts:time.sleep(5)
    return False


def stop(process):
    if process is None:return
    try:os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:process.wait(timeout=35)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=15)


def coordinate(job,ready):
    state=job/'state.json';child=None
    def interrupted(*_):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        write(state,dict(state='waiting_for_vlm',pid=os.getpid(),started=time.time()))
        deadline=time.monotonic()+1800
        while True:
            if (job/'stop').exists():raise RuntimeError('Node stopped before VLM readiness')
            try:
                with urllib.request.urlopen('http://127.0.0.1:38372/v1/models',timeout=3) as response:
                    models=json.load(response)
                assert any(m['id']=='Qwen/Qwen3.8-Flash-Next-FP8' for m in models['data'])
                break
            except (OSError,ValueError,AssertionError):
                if time.monotonic()>deadline:raise TimeoutError('VLM readiness timed out')
                time.sleep(5)
        for group in ready['groups']:
            output=Path(group['output']);alpha=group['alpha']
            write(state,dict(state='running',alpha=alpha,output=str(output),started=time.time(),pid=os.getpid()))
            worker_log=job/f'alpha{int(alpha)}.log';attempt=0
            while True:
                with worker_log.open('a') as log:
                    # Each attempt owns a process group; fully release it before retry.
                    child=subprocess.Popen(group['command'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    code=child.wait()
                stop(child);child=None
                if code==0:break
                tail=worker_log.read_text(errors='replace')[-20000:].lower()
                transient=any(term in tail for term in ('cuda out of memory','cuda error','nccl error',
                    'connection reset','broken pipe','worker exited','engine process failed','outofmemoryerror'))
                if not transient or attempt>=3:
                    raise RuntimeError(f'alpha={alpha} worker failed after {attempt} retries; evidence retained')
                attempt+=1
                write(job/f'alpha{int(alpha)}-retry-{attempt}.json',dict(attempt=attempt,exit_code=code,time=time.time(),
                    reuse_saved_outputs=True,reuse_first_vlm_responses=True,ambiguous_requests_quarantined=True))
                write(state,dict(state='worker_recovering',alpha=alpha,attempt=attempt,time=time.time()))
                time.sleep(15*attempt)
                write(state,dict(state='running',alpha=alpha,output=str(output),pid=os.getpid(),resumed=time.time()))
            status=read(output/'status.json')
            if status.get('pending_sessions'):
                raise RuntimeError(f'alpha={alpha} independent sessions finished; pending sessions retained for review')
            if not retry_command([PYTHON,ready['runtime']+'/scripts/quality_focus.py','validate','--output',str(output)],
                                 job/f'alpha{int(alpha)}-validate.log'):
                raise RuntimeError(f'alpha={alpha} validation failed; completed images retained')
            receipt=read(output/'validation.json')
            assert receipt['status']=='passed' and receipt['complete'] and receipt['turns']==874
            if not retry_command([PYTHON,ready['runtime']+'/scripts/quality_focus.py','summarize','--output',str(output)],
                                 job/f'alpha{int(alpha)}-summarize.log'):
                write(job/f'alpha{int(alpha)}-summary-warning.json',dict(time=time.time(),validation_passed=True,
                    message='Summary failed; inference and group transition continue'))
        write(state,dict(state='complete',turns=sum(g['turns'] for g in ready['groups']),completed=time.time(),scoring_started=False))
    except BaseException as error:
        stop(child)
        write(state,dict(state='failed',error=repr(error),time=time.time(),automatic_retry_exhausted_or_unsafe=True))
        raise
    finally:(job/'stop').touch()


def restore_burn(rank):
    # A guard must release ALL inference processes on this instance first.
    for _ in range(30):
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
        if not apps.strip():break
        time.sleep(1)
    else:raise RuntimeError('GPU processes remain; burn not restored')
    compat=BASE/'runtime/multinode_gemma31b_20261029_v1'
    libs=':'.join(str(compat/p) for p in ['compat-libs/usr/lib/x86_64-linux-gnu','rdma-libs/usr/lib/x86_64-linux-gnu','rdma-libs/usr/lib/x86_64-linux-gnu/libibverbs'])
    for index in (0,1):
        pane=f'{index}:0.0'
        pid,command=subprocess.check_output(['tmux','display-message','-p','-t',pane,'#{pane_pid} #{pane_current_command}'],text=True).split()
        assert command=='bash' and not subprocess.run(['pgrep','-P',pid],capture_output=True,text=True).stdout.strip()
        script='./llamafactory_burn.sh' if rank==0 else '/media/datasets/lihaoran/chs/tools/gpu-burn/llamafactory_burn.sh'
        command=f"cd /media/damoxing/tangzecong && LD_LIBRARY_PATH='{libs}' BURN_STEPS=2000 BURN_BATCH=8 BURN_CUTOFF_LEN=4096 BURN_IMAGE_PIXELS=1572864 BURN_LORA_RANK=128 bash {script} {index}"
        subprocess.run(['tmux','send-keys','-t',pane,command,'C-m'],check=True)


def node(job,ready,rank):
    config=ready['service_nodes'][rank];host=job/'hosts'/config['host'];host.mkdir(parents=True,exist_ok=True)
    actual=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    assert actual==config['CUDA_VISIBLE_DEVICES'].split(',')
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).strip()
    assert not (host/'node.json').exists(),'Existing node evidence; inspect rather than relaunch'
    write(host/'node.json',dict(state='starting',pid=os.getpid(),hostname=socket.gethostname(),time=time.time()))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES=config['CUDA_VISIBLE_DEVICES'],VLLM_HOST_IP=config['VLLM_HOST_IP'],NO_PROXY='127.0.0.1,localhost')
    service=coordinator=sampler=None
    def interrupted(*_):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        log=(host/'launcher.log').open('x')
        service=subprocess.Popen(['bash',ready['runtime']+'/scripts/run_focus_vlm.sh',str(rank),ready['master_addr'],ready['service_output']],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        sampler=subprocess.Popen([PYTHON,ready['runtime']+'/scripts/focus_resources.py','--output',str(host/'resources.jsonl'),'--stop-file',str(job/'stop')],env=env)
        if rank==0:
            coordinator=subprocess.Popen([PYTHON,'-u',str(Path(__file__).resolve()),'coordinate','--job',str(job)],env=env,start_new_session=True)
        while not (job/'stop').exists():
            if service.poll() is not None:raise RuntimeError(f'Qwen node {rank} exited: {service.returncode}')
            if coordinator is not None and coordinator.poll() is not None:
                if not (job/'stop').exists():raise RuntimeError('Coordinator exited without completion')
            time.sleep(2)
    except BaseException as error:
        write(host/'error.json',dict(error=repr(error),time=time.time()));(job/'stop').touch()
        raise
    finally:
        (job/'stop').touch()
        if coordinator is not None and (job/'state.json').exists() and read(job/'state.json').get('state')=='complete':
            try:coordinator.wait(timeout=10)
            except subprocess.TimeoutExpired:stop(coordinator)
        else:stop(coordinator)
        stop(service)
        if sampler is not None:
            try:sampler.wait(timeout=10)
            except subprocess.TimeoutExpired:sampler.terminate();sampler.wait(timeout=5)
        try:
            restore_burn(rank)
            write(host/'cleanup.json',dict(state='burn_restore_requested',time=time.time(),monitor_watchdog_untouched=True))
        except Exception as error:write(host/'cleanup.json',dict(state='needs_attention',error=repr(error),time=time.time()))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['node','coordinate']);p.add_argument('--job',type=Path,required=True);p.add_argument('--rank',type=int,choices=[0,1]);a=p.parse_args()
    ready=read(a.job/'launch.json')
    if a.command=='node':node(a.job,ready,a.rank)
    else:coordinate(a.job,ready)


if __name__=='__main__':main()
