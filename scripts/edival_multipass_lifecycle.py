#!/usr/bin/env python3
"""Host-local bounded lifecycle; owns only the selected experiment and burn panes."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.part')
    t.write_text(json.dumps(v,indent=2));t.replace(p)
def memory(g):return int(subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
def pane_idle(g):
    pid=subprocess.check_output(['tmux','display-message','-p','-t',f'{g}:0.0','#{pane_pid}'],text=True).strip()
    return subprocess.run(['pgrep','-P',pid],capture_output=True).returncode==1
def wait_free(g):
    for i in range(90):
        if memory(g)<=64:return
        time.sleep(1)
    raise RuntimeError(f'GPU{g} not released; no unknown process killed')
def release(g):
    if memory(g)<=64 and pane_idle(g):return
    pid=subprocess.check_output(['tmux','display-message','-p','-t',f'{g}:0.0','#{pane_pid}'],text=True).strip()
    children=subprocess.check_output(['ps','-eo','pid,ppid,args'],text=True).splitlines()
    if not any(line.split(None,2)[1]==pid and 'llamafactory_burn.sh' in line for line in children if len(line.split(None,2))==3):
        raise RuntimeError('Authorized pane is not the expected burn loop')
    subprocess.run(['tmux','send-keys','-t',f'{g}:0.0','C-c'],check=True);wait_free(g)
    if not pane_idle(g):raise RuntimeError('Burn pane still occupied')
def restore(g,host):
    wait_free(g)
    if not pane_idle(g):raise RuntimeError('Refuse restore on busy burn pane')
    script='./llamafactory_burn.sh' if host==0 else '/home/chs/tools/gpu-burn/llamafactory_burn.sh'
    cmd=f'cd /media/damoxing/tangzecong && BURN_STEPS=2000 BURN_BATCH=8 BURN_CUTOFF_LEN=4096 BURN_IMAGE_PIXELS=1572864 BURN_LORA_RANK=128 bash {script} {g}'
    subprocess.run(['tmux','send-keys','-t',f'{g}:0.0',cmd,'C-m'],check=True)
    for i in range(90):
        if memory(g)>1024:return dict(status='loaded',memory_mib=memory(g))
        time.sleep(1)
    raise RuntimeError('Burn did not load')

def run(a):
    base=a.base;rt=a.runtime;status_path=base/'lifecycle.json';owned=set()
    status=dict(state='starting',pid=os.getpid(),host=a.host,updated=time.time())
    def stage(name):
        status.update(state=name,updated=time.time());write(status_path,status)
    def inference(g,action,*extra):
        log=base/'logs'/f'{action}_{g}_{"_".join(map(str,extra))}.log'
        cmd=['bash',str(rt/'scripts/run_edival_multipass.sh'),str(g),action,'--base',str(base),*map(str,extra)]
        with log.open('x') as f:rc=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT)
        wait_free(g)
        return rc
    try:
        owned.add(0)
        stage('waiting_existing_baseline')
        while not (base/'engineering/baseline/completion.json').exists() or not (base/'engineering/baseline/reproduction.json').exists():
            if subprocess.run(['tmux','has-session','-t',a.baseline_session],capture_output=True).returncode:
                raise RuntimeError('Baseline worker exited before completion')
            time.sleep(5)
        gate=read(base/'engineering/baseline/reproduction.json')
        if a.host==0 and gate['status']!='passed':raise RuntimeError('Historical T1 reproduction failed')
        if a.host==1 and gate['status'] not in ('passed','needs_peer_reference'):raise RuntimeError('Baseline gate')
        release(0)
        for b in (4,8,12,16,24):
            root=base/'engineering'/f'batch{b}'
            if (root/'summary.json').exists():
                if read(root/'summary.json')['status']!='passed':raise RuntimeError('Existing candidate is not passed')
                continue
            if b==4 and a.attach_current_batch4:
                stage('resuming_interrupted_B4')
                tools=Path(__file__).parent
                cmd=['bash',str(tools/'run_edival_multipass_tool.sh'),str(rt),'0',str(tools/'resume_edival_multipass_benchmark.py'),'--base',str(base),'--runtime',str(rt)]
                with (base/'logs/benchmark_B4_recovery.log').open('x') as log:
                    if subprocess.call(cmd,stdout=log,stderr=subprocess.STDOUT):raise RuntimeError('B4 recovery failed; preserved original artifacts')
                wait_free(0)
                continue
            stage(f'benchmark_B{b}')
            rc=inference(0,'benchmark','--batch',b)
            if rc:
                root=base/'engineering'/f'batch{b}'
                logs=list((base/'logs').glob(f'benchmark_0_*{b}.log'))
                text=logs[-1].read_text() if logs else ''
                if 'out of memory' not in text.lower():raise RuntimeError(f'B{b} engineering error; inspect preserved first evidence')
                write(root/'candidate_failed.json',dict(status='failed',reason='OOM',batch_size=b))
        stage('selecting_batch')
        env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(rt/'src')}
        subprocess.run(['/home/chs/conda/envs/lance/bin/python','-B',str(rt/'scripts/edival_multipass.py'),'select','--base',str(base)],env=env,check=True)
        stage('confirming_gpu1');release(1);owned.add(1)
        if inference(1,'confirm'):raise RuntimeError('Second GPU confirmation failed')
        if a.pause_before_formal or (base/'pause_before_formal.json').exists():
            stage('paused_before_formal')
            status['next_action']='Await user resumption; do not run formal inference or scoring'
            return
        stage('formal_inference');children=[]
        for g in (0,1):
            shard=2*a.host+g;log=(base/'logs'/f'formal_shard{shard}.log').open('x')
            child=subprocess.Popen(['bash',str(rt/'scripts/run_edival_multipass.sh'),str(g),'formal','--base',str(base),'--shard',str(shard)],stdout=log,stderr=subprocess.STDOUT)
            log.close();children.append((g,child))
        codes=[(g,p.wait()) for g,p in children]
        if any(rc for g,rc in codes):raise RuntimeError(f'Formal workers exited {codes}; preserve partial transactions')
        for g,_ in children:wait_free(g)
        stage('independent_inference_audit')
        env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(rt/'src')}
        for g in (0,1):
            subprocess.run(['/home/chs/conda/envs/lance/bin/python','-B',str(Path(__file__).parent/'audit_edival_multipass.py'),'--base',str(base),'--shard',str(2*a.host+g)],env=env,check=True)
        stage('preparing_scores')
        subprocess.run(['/home/chs/conda/envs/EdiVal/bin/python','-B',str(rt/'scripts/edival_multipass_scoring.py'),'prepare','--base',str(base),'--host',str(a.host)],env=env,check=True)
        stage('official_scoring');sys.path.insert(0,str(rt/'scripts'))
        from full_edival_scoring_job import env_for, ENVS
        for score_stage in ('if','metrics','hps'):
            stage('scoring_'+score_stage);children=[];scratch=[]
            for g in (0,1):
                wait_free(g);tmp=tempfile.mkdtemp(prefix='umm-edival-mp-score.',dir='/tmp');scratch.append(tmp)
                log=(base/'logs'/f'score_{score_stage}_{g}.log').open('x')
                cmd=[f'/home/chs/conda/envs/{ENVS[score_stage]}/bin/python','-B',str(rt/'scripts/edival_scoring.py'),'worker',
                    '--output',str(base/'scoring'),'--stage',score_stage,'--shard',str(g),'--gpu',str(g)]
                child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env_for(g,score_stage,tmp),cwd=tmp)
                log.close();children.append(child)
            codes=[p.wait() for p in children]
            for tmp in scratch:shutil.rmtree(tmp)
            if any(codes):raise RuntimeError(f'Official {score_stage} failed: {codes}; first answers retained')
        stage('host_completed')
    except BaseException as e:
        status.update(state='failed',error=repr(e));write(status_path,status);raise
    finally:
        status['burn']={}
        for g in owned:
            try:status['burn'][str(g)]=restore(g,a.host)
            except Exception as e:status['burn'][str(g)]=dict(status='not_restored',error=repr(e))
        status['updated']=time.time();write(status_path,status)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--host',type=int,choices=(0,1),required=True);p.add_argument('--baseline-session',default='edival-mp-engineering-r3')
    p.add_argument('--pause-before-formal',action='store_true');p.add_argument('--attach-current-batch4',action='store_true');a=p.parse_args()
    a.base.mkdir(parents=True,exist_ok=True)
    with (a.base/'lifecycle.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a)
