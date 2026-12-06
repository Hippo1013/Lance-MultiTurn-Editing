#!/usr/bin/env python3
"""Auditable generation phases and independent local-experiment release gates."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from lance_mice.global_intervention import read,write,sha,validate_result,result_dir,runtime_identity
from lance_mice.local_intervention import queue_for,burn_trainer

def resource_snapshot(host):
    def call(cmd):return subprocess.check_output(cmd,text=True).strip()
    panes=call(['tmux','list-panes','-a','-F','#{session_name}:#{window_index}.#{pane_index} pid=#{pane_pid} command=#{pane_current_command}'])
    apps=call(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'])
    devices=call(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'])
    processes=call(['ps','-eo','pid=,ppid=,pgid=,stat=,args='])
    script='/media/damoxing/tangzecong/llamafactory_burn.sh' if host=='a800_0' else '/home/chs/tools/gpu-burn/llamafactory_burn.sh'
    loops=[line for line in processes.splitlines() if f'bash {script} ' in line]
    trainers=[]
    def environment(pid):
        values=(Path('/proc')/str(pid)/'environ').read_bytes().split(b'\0')
        return {x.split(b'=',1)[0].decode():x.split(b'=',1)[1].decode() for x in values if b'=' in x}
    for gpu in (0,1):
        assert sum(line.rstrip().endswith(' '+str(gpu)) for line in loops)==1,loops
        device=next(line for line in devices.splitlines() if line.split(',')[0].strip()==str(gpu))
        uuid=device.split(',')[1].strip()
        compute=[line for line in apps.splitlines() if line.startswith(uuid+',')]
        assert len(compute)==1,compute
        trainers.append(burn_trainer(processes,script,gpu,environment))
        assert int(device.split(',')[2].strip())>10000
    return dict(status='passed',host=host,panes=panes,devices=devices,compute_apps=apps,burn_loops=loops,
        trainers=trainers,pid_namespace='NVML host PID and /proc container PID recorded separately; ownership bound through parentage and CUDA_VISIBLE_DEVICES',time=time.time())

def generation(a):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from analysis.edival_intervention_effects.manage import release,restore
    root=a.root;runtime=Path(__file__).resolve().parents[1];base=root/'workflow'
    base.mkdir(exist_ok=True)
    receipt=base/f'{a.phase}_{a.host}.json'
    if receipt.exists():raise FileExistsError(receipt)
    temporary=Path(subprocess.check_output(['mktemp','-d','/tmp/umm-local-generation.XXXXXX'],text=True).strip())
    released=[];process=None;value=dict(status='running',phase=a.phase,host=a.host,runtime=str(runtime),time=time.time())
    try:
        runtime_identity(root,runtime)
        for gpu in (0,1):release(gpu);released.append(gpu)
        batch=read(root/'plan.json')['batch_size'];attempt=f'r{1 if a.phase=="pilot" else 2}b{batch}'
        env=dict(os.environ,GLOBAL_INTERVENTION_ATTEMPT=attempt,TMUX_TMPDIR='/tmp',TMPDIR=str(temporary),
            XDG_CACHE_HOME=str(temporary/'cache'),VLLM_CACHE_ROOT=str(temporary/'vllm'),
            TORCHINDUCTOR_CACHE_DIR=str(temporary/'inductor'),TRITON_CACHE_DIR=str(temporary/'triton'),
            LD_LIBRARY_PATH='/usr/local/cuda-13.0/compat',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
            PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(runtime/'src')+':'+str(runtime))
        cmd=[sys.executable,str(runtime/'scripts/supervise_global_intervention.py'),'supervise',
            '--root',str(root),'--token-file',str(a.token_file),'--host',a.host,'--batch-size',str(batch),'--url',a.url]
        with (base/f'{a.phase}_{a.host}.log').open('x') as log:
            process=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            value['supervisor_pid']=process.pid
            write(base/f'{a.phase}_{a.host}.started.json',value)
            rc=process.wait()
        if rc:raise RuntimeError(f'Generation supervisor exit {rc}')
        completion=root/'hosts'/a.host/'attempts'/attempt/'completion.json'
        assert read(completion)['status']=='generation_workers_exited',read(completion)
        value.update(status='passed',completion=dict(path=str(completion),sha256=sha(completion)))
    except BaseException as exc:
        value.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        # Do not terminate/reissue uncertain live workers; retain their ownership and evidence.
        if process is None:
            for gpu in released:
                try:restore(gpu,a.host)
                except Exception as e:value[f'restore_{gpu}']=repr(e)
        raise
    finally:
        if process is None or process.poll() is not None:
            shutil.rmtree(temporary);value['temporary_removed']=True
            deadline=time.monotonic()+180
            while True:
                try:
                    value['resources']=resource_snapshot(a.host)
                    break
                except Exception as e:
                    if time.monotonic()>=deadline:
                        value.update(status='failed',resource_error=repr(e));break
                    time.sleep(3)
        else:value['remaining_temporary']=str(temporary)
        value['finished']=time.time();write(receipt,value)

def pilot_check(a):
    root=a.root;plan=read(root/'plan.json');q=queue_for(root)
    assert q.status()['counts']=={'done':378,'pending':23646},q.status()['counts']
    tasks=[t for t in plan['tasks'] if t['id'] in plan['pilot_sessions']]
    rows=[]
    with q.connect() as db:committed={r['key']:json.loads(r['receipt']) for r in db.execute("SELECT key,receipt FROM tasks WHERE state='done'")}
    for t in tasks:
        available=[result_dir(root,h,t) for h in ('a800_0','a800_1') if (result_dir(root,h,t)/'turn_3.json').exists()]
        assert len(available)==1
        r=validate_result(available[0],t,plan['sessions'][t['id']],plan['config']['conditions'][t['condition']],sha(root/'plan.json'))
        assert r==committed[t['key']];rows.append(r)
    assert set(Counter(t['condition'] for t in tasks).values())=={9}
    assert all(r['head_positions']==5760 for r in rows)
    write(root/'validation/pilot.json',dict(status='passed',count=378,coverage=dict(Counter(t['condition'] for t in tasks)),
        plan_sha256=sha(root/'plan.json'),records=rows,time=time.time()))
    measured=sum((result_dir(root,r['origin']['host'],next(t for t in tasks if t['key']==r['key']))/n).stat().st_size for r in rows for n in ('turn_3.png','turn_3.json'))
    projected=int(measured/378*24024*1.5*2)
    assert shutil.disk_usage(root).free>projected,dict(required=projected,free=shutil.disk_usage(root).free)
    write(root/'scheduler/production_gate.json',dict(status='passed',pilot_sha256=sha(root/'validation/pilot.json'),
        estimated_space_with_50pct_margin_and_copies=projected,free=shutil.disk_usage(root).free,time=time.time()))
    print(json.dumps(dict(status='pilot_accepted',count=378,projected_bytes=projected)),flush=True)

def generation_final(a):
    from validate_global_intervention import validate
    validate(a.root)
    v=a.root/'validation/validation.json';d=read(v)
    assert d['count']==24024 and len(d['coverage'])==42
    write(a.root/'final_receipt.json',dict(status='passed',scope='all_24024',count=24024,
        global_validation_sha256=sha(v),runtime_manifest_sha256=sha(a.root/'runtime_manifest.json'),
        plan_sha256=sha(a.root/'plan.json'),time=time.time(),
        boundary='Generation engineering acceptance only; effects require independent scoring and validation'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['generation','pilot_check','generation_final','resources'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--host',choices=['a800_0','a800_1'])
    p.add_argument('--phase',choices=['pilot','full']);p.add_argument('--url',default='http://172.17.217.107:18881')
    p.add_argument('--token-file',type=Path);a=p.parse_args()
    if a.action=='resources':print(json.dumps(resource_snapshot(a.host)),flush=True)
    else:globals()[a.action](a)
