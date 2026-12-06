#!/usr/bin/env python3
"""Release only receipt-bound A800 alpha2 scoring resources after acceptance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

BASE=Path('/media/datasets/lihaoran/chs/exp0_attention/Lance-infer-on-EdiVal')
RUN=BASE/'outputs/quality_scoring_alpha2_a800_20261031_v1'
INFER=BASE/'outputs/quality_focus_alpha2_a800_20261031_v1'
OUT=RUN/'resource-release'
ADAPTER_SHA='c9623009cd8c2ed02be7e3e53f651c1e046a67d3d6748c1f1cceee363c72a71f'
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.part');t.write_text(json.dumps(v,indent=2));t.replace(p)
def cmd(args): return subprocess.check_output(args,text=True)
def table():
    rows={}
    for line in cmd(['ps','-eo','pid=,ppid=,pgid=,stat=,args=']).splitlines():
        pid,parent,group,state,args=line.split(None,4)
        try: token=Path('/proc/'+pid+'/stat').read_text().rsplit(') ',1)[1].split()[19]
        except (FileNotFoundError,ProcessLookupError): continue
        rows[int(pid)]=dict(pid=int(pid),parent=int(parent),group=int(group),state=state,args=args,token=token)
    return rows
def live(row,rows):
    now=rows.get(row['pid']);return now and now['token']==row['token'] and not now['state'].startswith('Z')
def gate():
    assert sha(BASE/'scripts/quality_alpha2_accept_scores.py')==ADAPTER_SHA
    n=read(RUN/'validation.json');assert n['status']=='passed' and not n['failed'] and not n['pending_inputs']
    e=read(RUN/'completion-acceptance-alpha2.json')
    assert e['status']=='passed' and not e['failures'] and e['effective_sessions']==106 and e['expected_input_turns']==437
    assert e['native_metric_counts']=={'alpha2':74} and e['acceptance_adapter_sha256']==ADAPTER_SHA
    assert e['response_identity_audit']['alpha2']=={'request_receipts':670,'saved_responses':670}
    # The primary explicitly corrected global-75 to exact shard coverage:
    # DirectionPerception's only session belongs to A100, Counting to A800.
    categories={}
    for task in read(RUN/'manifest.json')['tasks']:
        if task['dataset']=='i2ebench':
            raw=read(RUN/'tasks'/task['task']/'manifest.json')['sessions'][0]['raw']
            category=raw[0]['location']['file'].split('/')[1]
            categories[category]=categories.get(category,0)+1
    assert categories=={'BGReplacement':2,'ColorAlteration':6,'Counting':1,'ObjectRemoval':4,'Replacement':2,'StyleAlteration':21}
    actual={k for k in e['native_metric_denominators']['alpha2'] if k.startswith('i2ebench/')}
    historical=read(BASE/'outputs/quality_scoring_20261031_v1/native-summary.json')
    full={f"i2ebench/{key.split('/')[-1]}/{metric}" for key,value in historical.items() if key.startswith('baseline/i2ebench/') for metric in value['metrics']}
    assert full-actual=={'i2ebench/DirectionPerception/accuracy'} and not actual-full
    queues=read(OUT/'queue-terminal-counts.json');assert queues=={'vlm':{'expected':68,'complete':68,'exit':0},'metrics':{'expected':50,'complete':50,'exit':0}}
    assert not e['pending_inputs'] and not e['unresolved_tasks'] and not any(e['pending_resume_tasks'].values())
    assert e['scoring_repairs']['alpha2']['effective_markers']==2 and len(e['scoring_repair_evidence'])==2
    for stage in ('vlm','metrics'):
        assert read(RUN/f'{stage}-exit.json')['exit_code']==0
        clean=read(RUN/f'{stage}-cleanup.json');assert clean['owned_process_groups_stopped'] and clean['temporary_directory_removed']
    return dict(native_sha256=sha(RUN/'validation.json'),effective_sha256=sha(RUN/'completion-acceptance-alpha2.json'),adapter_sha256=ADAPTER_SHA,
        scoped_native_metric_count=74,absent_unassigned_category='DirectionPerception',global_four_group_metric_requirement=75,
        scope_correction='Primary authorized exact shard coverage; prior global75 gate refusal retained in metric-coverage-review.json',
        queue_terminal_sha256=sha(OUT/'queue-terminal-counts.json'))
def monitors():
    listing=cmd(['tmux','list-panes','-a','-F','#{session_name}:#{window_index}.#{pane_index} pid=#{pane_pid} command=#{pane_current_command}'])
    return {s.split()[0]:s.split('pid=')[1].split()[0] for s in listing.splitlines() if s.startswith(('monitor:','watch_dog:'))}
def identity(host):
    rank=int(host[-1]);node=next(n for n in read(BASE/'outputs/quality_alpha2_20261031_v1/scoring-handoff.json')['a800_model_nodes'] if n['host']==host)
    assert socket.gethostname()==read(INFER/'hosts'/host/'node.json')['hostname']
    uuids=cmd(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader']).splitlines()
    assert uuids==node['env']['CUDA_VISIBLE_DEVICES'].split(',') and node['env']['VLLM_HOST_IP'] in cmd(['hostname','-I']).split()
    old=read(INFER/f'startup-resources-{host}.json')['monitor_watchdog']
    expected={s.split()[0]:s.split('pid=')[1].split()[0] for s in old.splitlines() if s.startswith(('monitor:','watch_dog:'))}
    assert monitors()==expected
    return rank,uuids,expected
def bind(host):
    gates=gate();rank,uuids,original_monitors=identity(host)
    root=RUN/'model/hosts'/host
    launcher=int((root/'launcher.pid').read_text());server=int((root/'server.pid').read_text())
    rows=table();start=rows.get(launcher)
    assert start and str(BASE/'runtime/quality_scoring_alpha2_20261031_v1/scripts/run_quality_scoring_model.sh') in start['args']
    assert f' {rank} 172.17.156.175 {RUN}/model' in start['args']
    assert rows[server]['parent']==launcher
    group=start['group'];members=[r for r in rows.values() if r['group']==group]
    selected={launcher};changed=True
    while changed:
        following={pid for pid,row in rows.items() if row['parent'] in selected};changed=not following<=selected;selected|=following
    assert all(r['pid'] in selected or (r['pid']==start['parent'] and str(RUN) in r['args'] and 'bash -c' in r['args']) for r in members)
    assert group!=os.getpgrp() and group>1
    before=dict(time=time.time(),gate=gates,host=host,hostname=socket.gethostname(),uuids=uuids,launcher_receipt_sha256=sha(root/'launcher.pid'),server_receipt_sha256=sha(root/'server.pid'),bound_processes=members,monitor_watchdog=original_monitors)
    assert not (OUT/f'{host}-stop-before.json').exists()
    write(OUT/f'{host}-stop-before.json',before)
    print(json.dumps(dict(host=host,status='release_processes_bound',processes=len(members))))
def stop(host):
    gates=gate();rank,uuids,original_monitors=identity(host)
    target=OUT/f'{host}-stop.json';assert not target.exists(),'Inspect existing release receipt; never repeat blindly'
    before=read(OUT/f'{host}-stop-before.json');members=before['bound_processes'];root=RUN/'model/hosts'/host
    assert before['gate']==gates and before['hostname']==socket.gethostname() and before['uuids']==uuids
    assert sha(root/'launcher.pid')==before['launcher_receipt_sha256'] and sha(root/'server.pid')==before['server_receipt_sha256']
    if rank==0:
        launch=read(RUN/'detector-launch.json');pid=launch['supervisor_pid'];rows=table();row=rows.get(pid)
        assert row and launch['supervisor_source'] in row['args'] and '--stage detector' in row['args'] and str(RUN) in row['args']
        assert sha(launch['supervisor_source'])==launch['supervisor_sha256']
        os.kill(pid,signal.SIGTERM)
        deadline=time.monotonic()+45
        while live(row,table()) and time.monotonic()<deadline:time.sleep(.2)
        assert not live(row,table())
        clean=read(RUN/'detector-cleanup.json');assert clean['owned_process_groups_stopped'] and clean['temporary_directory_removed']
    rows=table();tracked={r['pid'] for r in members}
    for group in {r['group'] for r in members if live(r,rows)}:
        assert group!=os.getpgrp() and all(r['pid'] in tracked for r in rows.values() if r['group']==group)
        os.killpg(group,signal.SIGTERM)
    deadline=time.monotonic()+35
    while any(live(r,table()) for r in members) and time.monotonic()<deadline:time.sleep(.2)
    killed=[]
    for r in members:
        if live(r,table()):os.kill(r['pid'],signal.SIGKILL);killed.append(r['pid'])
    deadline=time.monotonic()+5
    while any(live(r,table()) for r in members) and time.monotonic()<deadline:time.sleep(.2)
    assert not any(live(r,table()) for r in members)
    for _ in range(30):
        apps=cmd(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']).strip()
        if not apps:break
        time.sleep(1)
    assert not apps
    temp=Path((root/'temp-directory.txt').read_text().strip());assert temp.parent==Path('/tmp') and temp.name.startswith('umm-focus-vlm.')
    if temp.exists():shutil.rmtree(temp)
    assert monitors()==original_monitors
    ports={}
    for port in (38571,38572,38384):
        with socket.socket() as s:s.settimeout(.3);ports[str(port)]=s.connect_ex(('127.0.0.1',port))==0
    assert not any(ports.values())
    write(target,dict(status='models_quiescent',time=time.time(),gate=gates,host=host,all_bound_processes_stopped=True,sigkill_pids=killed,ports_listening=ports,model_temp_path=str(temp),model_temp_removed=not temp.exists(),monitor_watchdog=original_monitors,gpu_apps_before_burn=apps,source_sha256=sha(__file__)))
    sys.path.insert(0,str(BASE/'runtime/quality_focus_alpha2_a800_20261031_v1/scripts'))
    from run_focus_full import restore_burn
    restore_burn(rank)
    write(OUT/f'{host}-burn-request.json',dict(time=time.time(),restore_helper='frozen run_focus_full.restore_burn',rank=rank,stop_receipt_sha256=sha(target)))
    print(json.dumps(dict(host=host,status='models_quiescent_burn_restore_requested')))
def snapshot(host):
    gates=gate();rank,uuids,original_monitors=identity(host);assert read(OUT/f'{host}-stop.json')['status']=='models_quiescent'
    rows=table();panes={}
    for index in (0,1):
        pane=f'{index}:0.0';pid=int(cmd(['tmux','display-message','-p','-t',pane,'#{pane_pid}']))
        selected={pid};changed=True
        while changed:
            following={n for n,r in rows.items() if r['parent'] in selected};changed=not following<=selected;selected|=following
        descendants=[r for n,r in rows.items() if n in selected and n!=pid]
        loops=[r for r in descendants if 'llamafactory_burn.sh' in r['args']]
        train=[r for r in descendants if 'llamafactory' in r['args'] and 'train' in r['args'] and 'llamafactory_burn.sh' not in r['args']]
        panes[pane]=dict(pid=pid,burn_loops=loops,training_processes=train,
            recent_output=cmd(['tmux','capture-pane','-p','-t',pane,'-S','-35']))
    memory=[int(v) for v in cmd(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']).splitlines()]
    gpu_apps=cmd(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'])
    app_uuids=[line.split(',')[0].strip() for line in gpu_apps.splitlines() if line.strip()]
    ports={}
    for port in (38571,38572,38384):
        with socket.socket() as s:s.settimeout(.3);ports[str(port)]=s.connect_ex(('127.0.0.1',port))==0
    assert not any(ports.values())
    ready=all(len(v['burn_loops'])==1 and v['training_processes'] for v in panes.values()) and all(v>32000 for v in memory) and sorted(app_uuids)==sorted(uuids)
    value=dict(status='passed' if ready else 'waiting_for_burn_load',host=host,time=time.time(),gate=gates,gpu_uuids=uuids,gpu_memory_mib=memory,gpu_apps=gpu_apps,panes=panes,ports_listening=ports,monitor_watchdog=original_monitors,original_monitor_watchdog_pids_unchanged=True,source_sha256=sha(__file__),stop_receipt_sha256=sha(OUT/f'{host}-stop.json'))
    write(OUT/f'{host}.json',value);print(json.dumps(dict(host=host,status=value['status'],memory=memory,ports=ports)))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['gate','bind','stop','snapshot']);p.add_argument('--host',choices=['a800_0','a800_1']);a=p.parse_args()
    if a.command=='gate':print(json.dumps(gate()))
    elif a.command=='bind':bind(a.host)
    elif a.command=='stop':stop(a.host)
    else:snapshot(a.host)
if __name__=='__main__':main()
