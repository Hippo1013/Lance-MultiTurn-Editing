#!/usr/bin/env python3
"""Record model quiescence and accept the completed A800 alpha2 inference shard."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

BASE=Path('/media/datasets/lihaoran/chs/exp0_attention/Lance-infer-on-EdiVal')
JOB=BASE/'outputs/quality_focus_alpha2_a800_20261031_v1'
OUTPUT=BASE/'outputs/quality_focus_alpha2_a800_results_20261031_v1'
RUNTIME=BASE/'runtime/quality_focus_alpha2_a800_20261031_v1'


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.part'); tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)); tmp.replace(path)


def host_snapshot(alias):
    assert alias in {'a800_0','a800_1'}
    rank=int(alias[-1]); launch=read(JOB/'launch.json')
    assert socket.gethostname()==read(JOB/'hosts'/alias/'node.json')['hostname']
    nodes=read(BASE/'outputs/quality_alpha2_20261031_v1/scoring-handoff.json')['a800_model_nodes']
    expected=next(node for node in nodes if node['host']==alias)['env']
    uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    assert uuids==expected['CUDA_VISIBLE_DEVICES'].split(',')
    ips=subprocess.check_output(['hostname','-I'],text=True).split()
    assert expected['VLLM_HOST_IP'] in ips
    rows=[r.strip().split(None,2) for r in subprocess.check_output(['ps','-eo','pid=,ppid=,args='],text=True).splitlines()]
    owned=[r for r in rows if len(r)==3 and (str(RUNTIME) in r[2] or 'vllm' in r[2].lower())]
    panes={}
    for index in (0,1):
        pane=f'{index}:0.0'
        pid=int(subprocess.check_output(['tmux','display-message','-p','-t',pane,'#{pane_pid}'],text=True))
        descendants=[]; frontier={pid}
        while frontier:
            children=[r for r in rows if len(r)==3 and int(r[1]) in frontier]
            descendants.extend(children); frontier={int(r[0]) for r in children}
        burns=[r for r in descendants if 'llamafactory_burn.sh' in r[2]]
        train=[r for r in descendants if 'llamafactory' in r[2] and 'train' in r[2] and 'llamafactory_burn.sh' not in r[2]]
        panes[pane]=dict(pid=pid,burn_loops=burns,train_processes=train)
    listing=subprocess.check_output(['tmux','list-panes','-a','-F','#{session_name}:#{window_index}.#{pane_index} pid=#{pane_pid} command=#{pane_current_command}'],text=True)
    old=read(JOB/f'startup-resources-{alias}.json')['monitor_watchdog']
    def monitors(value):
        return {line.split()[0]:line.split('pid=')[1].split()[0] for line in value.splitlines() if line.startswith(('monitor:','watch_dog:'))}
    assert monitors(listing)==monitors(old)
    ports={}
    for port in (38371,38372,38571,38572,38384):
        with socket.socket() as sock:
            sock.settimeout(.3); ports[str(port)]=sock.connect_ex(('127.0.0.1',port))==0
    cleanup_path=JOB/'hosts'/alias/'cleanup.json'
    cleanup=read(cleanup_path) if cleanup_path.exists() else None
    temp_record=JOB/'vlm'/'hosts'/alias/'temp-directory.txt'
    temp_path=Path(temp_record.read_text().strip())
    memories=[int(value.strip()) for value in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()]
    quiescent=not owned and not ports['38371'] and not ports['38372'] and cleanup is not None and cleanup['state']=='burn_restore_requested'
    burns_ready=all(len(value['burn_loops'])==1 and value['train_processes'] for value in panes.values()) and all(value>1024 for value in memories)
    cache_clean=not temp_path.exists()
    state=read(JOB/'state.json')
    passed=state['state']=='complete' and quiescent and burns_ready and cache_clean
    value=dict(status='passed' if passed else 'waiting_for_quiescence_or_burn_load',time=time.time(),alias=alias,
        hostname=socket.gethostname(),ips=ips,gpu_uuids=uuids,gpu_memory_mib=memories,
        expected_scoring_ip=expected['VLLM_HOST_IP'],ports_listening=ports,
        owned_inference_processes=owned,models_quiescent=quiescent,burns_ready=bool(burns_ready),panes=panes,
        cleanup=cleanup,selector_temp_path=str(temp_path),selector_temp_removed=cache_clean,
        lance_temp_candidates=[str(p) for p in Path('/tmp').glob('umm-quality-focus.*')],
        monitor_watchdog=listing,monitor_watchdog_original_pids_unchanged=True,
        source_sha256=sha(__file__))
    path=JOB/'terminal'/f'{alias}.json'; write(path,value)
    print(json.dumps({k:value[k] for k in ['status','alias','models_quiescent','burns_ready','selector_temp_removed','ports_listening']}))


def accept():
    assert read(JOB/'state.json')['state']=='complete'
    validation=read(OUTPUT/'validation.json')
    assert validation['status']=='passed' and validation['complete'] and validation['turns']==437 and validation['alpha']==2
    sys.path[:0]=[str(RUNTIME/'scripts'),str(RUNTIME/'src')]
    import quality_focus as q
    from lance_mice.focus_completion import read_answer
    plan,items=q.checked_plan(OUTPUT)
    assert len(items)==106 and plan['turns']==437 and validation['fingerprint']==plan['fingerprint']
    assert not read(OUTPUT/'pending-sessions.json')['sessions']
    snapshots=[read(JOB/f'batch-{batch}-preservation.json') for batch in (1,2)]
    combined={}
    for snapshot in snapshots:
        assert snapshot['identity']==q.digest({k:v for k,v in snapshot.items() if k!='identity'})
        assert snapshot['plan_fingerprint']==plan['fingerprint'] and snapshot['runtime_source']==q.source_identity()
        for path,value in snapshot['preserved_files'].items():
            assert path not in combined or combined[path]==value
            combined[path]=value
    assert all(sha(OUTPUT/path)==value for path,value in combined.items())
    expected={}
    for batch in (1,2):
        publication=read(JOB/f'batch-{batch}-repair-publication.json')
        assert publication['status']=='published'
        for row in publication['repairs']:
            key=(row['session'],row['turn']); assert key not in expected; expected[key]=row['identity']
    assert len(expected)==12
    actual=list((OUTPUT/'results').rglob('authorized-repair.json')); assert len(actual)==12
    proofs=[]
    for sidecar in sorted(actual):
        directory=sidecar.parent; sid=str(directory.parent.parent.relative_to(OUTPUT/'results')); turn=int(directory.name)
        note=read(sidecar); raw=read(directory/'response.json'); key=(sid,turn)
        assert expected[key]==note['identity']
        parsed,_,proof=read_answer(raw,directory,raw['request']['instructions']); q.resolve_focus(parsed,raw['request']['instructions'])
        meta=read(OUTPUT/'results'/sid/f'turn_{turn}.json'); backend=meta['backend']; evidence=backend['intervention']
        assert backend['focus_response_reused'] and backend['focus_selection']['selection_repair']['identity']==note['identity']
        assert evidence['status']=='passed' and evidence['branch']=='positive' and evidence['config']['alpha']==2
        assert evidence['selected_positions']==1080 and evidence['unselected_output_exact']
        proofs.append(dict(session=sid,turn=turn,kind=note['repair_kind'],identity=note['identity'],
            sidecar_sha256=sha(sidecar),raw_response_sha256=sha(directory/'response.json'),original_response_reused=True))
    root=OUTPUT/'results'
    counts=dict(pngs=len(list(root.rglob('turn_[1-9]*.png'))),metadata=len(list(root.rglob('turn_[1-9]*.json'))),
        first_responses=len(list(root.rglob('response.json'))),requests=len(list(root.rglob('request.json'))))
    assert set(counts.values())=={437}
    hosts={name:read(JOB/'terminal'/f'{name}.json') for name in ('a800_0','a800_1')}
    assert all(value['status']=='passed' and value['models_quiescent'] for value in hosts.values())
    value=dict(status='passed',complete=True,time=time.time(),sessions=106,turns=437,counts=counts,
        native_validation_path=str(OUTPUT/'validation.json'),native_validation_sha256=sha(OUTPUT/'validation.json'),
        plan_fingerprint=plan['fingerprint'],plan_sha256=sha(OUTPUT/'plan.json'),
        preservation=[dict(batch=s['batch'],identity=s['identity'],files=len(s['preserved_files']),
            pngs=s['generated_pngs'],first_responses=s['first_responses']) for s in snapshots],
        all_original_files_unchanged=True,repairs=proofs,repair_kinds=dict(Counter(row['kind'] for row in proofs)),
        host_evidence={name:dict(path=str(JOB/'terminal'/f'{name}.json'),sha256=sha(JOB/'terminal'/f'{name}.json')) for name in hosts},
        both_hosts_models_quiescent=True,burn_preserved_after_auto_restore=True,scoring_started=False,
        source_sha256=sha(__file__))
    value['identity']=q.digest(value)
    path=JOB/'a800-inference-terminal-acceptance.json'; write(path,value)
    print(json.dumps(dict(status='passed',sessions=106,turns=437,repairs=12,identity=value['identity'],path=str(path))))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('command',choices=['host-snapshot','accept']); p.add_argument('--host')
    a=p.parse_args()
    if a.command=='host-snapshot': host_snapshot(a.host)
    else: accept()


if __name__=='__main__': main()
