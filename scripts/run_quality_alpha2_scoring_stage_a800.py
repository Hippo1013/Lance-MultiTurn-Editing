#!/usr/bin/env python3
"""Own one unchanged A800 native-scoring command, descendant groups and caches."""
import argparse
import atexit
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

BASE=Path('/media/datasets/lihaoran/chs/exp0_attention/Lance-infer-on-EdiVal')
RUN=BASE/'outputs/quality_scoring_alpha2_a800_20261031_v1'
HANDOFF=BASE/'outputs/quality_alpha2_20261031_v1/scoring-handoff.json'


def write(path,value):
    temporary=path.with_name(path.name+'.part'); temporary.write_text(json.dumps(value,indent=2)+'\n'); temporary.replace(path)


def proc_table():
    rows=[]
    for line in subprocess.check_output(['ps','-eo','pid=,ppid=,pgid=,stat='],text=True).splitlines():
        pid,parent,group,state=line.split()
        try: token=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()[19]
        except (FileNotFoundError,ProcessLookupError): continue
        rows.append((int(pid),int(parent),int(group),state,token))
    return rows


def run_owned(command,environment,root,stage,prefix):
    cache=Path(subprocess.check_output(['mktemp','-d',f'/tmp/{prefix}.XXXXXX'],text=True).strip())
    atexit.register(shutil.rmtree,cache,ignore_errors=True)
    env=dict(os.environ)
    env.update(environment)
    env.update(dict(TMPDIR=str(cache),XDG_CACHE_HOME=str(cache/'cache'),
        TRITON_CACHE_DIR=str(cache/'triton'),TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),
        CUDA_CACHE_PATH=str(cache/'cuda'),VLLM_CACHE_ROOT=str(cache/'vllm'),
        FLASHINFER_WORKSPACE_BASE=str(cache/'flashinfer'),TORCH_EXTENSIONS_DIR=str(cache/'extensions'),
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1'))
    attempt=root/'stage-control'/stage/str(time.time_ns()); attempt.mkdir(parents=True)
    process=None; interrupted=False; tracked={}; code=None; cleanup=None
    def collect():
        if process is None: return
        rows=proc_table(); selected={process.pid}; changed=True
        while changed:
            following={pid for pid,parent,_,_,_ in rows if parent in selected}
            changed=not following <= selected; selected |= following
        for pid,_,group,state,token in rows:
            if pid in selected and not state.startswith('Z'):
                assert group>1 and group!=os.getpgrp()
                tracked.setdefault(group,{})[pid]=token
    def live_groups():
        return sorted({group for pid,_,group,state,token in proc_table()
            if group in tracked and tracked[group].get(pid)==token and not state.startswith('Z')})
    def notify(*_):
        nonlocal interrupted
        interrupted=True
    previous={sig:signal.getsignal(sig) for sig in (signal.SIGTERM,signal.SIGINT)}
    for sig in previous: signal.signal(sig,notify)
    logpath=root/('detector.log' if stage=='detector' else f'formal-{stage}.log')
    try:
        with logpath.open('a') as log:
            process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            collect()
            keys=list(environment)+['TMPDIR','XDG_CACHE_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','CUDA_CACHE_PATH','VLLM_CACHE_ROOT','FLASHINFER_WORKSPACE_BASE','TORCH_EXTENSIONS_DIR','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','PYTHONDONTWRITEBYTECODE']
            launch=dict(command=command,native_command=command,environment={key:env[key] for key in keys},
                supervisor_source=str(Path(__file__).resolve()),supervisor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                supervisor_pid=os.getpid(),child_pid=process.pid,child_pgid=process.pid,temporary_directory=str(cache),
                attempt_directory=str(attempt),time=time.time())
            write(attempt/'launch.json',launch); write(root/f'{stage}-launch.json',launch)
            write(root/f'{stage}-stage.json',dict(state='running',child_pid=process.pid,time=time.time(),attempt_directory=str(attempt)))
            while process.poll() is None:
                collect()
                if interrupted: break
                time.sleep(.2)
            if not interrupted: code=process.wait()
    finally:
        collect()
        # Native workers use their own sessions. Only groups whose process
        # identities were observed under this exact owned child are signalled.
        for group in live_groups():
            try: os.killpg(group,signal.SIGTERM)
            except ProcessLookupError: pass
        if process is not None:
            try: code=process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                for group in live_groups():
                    try: os.killpg(group,signal.SIGKILL)
                    except ProcessLookupError: pass
                code=process.wait(timeout=10)
        deadline=time.monotonic()+3
        while live_groups() and time.monotonic()<deadline: time.sleep(.1)
        for group in live_groups():
            try: os.killpg(group,signal.SIGKILL)
            except ProcessLookupError: pass
        deadline=time.monotonic()+3
        while live_groups() and time.monotonic()<deadline: time.sleep(.1)
        remaining=live_groups()
        shutil.rmtree(cache)
        cleanup=dict(time=time.time(),temporary_directory=str(cache),temporary_directory_removed=not cache.exists(),
            owned_groups=list(tracked),remaining_live_owned_groups=remaining,owned_process_groups_stopped=not remaining,
            interrupted=interrupted,exit_code=code,attempt_directory=str(attempt))
        write(attempt/'cleanup.json',cleanup); write(root/f'{stage}-cleanup.json',cleanup)
        exited=dict(state='exited',exit_code=code,time=time.time(),interrupted=interrupted,scoring_acceptance_required=True)
        write(attempt/'exit.json',exited); write(root/f'{stage}-exit.json',exited); write(root/f'{stage}-stage.json',exited)
        for sig,handler in previous.items(): signal.signal(sig,handler)
        assert not remaining, f'Owned groups remain: {remaining}'
    return code


def self_test():
    temporary=Path(subprocess.check_output(['mktemp','-d','/tmp/umm-alpha2-a800-stage-test.XXXXXX'],text=True).strip())
    supervisors=[]; results=[]
    try:
        for mode in ('normal','signal'):
            root=temporary/mode; root.mkdir()
            process=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--_test-case',mode,'--_test-root',str(root)],start_new_session=True)
            supervisors.append(process)
            deadline=time.monotonic()+10
            while not (root/'dummy.json').exists() and time.monotonic()<deadline: time.sleep(.05)
            assert (root/'dummy.json').exists()
            if mode=='signal':
                time.sleep(.25); process.send_signal(signal.SIGTERM)
            process.wait(timeout=15)
            launch=json.loads((root/f'{mode}-launch.json').read_text()); cleanup=json.loads((root/f'{mode}-cleanup.json').read_text())
            assert cleanup['owned_process_groups_stopped'] and cleanup['temporary_directory_removed']
            assert len(cleanup['owned_groups'])>=2, 'Nested new-session worker must be tracked'
            assert not Path(launch['temporary_directory']).exists()
            if mode=='normal': assert process.returncode==0
            results.append(dict(case=mode,owned_groups=len(cleanup['owned_groups']),all_stopped=True,cache_removed=True))
    finally:
        for process in supervisors:
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=10)
                except subprocess.TimeoutExpired: os.killpg(process.pid,signal.SIGKILL); process.wait()
        shutil.rmtree(temporary)
    print(json.dumps(dict(status='passed',self_test=results,temporary_root_removed=not temporary.exists(),no_models_or_native_requests=True)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--stage',choices=['detector','vlm','metrics'])
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--_test-case',choices=['normal','signal'])
    parser.add_argument('--_test-root',type=Path)
    args=parser.parse_args()
    if args.self_test: self_test(); return
    if args._test_case:
        root=args._test_root.resolve(); assert root.parent.name.startswith('umm-alpha2-a800-stage-test.')
        dummy="import subprocess,sys,json,time,os; from pathlib import Path; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(300)'],start_new_session=True); Path(sys.argv[1]).write_text(json.dumps({'pid':os.getpid(),'grandchild':p.pid})); time.sleep(float(sys.argv[2]))"
        seconds='.5' if args._test_case=='normal' else '300'
        code=run_owned([sys.executable,'-c',dummy,str(root/'dummy.json'),seconds],
            {'PYTHONDONTWRITEBYTECODE':'1','NO_PROXY':'127.0.0.1,localhost'},root,args._test_case,f'umm-alpha2-a800-test-{args._test_case}')
        raise SystemExit(code)
    root=args.run.resolve(); assert root==RUN and args.stage
    plan=json.loads(HANDOFF.read_text()); scope=json.loads((root/'execution-scope.json').read_text())
    assert scope['status']=='prepared' and scope['sessions']==106 and scope['turns']==437
    inference=json.loads((BASE/'outputs/quality_focus_alpha2_a800_20261031_v1/a800-inference-terminal-acceptance.json').read_text())
    assert inference['status']=='passed' and inference['both_hosts_models_quiescent']
    command=plan['a800_detector'] if args.stage=='detector' else plan['a800_queues'][args.stage]
    if args.dry_run:
        print(json.dumps(dict(stage=args.stage,command=command,environment=plan['scoring_env'],
            cache_prefix=f'/tmp/umm-alpha2-a800-{args.stage}.XXXXXX',model_or_queue_started=False)))
        return
    code=run_owned(command,plan['scoring_env'],root,args.stage,f'umm-alpha2-a800-{args.stage}')
    raise SystemExit(code)


if __name__=='__main__': main()
