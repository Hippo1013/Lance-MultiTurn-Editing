#!/usr/bin/env python3
"""Own one unchanged alpha2 native-scoring command and its temporary caches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time


def write(path,value):
    temporary=path.with_suffix('.part');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--stage',choices=['detector','vlm','metrics'],required=True)
    args=parser.parse_args();root=args.run.resolve();plan=json.loads((root/'stage-plan.json').read_text())
    assert root==Path('/home/chs/outputs/quality_scoring_alpha2_a100_20261031_v1')
    command=plan['detector_command'] if args.stage=='detector' else plan['queue_commands'][args.stage]
    cache=Path(subprocess.check_output(['mktemp','-d',f'/tmp/umm-alpha2-a100-{args.stage}.XXXXXX'],text=True).strip())
    env=dict(os.environ,**plan['environment'],TMPDIR=str(cache),XDG_CACHE_HOME=str(cache/'cache'),
        TRITON_CACHE_DIR=str(cache/'triton'),TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),
        CUDA_CACHE_PATH=str(cache/'cuda'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    process=None;interrupted=False
    def interrupt(*_):
        nonlocal interrupted
        interrupted=True
        if process is not None:
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    receipt=root/f'{args.stage}-launch.json';state=root/f'{args.stage}-stage.json'
    logpath=root/('detector.log' if args.stage=='detector' else f'formal-{args.stage}.log')
    try:
        with logpath.open('a') as log:
            process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            recorded_env={key:env[key] for key in list(plan['environment'])+['TMPDIR','XDG_CACHE_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','CUDA_CACHE_PATH','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE']}
            write(receipt,dict(command=command,native_command=command,environment=recorded_env,
                supervisor_source=str(Path(__file__).resolve()),supervisor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                supervisor_pid=os.getpid(),child_pid=process.pid,temporary_directory=str(cache),
                stop_policy='Let scoring queues finish naturally; release detector after task acceptance',time=time.time()))
            write(state,dict(state='running',child_pid=process.pid,time=time.time()))
            while process.poll() is None:
                if interrupted:
                    try:process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        try:os.killpg(process.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                    break
                time.sleep(1)
            code=process.wait()
            write(state,dict(state='exited',exit_code=code,time=time.time(),scoring_acceptance_required=True))
            write(root/f'{args.stage}-exit.json',dict(exit_code=code,command=command,time=time.time(),scoring_acceptance_required=True))
    finally:
        if process is not None and process.poll() is None:
            try:os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            process.wait(timeout=30)
        shutil.rmtree(cache)
        write(root/f'{args.stage}-cleanup.json',dict(temporary_directory_removed=str(cache),time=time.time()))
    raise SystemExit(code)


if __name__=='__main__':main()
