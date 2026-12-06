#!/usr/bin/env python3
"""Keep the resident selector while retrying explicitly repaired pending sessions."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def read(path):
    return json.loads(path.read_text())


def state(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
    except FileNotFoundError:
        return None


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True)
    p.add_argument('--coordinator',type=int,required=True);p.add_argument('--worker-wrapper',type=int,required=True)
    a=p.parse_args();ready=read(a.job/'launch.json');assert len(ready['groups'])==1 and ready['groups'][0]['alpha']==5
    group=ready['groups'][0];output=Path(group['output'])
    command=Path(f'/proc/{a.coordinator}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert 'run_focus_full.py coordinate' in command and str(a.job) in command
    wrapper=Path(f'/proc/{a.worker_wrapper}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert 'run_quality_focus.sh' in wrapper and str(output) in wrapper
    assert not (a.job/'stop').exists()

    def receipt(label, **extra):
        v=dict(state=label,time=time.time(),coordinator=a.coordinator,original_wrapper=a.worker_wrapper,**extra)
        t=a.job/'retry-state.json.part';t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(a.job/'retry-state.json')

    # Only pause the coordinator waiting for its child; both model services and
    # the original worker continue. Node guards retain their normal lifecycle.
    os.kill(a.coordinator,signal.SIGSTOP)
    try:
        receipt('original_worker_running_coordinator_held')
        while state(a.worker_wrapper) not in (None,'Z'):
            if (a.job/'stop').exists():raise RuntimeError('Node stopped')
            time.sleep(3)
        for attempt in range(1,5):
            pending=read(output/'pending-sessions.json')['sessions']
            if not pending:break
            deadline=time.monotonic()+900
            while True:
                needed=[]
                for item in pending:
                    d=output/'results'/item['session']
                    total=len(read(d/'session.json')['instructions'])
                    turn=next(t for t in range(1,total+1) if not (d/f'turn_{t}.json').exists())
                    if not (d/'focus'/str(turn)/'authorized-repair.json').exists():needed.append([item['session'],turn])
                if not needed:break
                receipt('waiting_for_explicit_repairs',needed=needed,attempt=attempt)
                if time.monotonic()>deadline:raise TimeoutError('Explicit repair wait expired; release normal cleanup')
                if (a.job/'stop').exists():raise RuntimeError('Node stopped')
                time.sleep(5)
            receipt('retry_running',attempt=attempt,pending=pending)
            with (a.job/f'alpha5-completion-retry-{attempt}.log').open('x') as log:
                result=subprocess.run(group['command'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            if result.returncode:raise RuntimeError(f'Repair retry exited {result.returncode}; release normal cleanup')
        receipt('retries_finished',pending=read(output/'pending-sessions.json')['sessions'])
    finally:
        if state(a.coordinator) not in (None,'Z'):os.kill(a.coordinator,signal.SIGCONT)


if __name__=='__main__':main()
