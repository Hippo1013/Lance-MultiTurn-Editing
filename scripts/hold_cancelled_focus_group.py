#!/usr/bin/env python3
"""Hold a cancelled group's worker lock without interrupting another group."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--job',type=Path,required=True)
    a=p.parse_args()
    receipt=a.job/'alpha10-cancellation-lease.json'
    def write(state):
        value=dict(state=state,pid=os.getpid(),time=time.time(),
                   lock=str(a.output/'worker.lock'),cancelled_alpha=10,
                   reason='User moved alpha10 to A100 in another chat; this A800 job is alpha5 only')
        tmp=receipt.with_suffix('.part')
        tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(receipt)
    with (a.output/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write('held')
        while not (a.job/'stop').exists():
            time.sleep(2)
        write('released_after_job_stop')

if __name__=='__main__':main()
