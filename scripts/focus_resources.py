#!/usr/bin/env python3
"""Per-instance resource samples for the serial co-residency pilot."""
import argparse
import csv
import io
import json
from pathlib import Path
import socket
import subprocess
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stop-file',type=Path,required=True)
    args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        while not args.stop_file.exists():
            sample=dict(time=time.time(),hostname=socket.gethostname())
            for label,fields,scope in [('gpus','uuid,memory.used,memory.total,utilization.gpu','gpu'),
                                       ('processes','gpu_uuid,pid,used_memory','compute-apps')]:
                r=subprocess.run(['nvidia-smi',f'--query-{scope}={fields}','--format=csv,noheader,nounits'],capture_output=True,text=True)
                sample[label]=list(csv.reader(io.StringIO(r.stdout)))
                if r.returncode:sample[label+'_error']=r.stderr
            for name in ('memory.current','memory.max'):
                path=Path('/sys/fs/cgroup')/name
                if path.exists():sample[name]=path.read_text().strip()
            stream.write(json.dumps(sample)+'\n');stream.flush()
            time.sleep(1)


if __name__=='__main__':main()
