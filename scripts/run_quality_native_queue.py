#!/usr/bin/env python3
"""Sequential native dataset queue with explicit per-process exit evidence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

RUN = Path('/home/chs/outputs/quality_native_pilot_20261030_v1')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('kind', choices=['vlm', 'metrics'])
    a = p.parse_args()
    entries = [('mse', 'quality_native_pilot.py'), ('weave', 'quality_native_pilot.py'), ('lme', 'quality_native_pilot.py')] if a.kind == 'vlm' else [(d, 'quality_native_metrics.py') for d in ['i2ebench', 'compbench', 'magicbrush', 'omni']]
    code = Path(__file__).resolve().parent
    for ds, script in entries:
        args = [sys.executable, '-u', str(code / script)]
        if a.kind == 'vlm':
            args += ['score']
        args += ['--dataset', ds]
        print('NATIVE_DATASET_START', ds, flush=True)
        result = subprocess.run(args)
        with (RUN / (a.kind + '-queue-events.jsonl')).open('a') as f:
            f.write(json.dumps({'dataset': ds, 'args': args, 'exit_code': result.returncode, 'unix': time.time()}) + '\n')
        if result.returncode:
            raise SystemExit(result.returncode)
    print('NATIVE_QUEUE_COMPLETED', a.kind, flush=True)


if __name__ == '__main__':
    main()
