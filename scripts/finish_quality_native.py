#!/usr/bin/env python3
"""Release this task's services after native scoring, then run the offline audit."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

RUN = Path('/home/chs/outputs/quality_native_pilot_20261030_v1')


def write(name, value):
    p = RUN / name
    temp = p.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(p)


def main():
    while not all((RUN / 'results' / d / 'completion.json').exists() for d in ['mse', 'weave', 'lme', 'mice']):
        time.sleep(5)
    write('release-model.json', {'reason': 'All four native VLM dataset evaluations have completed', 'unix': time.time()})
    for name in ['reward', 'detector']:
        pid = int((RUN / (name + '.pid')).read_text())
        path = Path(f'/proc/{pid}/cmdline')
        if path.exists():
            assert b'quality_native_mice_service.py' in path.read_bytes()
            os.killpg(pid, signal.SIGTERM)
    while not all((RUN / 'results' / d / 'completion.json').exists() for d in ['compbench', 'i2ebench', 'lme', 'magicbrush', 'mice', 'mse', 'omni', 'weave']):
        time.sleep(5)
    with (RUN / 'validation.log').open('x') as log:
        subprocess.run([sys.executable, '-u', str(Path(__file__).parent / 'validate_quality_native.py')], stdout=log, stderr=subprocess.STDOUT, check=True)
    write('completion.json', {'state': 'scored_and_audited', 'sessions': 8, 'available_turns': 40, 'completed_unix': time.time(), 'viewer_retained': True})


if __name__ == '__main__':
    main()
