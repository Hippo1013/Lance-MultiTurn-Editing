#!/usr/bin/env python3
"""Read a compact alpha2 inference snapshot without invoking either model."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import time


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def tail(path):
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - 2400))
        return stream.read().decode(errors='replace')[-1800:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path)
    args = parser.parse_args()
    now = time.time()
    plan = read(args.output / 'plan.json')
    images = sorted((args.output / 'results').glob('*/*/turn_*.png'))
    images = [p for p in images if p.name != 'turn_0_input.png']
    pairs = [p for p in images if p.with_suffix('.json').is_file()]
    latest = max((p.stat().st_mtime for p in pairs), default=None)
    pending = read(args.output / 'pending-sessions.json')
    value = dict(time=now, hostname=socket.gethostname(), control=str(args.control),
        output=str(args.output), state=read(args.control / 'state.json'),
        status=read(args.output / 'status.json'), png=len(images), pairs=len(pairs),
        latest_pair_age_seconds=now-latest if latest else None,
        expected_turns=plan['turns'] if plan else 437,
        expected_sessions=len(plan['sessions']) if plan else None,
        alpha=plan['alpha'] if plan else None,
        pending=pending, validation=read(args.output / 'validation.json'),
        startup_acceptance=read(args.control / 'startup-acceptance.json'),
        cleanup=read(args.control / 'cleanup.json'))
    value['gpus'] = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,uuid,memory.used,utilization.gpu',
        '--format=csv,noheader'], text=True).strip().splitlines()
    value['compute_apps'] = subprocess.check_output(['nvidia-smi',
        '--query-compute-apps=gpu_uuid,pid,process_name',
        '--format=csv,noheader'], text=True).strip().splitlines()
    logs = list(args.control.glob('alpha2-batch-*.log'))
    logs += [args.control / 'worker.log', args.control / 'selector.log']
    value['logs'] = {p.name: dict(age_seconds=now-p.stat().st_mtime,
        tail=tail(p)) for p in logs if p.is_file()}
    if args.snapshot:
        previous = read(args.snapshot)
        if previous:
            value['since_previous'] = dict(seconds=now-previous['time'],
                pairs=len(pairs)-previous['pairs'])
        temporary = args.snapshot.with_name(args.snapshot.name + '.part')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
        temporary.replace(args.snapshot)
    print(json.dumps(value, ensure_ascii=False))


if __name__ == '__main__':
    main()
