#!/usr/bin/env python3
"""Summarize validated first outputs and capture the post-run resource state."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo


def read(path):
    return json.loads(path.read_text())


def summarize(output):
    plan = read(output / 'plan.json')
    validation = read(output / 'validation.json')
    lifecycle = read(output / 'lifecycle-exit.json')
    state = read(output / 'hosts/a800_0/gpu0/status.json')
    dataset = read(Path(plan['dataset_root']) / 'dataset.json')
    if (validation['status'], validation['sessions'], validation['output_images']) != ('passed', 213, 874):
        raise ValueError('Formal validation did not pass')
    if state['state'] != 'completed' or lifecycle['exit_code'] != 0:
        raise ValueError('Worker did not finish successfully')
    if not lifecycle['temporary_directory_removed'] or Path(lifecycle['temporary_directory']).exists():
        raise ValueError('Temporary directory remains')
    root = output / 'hosts/a800_0/gpu0/results'
    expected = {s['session_id']: len(s['instructions']) for s in dataset['samples']}
    found = {str(p.parent.relative_to(root)) for p in root.rglob('session.json')}
    if found != set(expected) or set(state['completed']) != set(expected):
        raise ValueError('Coverage mismatch')
    totals = {}
    for sid, turns in expected.items():
        directory = root / sid
        files = list(directory.glob('turn_*.json'))
        images = set(p.name for p in directory.glob('turn_*.png'))
        if len(files) != turns or images != {'turn_0_input.png'} | {f'turn_{i}.png' for i in range(1, turns + 1)}:
            raise ValueError(f'Output count mismatch: {sid}')
        ds = sid.split('/')[0]
        total = totals.setdefault(ds, dict(sessions=0, turns=0, inference_seconds=0.0, peak_memory_bytes=0))
        total['sessions'] += 1
        for file in files:
            record = read(file)
            total['turns'] += 1
            total['inference_seconds'] += record['wall_seconds']
            total['peak_memory_bytes'] = max(total['peak_memory_bytes'], record['backend']['peak_memory_bytes'])
    running, burns = [], Counter()
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args = (proc / 'cmdline').read_bytes().decode(errors='replace').strip('\0').split('\0')
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(Path(arg).name == 'quality_eval.py' for arg in args) and 'run' in args:
            running.append(int(proc.name))
        if args and Path(args[0]).name == 'bash' and any(Path(arg).name == 'llamafactory_burn.sh' for arg in args) and args[-1] in ('0', '1'):
            burns[args[-1]] += 1
    if running or burns != {'0': 1, '1': 1}:
        raise ValueError(f'Unexpected process state: inference={running}, burn_loops={dict(burns)}')
    gpu_csv = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    gpu_rows = [line.split(',') for line in gpu_csv.splitlines()]
    gpu0 = next(row for row in gpu_rows if row[0].strip() == '0')
    if int(gpu0[2]) <= 0 or int(gpu0[3]) == 0:
        raise ValueError('GPU0 burn has not reached active load yet; retry the read-only summary later')
    panes = subprocess.check_output(['tmux', 'list-panes', '-a', '-F', '#{session_name}:#{window_index}.#{pane_index} pid=#{pane_pid} command=#{pane_current_command}'], text=True)
    if 'monitor:0.0 ' not in panes or 'watch_dog:0.0 ' not in panes:
        raise ValueError('Expected monitoring sessions are absent')
    tz = ZoneInfo('Asia/Shanghai')
    receipts = {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in
                ('plan.json', 'validation.json', 'lifecycle-exit.json', 'dataset-audit.json', 'environment.json')}
    return dict(status='completed_and_verified', sessions=213, turns=874,
                started=datetime.fromtimestamp(state['started'], tz).isoformat(),
                finished=datetime.fromtimestamp(state['finished'], tz).isoformat(),
                worker_wall_seconds=state['finished'] - state['started'],
                inference_seconds=sum(s['inference_seconds'] for s in totals.values()),
                by_dataset=totals, receipt_sha256=receipts, running_inference_pids=running,
                burn_loops=dict(burns), gpu_snapshot=gpu_csv, tmux_snapshot=panes,
                gpu0_burn_pane=subprocess.check_output(['tmux', 'capture-pane', '-p', '-t', '0:0.0', '-S', '-5'], text=True),
                temporary_directory_removed=True, scoring_started=False,
                observed_at=datetime.now(tz).isoformat())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.output)
    with (args.output / 'completion.json').open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
