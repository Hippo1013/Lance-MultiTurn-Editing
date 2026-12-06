#!/usr/bin/env python3
"""Run the fixed A800 assignment for the alpha=2 quality-set ablation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import run_focus_full as lifecycle
import run_focus_a800_tail as tail

BASE, PYTHON = lifecycle.BASE, lifecycle.PYTHON
ENTRY = Path(__file__).resolve()
read, write = lifecycle.read, lifecycle.write


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(args):
    assert not args.job.exists() and not args.output.exists(), 'Fresh task required'
    sys.path[:0] = [str(args.runtime / 'scripts'), str(args.runtime / 'src')]
    import quality_focus as q
    original_path = BASE / 'outputs/quality_focus_a10_a800_tail_20261031_v1/plan.json'
    original = read(original_path)
    manifest = read(args.manifest)
    assigned = manifest['assignments']['a800']
    sessions = assigned['sessions']
    assert len(sessions) == len(set(sessions)) and sessions
    data = q.baseline.load_dataset(Path(original['dataset']))
    by_id = {item['session_id']: item for item in data['samples']}
    turns = sum(len(by_id[sid]['instructions']) for sid in sessions)
    assert turns == assigned['turns']
    assert manifest['dataset_fingerprint'] == original['dataset_fingerprint'] == data['fingerprint']
    full = read(BASE / 'outputs/quality_focus_full_a10_20261030_v1/plan.json')
    assert sessions == [sid for sid in full['sessions'] if sid in set(sessions)]
    assert not set(sessions).intersection(manifest['assignments']['a100']['sessions'])
    assert set(sessions) | set(manifest['assignments']['a100']['sessions']) == set(full['sessions'])
    prior = read(BASE / 'outputs/quality_focus_a10_a800_tail_control_20261031_v1/launch.json')
    plan = dict(original)
    plan.update(run_id='quality-focus-alpha2-a800', alpha=2.0, sessions=sessions,
                turns=turns, selection='assigned-alpha2-a800', source=q.source_identity(),
                execution=dict(original['execution'], hostname=socket.gethostname()),
                execution_scope=dict(role='a800', manifest_sha256=sha(args.manifest),
                    sessions=len(sessions), turns=turns, full_experiment_turns=874),
                authorization='2026-10-31 user: alpha=2 ablation, balanced A100/A800, final consolidation on A800_0')
    plan.pop('fingerprint')
    plan['fingerprint'] = q.digest(plan)
    args.output.mkdir(parents=True)
    write(args.output / 'plan.json', plan)
    checked, items = q.checked_plan(args.output)
    q.selector_for(checked)
    assert [item['session_id'] for item in items] == sessions
    assert plan['selector'] == original['selector']
    args.job.mkdir(parents=True)
    write(args.job / 'assignment.json', manifest)
    launch = dict(runtime=str(args.runtime), service_nodes=prior['service_nodes'],
        master_addr=prior['master_addr'], service_output=str(args.job / 'vlm'),
        controller_sha256=sha(ENTRY), lifecycle_sha256=sha(Path(lifecycle.__file__)),
        tail_sha256=sha(Path(tail.__file__)), assignment_sha256=sha(args.manifest),
        batch_repair_policy='finish independent sessions, preserve first evidence, await reviewed repairs',
        groups=[dict(alpha=2, output=str(args.output), run_id=plan['run_id'],
            fingerprint=plan['fingerprint'], sessions=len(sessions), turns=turns,
            command=['bash', str(args.runtime / 'scripts/run_quality_focus.sh'),
                str(args.output), plan['run_id'], plan['execution']['gpu_uuid'], '--resume'])])
    write(args.job / 'launch.json', launch)
    write(args.job / 'deployment-validation.json', dict(status='passed', alpha=2,
        sessions=len(sessions), turns=turns, prompt_equal_original=True,
        source=q.source_identity(), original_plan_sha256=sha(original_path),
        assignment_sha256=sha(args.manifest), gpu_requested=False))
    print(json.dumps(dict(status='prepared', sessions=len(sessions), turns=turns)))


def coordinate(job, ready):
    group = ready['groups'][0]
    output, runtime = Path(group['output']), Path(ready['runtime'])
    child = None
    def interrupted(*_):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        write(job / 'state.json', dict(state='waiting_for_vlm', pid=os.getpid(), time=time.time()))
        deadline = time.monotonic() + 1800
        while True:
            if (job / 'stop').exists():
                raise RuntimeError('Node stopped before readiness')
            try:
                with urllib.request.urlopen('http://127.0.0.1:38372/v1/models', timeout=3) as response:
                    assert any(m['id'] == 'Qwen/Qwen3.8-Flash-Next-FP8' for m in json.load(response)['data'])
                break
            except (OSError, ValueError, AssertionError):
                if time.monotonic() > deadline:
                    raise TimeoutError('VLM readiness timed out')
                time.sleep(5)
        batch, used = 0, set()
        while True:
            batch += 1
            write(job / 'state.json', dict(state='running', alpha=2, batch=batch,
                pid=os.getpid(), expected_turns=group['turns'], output=str(output), time=time.time()))
            attempt = 0
            while True:
                log_path = job / f'alpha2-batch-{batch}.log'
                with log_path.open('a') as log:
                    child = subprocess.Popen(group['command'], stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True)
                    code = child.wait()
                lifecycle.stop(child)
                child = None
                if code == 0:
                    break
                tail_log = log_path.read_text(errors='replace')[-20000:].lower()
                transient = any(x in tail_log for x in ('cuda out of memory', 'cuda error',
                    'nccl error', 'connection reset', 'broken pipe', 'worker exited',
                    'engine process failed', 'outofmemoryerror'))
                if not transient or attempt >= 3:
                    raise RuntimeError(f'Worker exited {code}; first evidence retained')
                attempt += 1
                write(job / f'batch-{batch}-retry-{attempt}.json', dict(time=time.time(),
                    exit_code=code, reuse_outputs=True, reuse_first_responses=True))
                time.sleep(15 * attempt)
            pending = read(output / 'pending-sessions.json')['sessions']
            if not pending:
                break
            while True:
                if (job / 'stop').exists():
                    raise RuntimeError('Node stopped while awaiting pending review')
                check = tail.readiness(output, runtime)
                write(job / 'batch-repair-readiness.json', check)
                write(job / 'state.json', dict(state='awaiting_batch_repairs', batch=batch,
                    alpha=2, pending_sessions=pending, pid=os.getpid(), time=time.time()))
                if check['ready'] and check['identity'] not in used:
                    used.add(check['identity'])
                    write(job / f'batch-{batch}-repair-release.json', dict(check, time=time.time()))
                    break
                time.sleep(15)
        assert lifecycle.retry_command([PYTHON, str(runtime / 'scripts/quality_focus.py'),
            'validate', '--output', str(output)], job / 'alpha2-validate.log')
        receipt = read(output / 'validation.json')
        assert receipt['status'] == 'passed' and receipt['complete'] and receipt['turns'] == group['turns']
        assert receipt['fingerprint'] == group['fingerprint']
        if not lifecycle.retry_command([PYTHON, str(runtime / 'scripts/quality_focus.py'),
                'summarize', '--output', str(output)], job / 'alpha2-summarize.log'):
            write(job / 'summary-warning.json', dict(time=time.time(), validation_passed=True))
        write(job / 'state.json', dict(state='complete', alpha=2, turns=group['turns'],
            sessions=group['sessions'], completed=time.time(), scoring_started=False))
    except BaseException as error:
        lifecycle.stop(child)
        write(job / 'state.json', dict(state='failed', error=repr(error), time=time.time()))
        raise
    finally:
        (job / 'stop').touch()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'node', 'coordinate', 'quiesce'])
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--rank', type=int, choices=[0, 1])
    p.add_argument('--runtime', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--manifest', type=Path)
    a = p.parse_args()
    if a.command == 'prepare':
        prepare(a)
        return
    ready = read(a.job / 'launch.json')
    assert sha(ENTRY) == ready['controller_sha256']
    assert sha(Path(lifecycle.__file__)) == ready['lifecycle_sha256']
    assert sha(Path(tail.__file__)) == ready['tail_sha256']
    if a.command == 'coordinate':
        coordinate(a.job, ready)
    elif a.command == 'quiesce':
        tail.quiesce(a.job, ready, a.rank)
    else:
        lifecycle.__file__ = str(ENTRY)
        lifecycle.node(a.job, ready, a.rank)


if __name__ == '__main__':
    main()
