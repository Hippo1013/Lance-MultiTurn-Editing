#!/usr/bin/env python3
"""Run the user-assigned alpha10 tail after the A800 alpha5 completion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import run_focus_full as lifecycle

BASE = lifecycle.BASE
PYTHON = lifecycle.PYTHON
ENTRY = Path(__file__).resolve()
read, write = lifecycle.read, lifecycle.write


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(job, output, runtime, previous):
    assert not job.exists() and not output.exists(), 'Fresh task/output required'
    sys.path[:0] = [str(runtime / 'scripts'), str(runtime / 'src')]
    import quality_focus as q
    original_path = BASE / 'outputs/quality_focus_full_a10_20261030_v1/plan.json'
    original = read(original_path)
    data = q.baseline.load_dataset(Path(original['dataset']))
    by_id = {item['session_id']: item for item in data['samples']}
    assert original['sessions'][178:180] == ['mse/mse-008', 'mse/mse-020']
    sessions = original['sessions'][179:]
    turns = sum(len(by_id[sid]['instructions']) for sid in sessions)
    assert len(sessions) == 34 and turns == 115 and sessions[-1] == 'weave/weave-099'
    assert original['alpha'] == 10 and original['dataset_fingerprint'] == data['fingerprint']
    prior = read(previous / 'launch.json')
    assert len(prior['groups']) == 1 and prior['groups'][0]['alpha'] == 5
    plan = dict(original)
    plan.update(run_id='quality-focus-alpha10-a800-tail', sessions=sessions, turns=turns,
                selection='assigned-a800-tail', source=q.source_identity(),
                execution=dict(original['execution'], hostname=socket.gethostname()),
                execution_scope=dict(role='a800', global_first_index_1based=180,
                    global_last_index_1based=213, first_session=sessions[0],
                    last_session=sessions[-1], preceding_session='mse/mse-008',
                    full_plan_fingerprint=original['fingerprint'],
                    full_plan_sha256=sha(original_path), sessions=34, turns=115),
                authorization='2026-10-31 user: after alpha5, directly run alpha10 from mse/mse-020 to the end; batch repairs; A800 only')
    plan.pop('fingerprint')
    plan['fingerprint'] = q.digest(plan)
    output.mkdir(parents=True)
    write(output / 'plan.json', plan)
    checked, items = q.checked_plan(output)
    q.selector_for(checked)
    assert [item['session_id'] for item in items] == sessions
    launch = dict(runtime=str(runtime), service_nodes=prior['service_nodes'],
        master_addr=prior['master_addr'],
        service_output=str(BASE / 'outputs/quality_focus_a10_a800_tail_vlm_20261031_v1'),
        controller_sha256=sha(ENTRY), lifecycle_sha256=sha(Path(lifecycle.__file__)),
        previous_alpha5_job=str(previous), previous_alpha5_output=prior['groups'][0]['output'],
        authorization=plan['authorization'], no_opening_smoke=True,
        batch_repair_policy='finish independent sessions, preserve first responses, then explicitly repair pending',
        groups=[dict(alpha=10, output=str(output), run_id=plan['run_id'],
            fingerprint=plan['fingerprint'], sessions=34, turns=115,
            command=['bash', str(runtime / 'scripts/run_quality_focus.sh'), str(output),
                     plan['run_id'], plan['execution']['gpu_uuid'], '--resume'])])
    job.mkdir(parents=True)
    write(job / 'launch.json', launch)
    write(job / 'scope-validation.json', dict(status='passed', sessions=sessions, turns=115,
        plan_fingerprint=plan['fingerprint'], alpha=10, no_gpu_request=True,
        model_prompt_settings_equal_original=True, latest_image_rule_preserved=True,
        original_full_plan_sha256=sha(original_path), runtime_source=q.source_identity()))
    write(job / 'handoff-state.json', dict(state='waiting_for_alpha5', time=time.time()))
    print(json.dumps(dict(state='prepared', sessions=34, turns=115, output=str(output))))


def readiness(output, runtime):
    """Only explicitly repaired, request-bound first answers can start a replay."""
    sys.path[:0] = [str(runtime / 'scripts'), str(runtime / 'src')]
    from lance_mice.focus_completion import read_answer
    from lance_mice.focus import resolve_focus
    from lance_mice.protocol import digest
    pending = read(output / 'pending-sessions.json')['sessions']
    notes, missing = [], []
    for row in pending:
        directory = output / 'results' / row['session']
        total = len(read(directory / 'session.json')['instructions'])
        turn = next((t for t in range(1, total + 1) if not (directory / f'turn_{t}.json').exists()), None)
        if turn is None:
            missing.append(dict(session=row['session'], reason='Existing output needs review')); continue
        focus = directory / 'focus' / str(turn)
        try:
            assert (focus / 'authorized-repair.json').exists(), 'Explicit repair not saved'
            raw = read(focus / 'response.json')
            value, _, proof = read_answer(raw, focus, raw['request']['instructions'])
            resolve_focus(value, raw['request']['instructions'])
            assert proof
            notes.append(dict(session=row['session'], turn=turn, repair=proof))
        except (OSError, ValueError, TypeError, KeyError, AssertionError) as error:
            missing.append(dict(session=row['session'], turn=turn, reason=str(error)))
    return dict(ready=not missing, missing=missing, notes=notes, identity=digest(notes))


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
            write(job / 'state.json', dict(state='running', alpha=10, batch=batch,
                pid=os.getpid(), expected_turns=115, output=str(output), time=time.time()))
            attempt = 0
            while True:
                log_path = job / f'alpha10-batch-{batch}.log'
                with log_path.open('a') as log:
                    child = subprocess.Popen(group['command'], stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True)
                    code = child.wait()
                lifecycle.stop(child)
                child = None
                if code == 0:
                    break
                tail = log_path.read_text(errors='replace')[-20000:].lower()
                transient = any(x in tail for x in ('cuda out of memory', 'cuda error', 'nccl error',
                    'connection reset', 'broken pipe', 'worker exited', 'engine process failed', 'outofmemoryerror'))
                if not transient or attempt >= 3:
                    raise RuntimeError(f'Worker exited {code}; evidence retained')
                attempt += 1
                write(job / f'batch-{batch}-retry-{attempt}.json', dict(time=time.time(),
                    exit_code=code, reuse_outputs=True, reuse_first_responses=True))
                time.sleep(15 * attempt)
            pending = read(output / 'pending-sessions.json')['sessions']
            if not pending:
                break
            # All independent sessions in this batch have finished. Keep the
            # selector resident while the monitor reviews the collected errors.
            while True:
                if (job / 'stop').exists():
                    raise RuntimeError('Node stopped while waiting for batch repairs')
                check = readiness(output, runtime)
                write(job / 'batch-repair-readiness.json', check)
                write(job / 'state.json', dict(state='awaiting_batch_repairs', batch=batch,
                    alpha=10, pending_sessions=pending, pid=os.getpid(), time=time.time()))
                if check['ready'] and check['identity'] not in used:
                    used.add(check['identity'])
                    write(job / f'batch-{batch}-repair-release.json', dict(check, time=time.time()))
                    break
                time.sleep(15)
        assert lifecycle.retry_command([PYTHON, str(runtime / 'scripts/quality_focus.py'),
            'validate', '--output', str(output)], job / 'alpha10-validate.log')
        receipt = read(output / 'validation.json')
        assert receipt['status'] == 'passed' and receipt['complete'] and receipt['turns'] == 115
        assert receipt['fingerprint'] == group['fingerprint']
        if not lifecycle.retry_command([PYTHON, str(runtime / 'scripts/quality_focus.py'),
                'summarize', '--output', str(output)], job / 'alpha10-summarize.log'):
            write(job / 'summary-warning.json', dict(time=time.time(), validation_passed=True))
        write(job / 'state.json', dict(state='complete', alpha=10, turns=115, sessions=34,
            completed=time.time(), scoring_started=False))
    except BaseException as error:
        lifecycle.stop(child)
        write(job / 'state.json', dict(state='failed', error=repr(error), time=time.time()))
        raise
    finally:
        (job / 'stop').touch()


def quiesce(job, ready, rank):
    config = ready['service_nodes'][rank]
    expected = config['CUDA_VISIBLE_DEVICES'].split(',')
    assert subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).splitlines() == expected
    evidence = dict(hostname=socket.gethostname(), rank=rank, time=time.time(), panes={})
    for index in (0, 1):
        pane = f'{index}:0.0'
        pid = int(subprocess.check_output(['tmux', 'display-message', '-p', '-t', pane, '#{pane_pid}'], text=True))
        rows = subprocess.check_output(['ps', '-eo', 'pid=,ppid=,args='], text=True).splitlines()
        descendants, frontier = {}, {pid}
        while frontier:
            following = set()
            for row in rows:
                fields = row.strip().split(None, 2)
                if len(fields) == 3 and int(fields[1]) in frontier:
                    descendants[int(fields[0])] = fields[2]
                    following.add(int(fields[0]))
            frontier = following
        if descendants:
            assert any('llamafactory_burn.sh' in command for command in descendants.values()), 'Unexpected pane job'
            subprocess.run(['tmux', 'send-keys', '-t', pane, 'C-c'], check=True)
        evidence['panes'][str(index)] = dict(shell_pid=pid, stopped_burn=bool(descendants))
    deadline = time.monotonic() + 180
    while True:
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True)
        children = [subprocess.run(['pgrep', '-P', str(evidence['panes'][str(i)]['shell_pid'])], capture_output=True, text=True).stdout.strip() for i in (0, 1)]
        if not apps.strip() and not any(children):
            break
        if time.monotonic() > deadline:
            raise TimeoutError('Burn did not release; inspect this host')
        time.sleep(3)
    write(job / 'handoff' / f'a800_{rank}-burn-stop.json', evidence)


def watch(job, ready, rank):
    import fcntl
    assert rank in (0, 1)
    with (job / f'handoff-a800_{rank}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous, output = Path(ready['previous_alpha5_job']), Path(ready['previous_alpha5_output'])
        while True:
            if (previous / 'state.json').exists() and read(previous / 'state.json').get('state') == 'complete':
                validation = read(output / 'validation.json')
                assert validation['status'] == 'passed' and validation['complete'] and validation['turns'] == 874
                clean = [previous / 'hosts' / f'a800_{i}' / 'cleanup.json' for i in (0, 1)]
                if all(p.exists() and read(p).get('state') == 'burn_restore_requested' for p in clean):
                    break
            time.sleep(10)
        assert not (job / 'hosts' / f'a800_{rank}').exists(), 'Do not launch twice'
        write(job / f'handoff-state-a800_{rank}.json', dict(state='alpha5_verified_starting_alpha10', time=time.time(),
            alpha5_validation_sha256=sha(output / 'validation.json')))
        # Each instance owns its own watcher. The shared filesystem carries
        # readiness receipts; no server-to-server SSH client is required.
        try:
            quiesce(job, ready, rank)
            deadline = time.monotonic() + 300
            while not all((job / 'handoff' / f'a800_{i}-burn-stop.json').exists() for i in (0, 1)):
                if time.monotonic() > deadline:
                    raise TimeoutError('Other A800 instance did not release its burn')
                time.sleep(3)
            log = job / f'node{rank}.log'
            command = shlex.join([PYTHON, '-u', str(ENTRY), 'node', '--job', str(job), '--rank', str(rank)])
            tmux = ['tmux', 'new-session', '-d', '-s', 'quality-focus-a10-tail',
                    command + ' > ' + shlex.quote(str(log)) + ' 2>&1']
            subprocess.run(tmux, check=True)
            write(job / f'handoff-state-a800_{rank}.json', dict(state='alpha10_node_started', time=time.time(),
                rank=rank, expected_sessions=34, expected_turns=115, monitor_interval_minutes=30))
        except BaseException as error:
            write(job / f'handoff-error-a800_{rank}.json', dict(error=repr(error), time=time.time()))
            apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True)
            if not apps.strip() and not (job / 'hosts' / f'a800_{rank}' / 'node.json').exists():
                lifecycle.restore_burn(rank)
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'watch', 'node', 'coordinate', 'quiesce'])
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--rank', type=int, choices=[0, 1])
    p.add_argument('--runtime', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--previous', type=Path)
    a = p.parse_args()
    if a.command == 'prepare':
        prepare(a.job, a.output, a.runtime, a.previous)
        return
    ready = read(a.job / 'launch.json')
    assert sha(ENTRY) == ready['controller_sha256']
    assert sha(Path(lifecycle.__file__)) == ready['lifecycle_sha256']
    if a.command == 'watch':
        watch(a.job, ready, a.rank)
    elif a.command == 'coordinate':
        coordinate(a.job, ready)
    elif a.command == 'quiesce':
        quiesce(a.job, ready, a.rank)
    else:
        # Reuse the verified two-host service guard and burn cleanup. Its child
        # coordinator must dispatch this scoped controller, not the full plan.
        lifecycle.__file__ = str(ENTRY)
        lifecycle.node(a.job, ready, a.rank)


if __name__ == '__main__':
    main()
