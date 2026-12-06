#!/usr/bin/env python3
"""Resume or adopt the only active download: Qwen3.8-Flash-Next-FP8."""
import fcntl
import json
import pathlib
import subprocess
import time

R = pathlib.Path('/home/chs')
J = R / 'download_jobs'
C = R / 'Lance-MultiTurn-Editing/scripts'
RUN = R / 'outputs/quality_judge_pilot_20261029_v1'
ALIAS, NAME = 'qwen38', 'Qwen3.8-Flash-Next-FP8'


def state(key):
    p = J / f'migration-{key}.json'
    return json.loads(p.read_text()).get('state') if p.exists() else None


def verified():
    p = R / 'models' / NAME / 'download-receipt.json'
    if not p.exists():
        return False
    receipt = json.loads(p.read_text())
    manifest = json.loads((J / (NAME + '.manifest.json')).read_text())
    if (receipt.get('status'), receipt.get('repo'), receipt.get('revision')) != (
            'verified', manifest['repo'], manifest['revision']):
        raise ValueError('Download receipt identity differs from the fixed manifest')
    return True


def is_downloader(pid):
    try:
        args = pathlib.Path(f'/proc/{pid}/cmdline').read_bytes().decode().strip('\0').split('\0')
        return (str(C / 'download_quality_judges.py') in args
                and args[args.index('--destination') + 1] == str(R / 'models' / NAME)
                and args[args.index('--manifest') + 1] == str(J / (NAME + '.manifest.json')))
    except (OSError, ValueError, IndexError):
        return False


def report(status, pid, adopted, code=None):
    p = J / (ALIAS + '-download-state.json')
    temporary = p.with_suffix('.tmp')
    temporary.write_text(json.dumps({'state': status, 'pid': pid, 'adopted': adopted,
                                    'returncode': code, 'updated_unix': time.time()}, indent=2) + '\n')
    temporary.replace(p)


def main():
    while not all(state(k) == 'completed' for k in ['baseline', 'env']):
        if any(state(k) == 'failed' for k in ['baseline', 'env']):
            raise RuntimeError('Migration failed; inspect task state before continuing')
        time.sleep(15)
    if not (RUN / 'manifest.json').exists():
        subprocess.run(['python3', str(C / 'quality_judge_pilot.py'), 'prepare'], check=True)
    with (J / 'qwen38-supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if verified():
            report('verified', None, False, 0)
            return
        pidfile = J / (ALIAS + '-bounded.pid')
        pid = int(pidfile.read_text()) if pidfile.exists() else None
        adopted = pid is not None and is_downloader(pid)
        child = None
        if not adopted:
            with (J / (ALIAS + '-bounded.log')).open('ab') as log:
                child = subprocess.Popen([
                    'python3', '-u', str(C / 'download_quality_judges.py'),
                    '--manifest', str(J / (NAME + '.manifest.json')),
                    '--destination', str(R / 'models' / NAME), '--workers', '64',
                    '--transport', 'huggingface', '--proxy-url', 'http://127.0.0.1:7891',
                    '--range-mib', '4', '--request-timeout', '30', '--request-deadline', '120'], stdin=subprocess.DEVNULL, stdout=log,
                    stderr=log, start_new_session=True)
            pid = child.pid
            pidfile.write_text(str(pid))
        report('downloading', pid, adopted)
        print(f'{ALIAS}: {"adopted existing" if adopted else "started"} downloader {pid}', flush=True)
        while is_downloader(pid):
            time.sleep(15)
        code = child.wait() if child else (0 if verified() else 1)
        passed = code == 0 and verified()
        report('verified' if passed else 'failed', pid, adopted, code)
        if not passed:
            raise RuntimeError(f'{ALIAS} download failed: {code}')


if __name__ == '__main__':
    main()
