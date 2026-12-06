#!/usr/bin/env python3
"""Validate the completed A100 alpha=2 shard using its own frozen native audit."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    read = lambda p: json.loads(p.read_text())
    completion = read(args.output / 'completion.json')
    assert completion['complete'] and completion['expected_turns'] == completion['pairs'] == 437
    assert not completion['pending_sessions']
    assert read(args.job / 'cleanup.json')['owned_process_groups_stopped']
    plan = read(args.output / 'plan.json')
    assert plan['alpha'] == 2 and plan['turns'] == 437 and len(plan['sessions']) == 107
    existing = args.output / 'validation.json'
    if existing.exists():
        valid = read(existing)
        assert valid['status'] == 'passed' and valid['complete'] and valid['turns'] == 437
        assert valid['fingerprint'] == plan['fingerprint']
        print(json.dumps(valid)); return
    temp = Path(subprocess.check_output(['mktemp', '-d', '/tmp/umm-alpha2-a100-validation.XXXXXX'], text=True).strip())
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='',
        PYTHONPATH=str(args.runtime / 'src'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        LANCE_FOCUS_SELECTION_POLICY='compatible', TMPDIR=str(temp), XDG_CACHE_HOME=str(temp/'cache'),
        TORCHINDUCTOR_CACHE_DIR=str(temp/'inductor'), TRITON_CACHE_DIR=str(temp/'triton'),
        NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost',
        LD_LIBRARY_PATH='/home/chs/tools/cuda-compat/compat:/home/chs/envs/quality-judge/lib:' + os.environ.get('LD_LIBRARY_PATH', ''))
    command = ['/home/chs/envs/quality-judge/bin/python', '-B', '-u',
        str(args.runtime / 'scripts/quality_focus_a100.py'), 'validate', '--output', str(args.output)]
    try:
        with (args.job / 'final-validation.log').open('a') as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        valid = read(existing)
        assert valid['status'] == 'passed' and valid['complete'] and valid['turns'] == 437
        assert valid['fingerprint'] == plan['fingerprint'] and valid['alpha'] == 2
        print(json.dumps(valid))
    finally:
        shutil.rmtree(temp)
        (args.job / 'validation-cleanup.json').write_text(json.dumps({
            'temporary_directory_removed': str(temp), 'time': time.time()}, indent=2) + '\n')


if __name__ == '__main__':
    main()
