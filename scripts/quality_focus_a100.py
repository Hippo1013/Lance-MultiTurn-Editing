#!/usr/bin/env python3
"""A100 adaptation of the frozen r11 experiment with a two-turn opening smoke."""
import hashlib
import json
import os
from pathlib import Path
import socket
import time

os.environ['LANCE_FOCUS_SELECTION_POLICY'] = 'compatible'
import quality_focus as q
import lance_mice.focus_selector as selector_module
from lance_mice.focus_compatible import POLICY

ROOT = Path('/home/chs')
q.baseline.ROOT = ROOT
q.baseline.DATASET = ROOT / 'dataset/优质评测样本'
selector_module.SERVING['kv_cache_memory_bytes'] = 2147483648
selector_module.SERVING['sampler'] = 'native'
selector_module.SERVING['selection_policy'] = POLICY

original_identity = q.selector_model_identity
original_prepare = q.prepare
original_source_identity = q.source_identity


def source_identity():
    paths = original_source_identity()
    for name in ['scripts/quality_focus_a100.py', 'scripts/run_quality_focus_a100.py',
                 'src/lance_mice/focus_compatible.py']:
        paths[name] = hashlib.sha256((q.PROJECT / name).read_bytes()).hexdigest()
    return dict(sorted(paths.items()))


def model_identity(receipt, patch):
    if receipt.get('status') == 'verified':
        manifest = q.baseline.read(ROOT / 'download_jobs/Qwen3.8-Flash-Next-FP8.manifest.json')
        q.require(receipt['revision'] == manifest['revision'] and receipt['repo'] == manifest['repo'], 'VLM version mismatch')
        files = {}
        for row in manifest['files']:
            lfs = row.get('lfs') or {}
            files[row['rfilename']] = dict(bytes=row['size'], lfs_sha256=lfs.get('sha256') or lfs.get('oid'))
        normalized = dict(receipt, status='downloaded', destination=str(ROOT / 'models/Qwen3.8-Flash-Next-FP8'), files=files)
        result = original_identity(normalized, patch)
        result['original_download_receipt'] = dict(status=receipt['status'], completed_unix=receipt.get('completed_unix'))
        return result
    return original_identity(receipt, patch)


def prepare(args):
    original_prepare(args)
    plan = q.baseline.read(args.output / 'plan.json')
    plan['execution']['host_alias'] = 'a100'
    plan['selection_policy'] = POLICY
    plan['opening_smoke_turns'] = 2
    plan['fingerprint'] = q.digest({k: v for k, v in plan.items() if k != 'fingerprint'})
    q.write_json(args.output / 'plan.json', plan)
    print(json.dumps(dict(state='a100_prepared', fingerprint=plan['fingerprint'], turns=plan['turns'])), flush=True)


def execute_sessions(args, items, plan, root, backend):
    failures = []
    smoke_path = args.output / 'smoke.json'
    smoke_done = smoke_path.exists()
    job = Path(os.environ['FOCUS_A100_JOB'])
    for item in items:
        sid = item['session_id']
        q.write_json(args.output / 'status.json', dict(state='running', session=sid,
            pid=os.getpid(), hostname=socket.gethostname(), pending_sessions=len(failures)))
        sample = q.Sample(item['dataset'], item['id'], Path(plan['dataset']) / item['source_image'], tuple(item['instructions']))
        try:
            limit = args.max_turns if smoke_done else min(2, len(sample.instructions))
            rows = q.run_session(sample, root, q.SETTINGS, backend, run_id=plan['fingerprint'], resume=True, max_turns=limit)
            if not smoke_done:
                q.write_json(smoke_path, dict(status='passed', session=sid, turns=len(rows), alpha=10,
                    complete_history=True, reused_in_formal=True, time=time.time(),
                    output_hashes=[row['output_hash'] for row in rows]))
                smoke_done = True
                q.write_json(job / 'state.json', dict(state='running_full', alpha=10, expected_turns=874,
                    output=str(args.output), smoke_turns=len(rows), worker_pid=os.getpid(), time=time.time()))
                print(json.dumps(dict(state='smoke_passed_full_started', session=sid, turns=len(rows))), flush=True)
                if limit < len(sample.instructions):
                    q.run_session(sample, root, q.SETTINGS, backend, run_id=plan['fingerprint'], resume=True, max_turns=args.max_turns)
        except Exception as error:
            message = str(error)
            if any(term in message.lower() for term in ['engine process', 'enginecore', 'cuda out of memory',
                    'cuda error', 'worker exited', 'failed to execute model', 'dead engine']):
                raise
            row = dict(session=sid, error_type=type(error).__name__, message=message, time=time.time())
            failures.append(row)
            q.write_json(args.output / 'session-errors' / sid / f'{time.time_ns()}.json', row)
            print(json.dumps(dict(state='session_recorded_continuing', **row)), flush=True)
        q.write_json(args.output / 'pending-sessions.json', dict(sessions=failures, batch_continues=True,
            rerun_original_vlm_response=False))
    return failures


q.source_identity = source_identity
q.selector_model_identity = model_identity
q.prepare = prepare
q.execute_sessions = execute_sessions

if __name__ == '__main__':
    q.main()
