#!/usr/bin/env python3
"""Supplement accepted numerical validation with first-artifact preservation.

Run on the producing host, after its F7 validation has passed. This is a CPU-only,
create-only audit; it never loads a model, reserves work, or modifies evidence.
Shared batch denoising time is counted once, rather than once per request.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import subprocess
import time

from lance_mice.global_intervention import read, result_dir, runtime_identity, sha, write
from lance_mice.protocol import digest


def audit(root, host):
    primary_path = root / 'hosts' / host / 'validation/validation.json'
    primary = read(primary_path)
    assert primary['status'] == 'passed' and primary['scope'] == host
    plan = read(root / 'plan.json')
    tasks = {t['key']: t for t in plan['tasks']}
    plan_sha = sha(root / 'plan.json')
    recovery_path = root / 'scheduler/recovery_20261019_r2.json'
    recovery = read(recovery_path)
    retries = set(recovery['retry_keys'])
    assert len(retries) == 4 and recovery['plan_sha256'] == plan_sha
    records = primary['records']
    batches = defaultdict(list)
    stats = defaultdict(lambda: dict(count=0, execution_seconds=0., prefill_seconds=0.,
        denoise_seconds=0., decode_seconds=0., measured_png_write_seconds=0.,
        single_png_write_uninstrumented_count=0, formal_png_bytes=0, formal_json_bytes=0,
        first_generation_start=None, last_result_created=None, load_seconds_by_pid={}))
    flagged = []
    artifacts = []
    for row in records:
        origin = row['origin']
        if origin['kind'] != 'first_generation':
            continue  # Pilot identity is already fully checked by the primary validator.
        assert origin['host'] == host
        retry = row['key'] in retries
        assert origin['technical_retry'] == retry
        assert origin['recovery_sha256'] == (sha(recovery_path) if retry else None)
        if retry:
            flagged.append(row['key'])
        folder = result_dir(root, host, tasks[row['key']])
        receipt = read(folder / 'turn_3.json')
        assert sha(folder / 'turn_3.json') == row['receipt_sha256']
        request_path = folder / 'request.json'
        request = read(request_path)
        assert request['task'] == tasks[row['key']]
        assert request['owner'] == origin['owner'] and request['plan_sha256'] == plan_sha
        gpu = origin['owner'].split('/')[1]
        s = stats[gpu]
        s['count'] += 1
        s['execution_seconds'] += row['seconds']
        s['formal_png_bytes'] += (folder / 'turn_3.png').stat().st_size
        s['formal_json_bytes'] += (folder / 'turn_3.json').stat().st_size
        s['load_seconds_by_pid'][str(origin['pid'])] = receipt['load_seconds']
        start = receipt['created'] - receipt.get('batch_seconds', receipt['seconds'])
        s['first_generation_start'] = min(s['first_generation_start'] or start, start)
        s['last_result_created'] = max(s['last_result_created'] or receipt['created'], receipt['created'])
        times = receipt['backend']['seconds']
        s['decode_seconds'] += times.get('decode', 0.)
        s['measured_png_write_seconds'] += times.get('write', 0.)
        if 'write' not in times:
            s['single_png_write_uninstrumented_count'] += 1
        artifacts.append(dict(path=str(request_path.relative_to(root)), sha256=sha(request_path)))
        if 'batch_receipt' in origin:
            batches[origin['batch_receipt']].append(row)
        else:
            s['prefill_seconds'] += times['prefill_total']
            s['denoise_seconds'] += times['denoise']

    sizes = Counter()
    for relative, rows in sorted(batches.items()):
        raw = root / relative
        batch = read(raw)
        n = batch['batch_size']
        sizes[n] += 1
        assert n == len(rows) and n in (1, 2, 4, 8, 12)
        request_path = raw.parent.with_suffix('.request.json')
        request = read(request_path)
        assert request['plan_sha256'] == plan_sha
        ordered = sorted(rows, key=lambda x: x['origin']['batch_index'])
        assert [r['origin']['batch_index'] for r in ordered] == list(range(n))
        assert request['tasks'] == [tasks[r['key']] for r in ordered]
        assert all(r['origin']['owner'] == request['owner'] for r in ordered)
        raw_sha = sha(raw)
        artifacts.extend([dict(path=relative, sha256=raw_sha),
            dict(path=str(request_path.relative_to(root)), sha256=sha(request_path))])
        s = stats[request['owner'].split('/')[1]]
        if n > 1:
            assert batch['model_pid'] == rows[0]['origin']['pid']
            s['prefill_seconds'] += batch['prefill_seconds']
            s['denoise_seconds'] += batch['denoise_seconds']
        else:
            times = batch['records'][0]['backend']['seconds']
            s['prefill_seconds'] += times['prefill_total']
            s['denoise_seconds'] += times['denoise']
        for i, row in enumerate(ordered):
            assert row['origin']['batch_receipt_sha256'] == raw_sha
            png = raw.parent / f'{i}.png'
            formal = result_dir(root, host, tasks[row['key']]) / 'turn_3.png'
            assert sha(png) == row['png_sha256']
            assert (png.stat().st_dev, png.stat().st_ino) == (formal.stat().st_dev, formal.stat().st_ino)
            artifacts.append(dict(path=str(png.relative_to(root)), sha256=row['png_sha256']))
            if n > 1:
                first_path = raw.parent / f'{i}.first.json'
                first = read(first_path)
                final = batch['records'][i]
                expected = dict(final, backend={k: v for k, v in final['backend'].items() if k != 'intervention'})
                assert first == expected, (row['key'], 'first metadata differs')
                artifacts.append(dict(path=str(first_path.relative_to(root)), sha256=sha(first_path)))
        print(json.dumps(dict(event='batch_preserved', batch=relative, size=n)), flush=True)

    archive = root / 'hosts' / host / 'attempts/initial'
    preservation_path = archive / 'preservation.json'
    preservation = read(preservation_path)
    assert preservation['status'] == 'preserved'
    archived_keys = []
    for relative, expected in preservation['files'].items():
        path = archive / relative
        assert sha(path) == expected
        if relative.endswith('request.json'):
            request = read(path)
            assert request['plan_sha256'] == plan_sha
            archived_keys.append(request['task']['key'])
    assert set(archived_keys) <= retries and len(archived_keys) == 2

    runtimes = []
    manifests = [root / 'runtime_manifest.json'] + sorted((root / 'runtime_revisions').glob('*.json'))
    for path in manifests:
        manifest = read(path)
        if 'runtime' not in manifest or 'files' not in manifest:
            continue
        runtime = Path(manifest['runtime'])
        if not runtime.exists():
            assert host == 'a800_1', ('Missing frozen runtime', runtime)
            continue
        assert runtime_identity(root, runtime) == sha(path)
        for upstream, expected in manifest.get('upstream_files', {}).items():
            assert sha(upstream) == expected, upstream
        runtimes.append(dict(runtime=str(runtime), manifest=str(path.relative_to(root)), sha256=sha(path)))
    used = {r['origin']['runtime'] for r in records if r['origin']['kind'] == 'first_generation'}
    assert used <= {r['runtime'] for r in runtimes}

    old_rows_checked = None
    if host == 'a800_0':
        control = read(root / 'scheduler/batch32_single_gpu_control.json')
        assert control['status'] == 'completed_restored_b12'
        db = sqlite3.connect(root / 'scheduler/queue.sqlite')
        db.row_factory = sqlite3.Row
        for old in control['done_rows']:
            current = dict(db.execute('select * from tasks where key=?', (old['key'],)).fetchone())
            assert current == old, old['key']
        old_rows_checked = len(control['done_rows'])
        assert old_rows_checked == 654
        prior = set(read(root / 'scheduler/resume_r7b12.json')['prior_done_keys'])
        assert len(prior) == 462 and prior <= {r['key'] for r in control['done_rows']}
        db.close()
    for s in stats.values():
        s['load_seconds'] = sum(s['load_seconds_by_pid'].values())
        s['generation_span_seconds'] = s['last_result_created'] - s['first_generation_start']
        s['execution_throughput_per_hour'] = s['count'] * 3600 / s['execution_seconds']
        s['span_throughput_per_hour'] = s['count'] * 3600 / s['generation_span_seconds']
    output = dict(status='passed', time=time.time(), host=host, source_sha256=sha(__file__),
        primary_sha256=sha(primary_path), records_digest=digest(sorted(records, key=lambda r: r['key'])),
        count=len(records), technical_retry_keys=sorted(flagged), initial_archived_keys=sorted(archived_keys),
        initial_preservation_sha256=sha(preservation_path), prior_done_rows_unchanged=old_rows_checked,
        prior_462_covered=(True if host == 'a800_0' else None), runtimes=runtimes,
        batch_sizes=dict(sizes), production_batches=len(batches), raw_artifacts=artifacts,
        gpu_statistics=dict(stats), timing_scope='Successful first-generation results only; shared denoise once per batch; model load once per producing PID. Span includes pauses. Old single PNG write time was not instrumented.',
        disk=dict(apparent_bytes=int(subprocess.check_output(['du','-sb',str(root)]).split()[0]),
                  allocated_bytes=int(subprocess.check_output(['du','-s','-B1',str(root)]).split()[0])))
    target = root / 'hosts' / host / 'validation/preservation.json'
    write(target, output)
    print(json.dumps({k: v for k, v in output.items() if k not in ('raw_artifacts', 'runtimes')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--host', choices=['a800_0', 'a800_1'], required=True)
    args = parser.parse_args()
    audit(args.root, args.host)
