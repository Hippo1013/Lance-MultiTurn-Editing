#!/usr/bin/env python3
"""Freeze the curated eight-source dataset and run a serial Lance chat baseline."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sqlite3
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from PIL import Image
from lance_mice.custom10 import sha, read
from lance_mice.dataset import Sample
from lance_mice.images import bucket_size, image_hash
from lance_mice.protocol import CHAT_PROTOCOL_VERSION, derive_seed, digest
from lance_mice.quality_protocol import VERSION, SYSTEM_PROMPT, SYSTEM_SHA256, segments, strings
from lance_mice.runner import model_identity, run_session, write_json
from lance_mice.settings import Settings

ROOT = Path('/media/datasets/lihaoran/chs')
DATASET = ROOT / 'dataset/优质评测样本'
REVIEW = ROOT / 'exp0_attention/sample_quality_review_20261027'
EXCLUDED = {('mice', 'mice-cu-328'): 'user_review_drop',
            ('mice', 'mice-cu-299'): 'user_review_drop',
            ('weave', 'weave-081'): 'user_excluded_multiple_external_images',
            ('weave', 'weave-084'): 'user_excluded_multiple_external_images'}
EXPECTED = {'magicbrush': 26, 'omni': 25, 'lme': 44, 'mice': 24,
            'weave': 4, 'mse': 7, 'compbench': 11, 'i2ebench': 72}
SETTINGS = Settings(cache_mode='prefix', history_protocol=CHAT_PROTOCOL_VERSION)
SOURCE_FILES = ['scripts/quality_eval.py', 'scripts/run_quality_baseline.sh',
                'tests/test_quality_eval.py'] + [f'src/lance_mice/{name}.py' for name in
                ('__init__', 'protocol', 'settings', 'images', 'dataset', 'runner', 'backend',
                 'omni_pipeline', 'custom10', 'quality_protocol', 'quality_pipeline')]


def require(value, message):
    if not value:
        raise ValueError(message)


def source_identity():
    return {name: sha(PROJECT / name) for name in SOURCE_FILES}


def safe_path(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), f'Out-of-root path: {relative}')
    return path


def build_dataset(args):
    require(not args.dataset.exists(), 'Dataset already exists; use dry-run to verify it')
    candidates = read(REVIEW / 'candidate_records.json')
    require(len(candidates['records']) == 217, 'Candidate set changed')
    with sqlite3.connect(f'file:{REVIEW}/user_selections.sqlite3?mode=ro', uri=True) as conn:
        selections = [dict(zip(('dataset', 'id', 'choice', 'note', 'updated'), row))
                      for row in conn.execute('SELECT dataset,id,choice,note,updated FROM selections ORDER BY dataset,id')]
    drops = {(s['dataset'], s['id']) for s in selections if s['choice'] == 'drop'}
    require(drops <= set(EXCLUDED) and {('mice', 'mice-cu-328'), ('mice', 'mice-cu-299')} <= drops,
            'User selection changed since approval')
    records = [r for r in candidates['records'] if (r['dataset'], r['id']) not in EXCLUDED]
    require(dict(Counter(r['dataset'] for r in records)) == EXPECTED, 'Dataset counts changed')
    require(sum(len(r['turns']) for r in records) == 874, 'Turn count changed')
    registry = read(ROOT / 'tools/visualization-viewers/registry.json')
    sources, source_manifests = {}, {}
    for viewer in registry['viewers']:
        ds = viewer.get('dataset_id') or ('omni' if viewer['id'] == 'omni-iie' else None)
        if ds not in EXPECTED:
            continue
        cmd = viewer['command']
        data, work = (Path(cmd[cmd.index(flag) + 1]) for flag in ('--data', '--work'))
        manifest_path = work / 'manifest.json'
        manifest = read(manifest_path)
        sources[ds] = (data, work, {s['id']: s for group in manifest['datasets'] for s in group['sessions']})
        source_manifests[ds] = dict(path=str(manifest_path), sha256=sha(manifest_path))
    require(set(sources) == set(EXPECTED), 'Missing source adapters')
    items, copies = [], {}
    for record in sorted(records, key=lambda r: (r['dataset'], r['id'])):
        ds, sid = record['dataset'], record['id']
        data, work, sessions = sources[ds]
        session = json.loads(json.dumps(sessions[sid]))
        require(len(session['initial_images']) == 1, f'Multiple external inputs: {sid}')
        instructions = [t['instruction'] for t in session['turns']]
        require(instructions == [t['instruction'] for t in record['turns']], f'Original text changed: {sid}')
        require(all(isinstance(t, str) and t.strip() for t in instructions), f'Empty text: {sid}')
        require(all(t.get('kind') == 'editing' for t in session['turns']), f'Unsupported task: {sid}')
        source_image = None
        for asset in session['images']:
            origin = safe_path(data, asset['path'])
            require(sha(origin) == asset['sha256'], f'Asset changed: {origin}')
            relative = f'assets/{asset["sha256"]}{origin.suffix.lower()}'
            copies[relative] = origin
            asset['original_path'] = asset['path']
            asset['path'] = relative
            asset.pop('url', None)
            if asset['id'] == session['initial_images'][0]:
                source_image = relative
                require(asset['sha256'] == record['image_sha256'], f'Source identity mismatch: {sid}')
        require(source_image is not None, f'Initial image absent: {sid}')
        if ds == 'weave':
            require(session['initial_images'] == ['Image #1'], f'Unsupported numbering: {sid}')
            for n, turn in enumerate(session['turns'], 1):
                require(turn['outputs'] == [f'Image #{n + 1}'], f'Nonsequential output numbering: {sid}')
                refs = [int(x) for x in re.findall(r'Image\s*#(\d+)', turn['instruction'])]
                require(all(1 <= x <= n for x in refs), f'Future/external image reference: {sid}')
        with Image.open(copies[source_image]) as im:
            source_hash, source_size = image_hash(im), list(im.size)
        item = dict(dataset=ds, id=sid, session_id=f'{ds}/{sid}', source_image=source_image,
                    source_hash=source_hash, source_size=source_size, instructions=instructions,
                    numbered_images=(ds == 'weave'), annotation=session, review=record)
        raw = work / 'raw' / f'{sid}.json'
        if raw.is_file():
            relative = f'annotations/{ds}/{sid}.json'
            copies[relative] = raw
            item['raw_annotation'] = relative
        items.append(item)
    payload = dict(schema='quality-evaluation-dataset-v1', name='优质评测样本',
                   sessions=213, turns=874, counts=EXPECTED, samples=items,
                   exclusions=[dict(dataset=ds, id=sid, reason=reason) for (ds, sid), reason in sorted(EXCLUDED.items())],
                   source_candidates=dict(path=str(REVIEW / 'candidate_records.json'), sha256=sha(REVIEW / 'candidate_records.json')),
                   user_selections=selections, source_manifests=source_manifests,
                   files={name: sha(path) for name, path in sorted(copies.items())})
    payload['fingerprint'] = digest(payload)
    args.dataset.mkdir(parents=True)
    for relative, origin in copies.items():
        target = args.dataset / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, target)
        require(sha(target) == payload['files'][relative], f'Copy mismatch: {relative}')
    write_json(args.dataset / 'dataset.json', payload)
    (args.dataset / 'README.md').write_text('# 优质评测样本\n\n213个会话，874轮，来自8个数据集。'
        '冻结217条候选并排除mice-cu-328、mice-cu-299、weave-081、weave-084。\n\n'
        'dataset.json为权威清单；assets保存入选样本图像与可用参考材料，annotations保留可用原标注。'
        '英文原指令为推理依据。annotation中的参考图、掩码和评价信息不得作为模型历史输入。'
        '审查质量分不代表模型效果分；参考图不保证唯一正确。\n', encoding='utf-8')
    print(json.dumps(dict(status='built', sessions=213, turns=874, assets=len(copies), fingerprint=payload['fingerprint']), ensure_ascii=False))


def load_dataset(root):
    data = read(root / 'dataset.json')
    require(data['schema'] == 'quality-evaluation-dataset-v1', 'Unknown dataset schema')
    require(digest({k: v for k, v in data.items() if k != 'fingerprint'}) == data['fingerprint'], 'Dataset manifest changed')
    for relative, expected in data['files'].items():
        require(sha(safe_path(root, relative)) == expected, f'Dataset asset changed: {relative}')
    require(len(data['samples']) == 213 and sum(len(s['instructions']) for s in data['samples']) == 874, 'Invalid frozen coverage')
    require(dict(Counter(s['dataset'] for s in data['samples'])) == EXPECTED, 'Invalid source counts')
    require(len({s['session_id'] for s in data['samples']}) == 213, 'Duplicate session identity')
    for item in data['samples']:
        require((item['dataset'], item['id']) not in EXCLUDED, 'Excluded sample present')
        with Image.open(safe_path(root, item['source_image'])) as im:
            require(image_hash(im) == item['source_hash'] and list(im.size) == item['source_size'], 'Source pixels changed')
    return data


def selection(data, mode):
    if mode == 'all':
        return data['samples']
    # Predeclared engineering cases: every source, longest chain, all WEAVE references.
    chosen = set()
    for ds in EXPECTED:
        items = [s for s in data['samples'] if s['dataset'] == ds]
        chosen.add(max(items, key=lambda s: len(s['instructions']))['session_id'])
    chosen.update(s['session_id'] for s in data['samples'] if s['dataset'] == 'weave')
    return [s for s in data['samples'] if s['session_id'] in chosen]


def prepare(args):
    require(args.output is not None and not args.output.exists(), 'Prepare requires a new output directory')
    data = load_dataset(args.dataset)
    items = selection(data, args.selection)
    plan = dict(schema='quality-baseline-run-v1', protocol=VERSION, run_id=args.run_id,
                dataset_root=str(args.dataset.resolve()), dataset_fingerprint=data['fingerprint'],
                dataset_json_sha256=sha(args.dataset / 'dataset.json'), runtime=source_identity(),
                model=str(args.model.resolve()), model_files=model_identity(args.model),
                settings=asdict(SETTINGS), system_prompt=SYSTEM_PROMPT, system_sha256=SYSTEM_SHA256,
                selection=args.selection, sessions=[s['session_id'] for s in items],
                turns=sum(len(s['instructions']) for s in items),
                execution=dict(host_alias='a800_0', worker_id=args.worker_id, shard_id=0, num_shards=1,
                               request_concurrency=1), attention_intervention=False, scoring=False)
    plan['fingerprint'] = digest(plan)
    args.output.mkdir(parents=True)
    write_json(args.output / 'plan.json', plan)
    print(json.dumps(dict(status='prepared', sessions=len(items), turns=plan['turns'], fingerprint=plan['fingerprint'])))


def checked_plan(output):
    plan = read(output / 'plan.json')
    require(digest({k: v for k, v in plan.items() if k != 'fingerprint'}) == plan['fingerprint'], 'Run manifest changed')
    require(source_identity() == plan['runtime'], 'Frozen runtime changed')
    data = load_dataset(Path(plan['dataset_root']))
    require(data['fingerprint'] == plan['dataset_fingerprint'] and sha(Path(plan['dataset_root']) / 'dataset.json') == plan['dataset_json_sha256'], 'Dataset identity changed')
    require(asdict(SETTINGS) == {**plan['settings'], 'cfg_interval': tuple(plan['settings']['cfg_interval'])}, 'Settings mismatch')
    require(model_identity(Path(plan['model'])) == plan['model_files'], 'Model identity changed')
    require(plan['system_prompt'] == SYSTEM_PROMPT and plan['system_sha256'] == SYSTEM_SHA256, 'System changed')
    items = [s for s in data['samples'] if s['session_id'] in plan['sessions']]
    require([s['session_id'] for s in items] == plan['sessions'], 'Run selection changed')
    return plan, items


def result_root(output, plan):
    return output / 'hosts/a800_0/gpu0/results'


def validate_session(root, item, run_fingerprint, complete=True):
    directory = root / item['session_id']
    spec = read(directory / 'session.json')
    expected = digest([item['session_id'], item['instructions'], item['source_hash'], SETTINGS.identity(), run_fingerprint])
    require(spec['fingerprint'] == expected and spec['instructions'] == item['instructions']
            and spec['session_id'] == item['session_id'] and spec['source_hash'] == item['source_hash'], 'Session identity changed')
    with Image.open(directory / 'turn_0_input.png') as im:
        require(image_hash(im) == item['source_hash'], 'Saved initial pixels changed')
    hashes, count = [item['source_hash']], 0
    target_size = bucket_size(*item['source_size'], SETTINGS.resolution)
    total = len(item['instructions'])
    allowed = {'turn_0_input.png'} | {f'turn_{n}.{ext}' for n in range(1, total + 1) for ext in ('png', 'json')}
    require(not ({p.name for p in directory.glob('turn_*')} - allowed), 'Unexpected/orphan turn artifact')
    missing = False
    for turn in range(1, total + 1):
        png, meta_path = directory / f'turn_{turn}.png', directory / f'turn_{turn}.json'
        require(png.exists() == meta_path.exists(), 'Incomplete output pair')
        if not png.exists():
            require(not complete, f'Missing turn: {item["session_id"]}/{turn}')
            missing = True
            continue
        require(not missing, 'Gap in generated history')
        meta = read(meta_path)
        with Image.open(png) as im:
            require(im.size == target_size, 'Output bucket mismatch')
            output_hash = image_hash(im)
        require(meta['session_fingerprint'] == expected and meta['turn'] == turn
                and meta['instruction'] == item['instructions'][turn - 1]
                and meta['input_hashes'] == hashes and meta['output_hash'] == output_hash, 'Generated history mismatch')
        backend = meta['backend']
        require(backend['quality_protocol'] == VERSION and backend['protocol'] == CHAT_PROTOCOL_VERSION
                and backend['numbered_images'] == item['numbered_images'], 'Backend protocol mismatch')
        require(backend['seed'] == derive_seed(42, item['session_id'], 'noise', turn), 'Seed mismatch')
        require(backend['system_prompt_sha256'] == SYSTEM_SHA256 and backend['system_segments'] == list(strings(turn, item['numbered_images'])), 'Official system or output label mismatch')
        require(backend['image_hashes'] == hashes and 'intervention' not in backend and 'attention' not in backend, 'Baseline input/intervention mismatch')
        expected_segments = segments(item['instructions'][:turn], item['numbered_images'])
        for name, positive in [('positive_trace', True), ('negative_trace', False)]:
            trace = backend[name]
            for kind in ('vit', 'vae'):
                require([s['image_index'] for s in trace if s['kind'] == kind] == list(range(turn)), f'Incomplete {kind} history')
            actual = [(s['role'], s['turn'], s['text']) for s in trace if s['kind'] == 'text']
            expected_text = [(s.role, s.turn, s.text) for s in expected_segments
                             if s.kind == 'text' and (positive or s.role != 'current')]
            require(actual == expected_text, 'Actual model text/order differs from frozen protocol')
        hashes.append(output_hash)
        count += 1
    return count


def validate(args):
    plan, items = checked_plan(args.output)
    root = result_root(args.output, plan)
    actual = {str(p.parent.relative_to(root)) for p in root.rglob('session.json')}
    require(actual == set(plan['sessions']), 'Missing/extra sessions in results')
    count = sum(validate_session(root, s, plan['fingerprint']) for s in items)
    require(count == plan['turns'], 'Output coverage mismatch')
    receipt = dict(status='passed', sessions=len(items), output_images=count,
                   dataset_fingerprint=plan['dataset_fingerprint'], run_fingerprint=plan['fingerprint'],
                   no_intervention=True, no_gt_in_history=True, time=time.time())
    write_json(args.output / 'validation.json', receipt)
    print(json.dumps(receipt), flush=True)


def run(args):
    require(args.device == 'cuda:0' and args.shard_id == 0 and args.num_shards == 1, 'Serial single-GPU run only')
    require(os.environ.get('CUDA_VISIBLE_DEVICES', '').startswith('GPU-') and ',' not in os.environ['CUDA_VISIBLE_DEVICES'], 'Bind one physical GPU UUID before startup')
    plan, items = checked_plan(args.output)
    require(args.run_id == plan['run_id'] and args.worker_id == plan['execution']['worker_id'], 'Worker identity mismatch')
    root = result_root(args.output, plan)
    state_dir = root.parent
    state_dir.mkdir(parents=True, exist_ok=True)
    with (state_dir / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = dict(state='starting', run_id=args.run_id, hostname=socket.gethostname(),
                      gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'], pid=os.getpid(), completed=[], started=time.time())
        write_json(state_dir / 'status.json', status)
        backend = None
        try:
            # Refuse every malformed saved prefix before loading CUDA or producing new images.
            if root.exists():
                actual = {str(p.parent.relative_to(root)) for p in root.rglob('session.json')}
                require(actual <= set(plan['sessions']), 'Unexpected existing sessions')
            for item in items:
                directory = root / item['session_id']
                if directory.exists():
                    require(args.resume, 'Existing output requires --resume')
                    validate_session(root, item, plan['fingerprint'], complete=False)
            from lance_mice.backend import OmniBackend
            backend = OmniBackend(Path(plan['model']), SETTINGS, audit=True,
                                  pipeline_class='lance_mice.quality_pipeline.QualityLancePipeline')
            for item in items:
                status.update(state='running', current_session=item['session_id'])
                write_json(state_dir / 'status.json', status)
                print(f'START {item["session_id"]} turns={len(item["instructions"])}', flush=True)
                sample = Sample(item['dataset'], item['id'], Path(plan['dataset_root']) / item['source_image'], tuple(item['instructions']))
                rows = run_session(sample, root, SETTINGS, backend, run_id=plan['fingerprint'],
                                   resume=args.resume, max_turns=len(item['instructions']))
                validate_session(root, item, plan['fingerprint'])
                status['completed'].append(item['session_id'])
                status['completed_turns'] = status.get('completed_turns', 0) + len(rows)
                write_json(state_dir / 'status.json', status)
                print(f'COMPLETE {item["session_id"]} turns={len(rows)} seconds={sum(r["wall_seconds"] for r in rows):.2f}', flush=True)
            status.update(state='completed', current_session=None)
        except BaseException as exc:
            status.update(state='failed', error=repr(exc))
            raise
        finally:
            try:
                if backend is not None:
                    backend.close()
            finally:
                status['finished'] = time.time()
                write_json(state_dir / 'status.json', status)


def dry_run(args):
    data = load_dataset(args.dataset)
    items = selection(data, args.selection)
    receipt = dict(status='passed', sessions=len(items), turns=sum(len(s['instructions']) for s in items),
                   counts=dict(Counter(s['dataset'] for s in items)),
                   longest_chain=max(len(s['instructions']) for s in items),
                   output_buckets=dict(Counter(str(bucket_size(*s['source_size'], 768)) for s in items)),
                   dataset_fingerprint=data['fingerprint'])
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('build-dataset', 'prepare', 'dry-run', 'run', 'validate'))
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--model', type=Path, default=ROOT / 'model/Lance')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--selection', choices=('all', 'preflight'), default='all')
    parser.add_argument('--run-id', default='quality_baseline_20261029_v1')
    parser.add_argument('--worker-id', default='a800_0-gpu0')
    parser.add_argument('--shard-id', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    {'build-dataset': build_dataset, 'prepare': prepare, 'dry-run': dry_run,
     'run': run, 'validate': validate}[args.command](args)


if __name__ == '__main__':
    main()
