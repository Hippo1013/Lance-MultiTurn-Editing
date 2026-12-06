#!/usr/bin/env python3
"""Scope native scoring and aggregate alpha2 with immutable prior results."""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import statistics
import sys
import time


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.part')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def split(path, side):
    manifest = read(path)
    assert digest({k: v for k, v in manifest.items() if k != 'identity'}) == manifest['identity']
    assert manifest['alpha'] == 2 and manifest['turns'] == 874
    assignment = manifest['assignments'][side]
    assert assignment['turns'] == 437
    return manifest, assignment


def install_runtime(source, target):
    """Copy the frozen scorer; change only group discovery for reporting."""
    assert not target.exists(), 'Use a fresh runtime directory'
    source_scripts = source / 'scripts'
    files = sorted(source_scripts.glob('*.py'))
    assert files and (source_scripts / 'quality_scoring.py').is_file()
    target_scripts = target / 'scripts'
    target_scripts.mkdir(parents=True)
    before = {p.name: sha(p) for p in files}
    for path in files:
        shutil.copyfile(path, target_scripts / path.name)
    path = target_scripts / 'quality_scoring_summary.py'
    text = path.read_text()
    first = " for group in ['baseline','alpha5','alpha10']:"
    second = " for group in ['alpha5','alpha10']:"
    assert text.count(first) == 1 and text.count(second) == 1
    text = text.replace(first, " for group in sorted({t['group'] for t in manifest['tasks']}):")
    text = text.replace(second, " for group in sorted({t['group'] for t in manifest['tasks']} - {'baseline'}):")
    compile(text, str(path), 'exec')
    path.write_text(text)
    after = {p.name: sha(target_scripts / p.name) for p in files}
    assert {name for name in before if before[name] != after[name]} == {'quality_scoring_summary.py'}
    # r10 must include the completed infrastructure fixes before reuse.
    scorer = (target_scripts / 'quality_scoring.py').read_text()
    assert "kwargs['timeout']=300" in scorer
    assert 'Detector transport failure; native fallback is not a score' in scorer
    assert 'server.daemon_threads=False' in scorer
    receipt = dict(status='prepared', source=str(source), target=str(target),
        source_sha256=before, runtime_sha256=after, time=time.time(),
        changed_files=['quality_scoring_summary.py'],
        change='Discover groups from manifest; native prompts, calls, metrics and aggregation formulas unchanged',
        no_model_requests=True)
    write(target / 'alpha2-runtime-identity.json', receipt)
    return receipt


def load_runtime(path):
    sys.path.insert(0, str(path / 'scripts'))
    return importlib.import_module('quality_scoring')


def prepare(runtime, config, split_path, side, inference, previous, check_only=False):
    manifest, assignment = split(split_path, side)
    c = read(config)
    assert set(c['groups']) == {'alpha2'} and c['qa_bank_readonly'] is True
    assert c['groups']['alpha2'] == [str(inference)]
    dataset_file = Path(c['data']) / 'dataset.json'
    data = read(dataset_file)
    assert data['fingerprint'] == manifest['dataset_fingerprint']
    assert sha(dataset_file) == manifest['dataset_json_sha256']
    selected = set(assignment['sessions'])
    items = [item for item in data['samples'] if item['session_id'] in selected]
    assert [item['session_id'] for item in items] == assignment['sessions']
    assert sum(len(item['instructions']) for item in items) == 437
    # Preparation can be checked during inference without creating incomplete
    # task manifests or calling the model. Actual preparation requires all PNGs.
    missing = [dict(session=item['session_id'], turn=t)
               for item in items for t in range(1, len(item['instructions']) + 1)
               if not all((inference / 'results' / item['session_id'] / f'turn_{t}.{ext}').is_file()
                          for ext in ('png', 'json'))]
    root = Path(c['run'])
    qa_source = previous / 'qa-bank'
    identity = read(qa_source / 'identity.json')
    assert identity['status'] == 'frozen' and identity['rounds'] == 73
    assert all(sha(qa_source / name) == expected for name, expected in identity['files'].items())
    result = dict(status='ready' if not missing else 'waiting_for_inference', side=side,
        sessions=len(items), turns=437, split_identity=manifest['identity'],
        missing_turns=len(missing), config=str(config), runtime=str(runtime),
        qa_bank_identity_sha256=sha(qa_source / 'identity.json'), no_model_requests=True)
    if check_only:
        return result
    assert not missing, 'Inference is incomplete; use --check-only during generation'
    validation = read(inference / 'validation.json')
    assert validation['status'] == 'passed' and validation['complete'] and validation['turns'] == 437
    if side == 'a100' and validation.get('repair_manifest_identity'):
        repair = inference.parent / 'quality_focus_alpha2_a100_repair_20261101_v1'
        assert read(repair / 'final-validation.json') == validation
        assert read(repair / 'repair-manifest.json')['identity'] == validation['repair_manifest_identity']
        completion = read(inference / 'repair-completion.json')
        assert completion['complete'] and completion['pairs'] == completion['expected_turns'] == 437
        assert not completion['pending_sessions']
        assert read(repair / 'cleanup.json')['owned_process_groups_stopped']
        preserved = read(repair / 'primary-preservation.json')
        assert sha(inference / 'completion.json') == preserved['primary_completion_sha256']
        assert sha(inference / 'plan.json') == preserved['plan_sha256']
        result['inference_repair'] = dict(control=str(repair),
            manifest_identity=validation['repair_manifest_identity'],
            final_validation_sha256=sha(repair / 'final-validation.json'),
            primary_completion_preserved=True)
    root.mkdir(parents=True, exist_ok=True)
    qa = root / 'qa-bank'
    qa.mkdir(exist_ok=True)
    for name in list(identity['files']) + ['identity.json']:
        target, source = qa / name, qa_source / name
        if target.exists():
            assert sha(target) == sha(source), 'Frozen QA identity changed'
        else:
            shutil.copyfile(source, target)
    scorer = load_runtime(runtime)
    original_read = scorer.read

    def scoped_read(path):
        value = original_read(path)
        if Path(path).resolve() == dataset_file.resolve():
            # Preserve the full frozen dataset identity; only scheduling is scoped.
            value = dict(value, samples=items)
        return value

    scorer.read = scoped_read
    try:
        prepared = scorer.prepare(config)
    finally:
        scorer.read = original_read
    actual = read(root / 'manifest.json')
    assert prepared == {'tasks': len(items), 'pending': 0, 'turns': 437}
    assert {t['session'] for t in actual['tasks']} == selected
    for kind in ('vlm', 'metrics'):
        admissions = root / f'admissions-{kind}.json'
        write(admissions, dict(version=1,
            tasks=[t['task'] for t in actual['tasks'] if kind in scorer.kinds(t)],
            concurrency=24 if kind == 'vlm' else 1, mice_concurrency=1,
            policy='Frozen whole-session alpha2 assignment; native scoring unchanged'))
        config_path = root / f'config-{kind}.json'
        config_value = read(config_path) if config_path.exists() else dict(c)
        assert config_value['run'] == str(root)
        config_value['admissions'] = str(admissions)
        write(config_path, config_value)
    result.update(status='prepared', manifest_sha256=sha(root / 'manifest.json'),
        full_dataset_json_sha256=sha(dataset_file),
        note='Only scheduling is scoped; original dataset identity and all native task inputs are retained')
    write(root / 'execution-scope.json', result)
    return result


def summary_view(runtime, target, configs, previous):
    """Create an aggregate-only view. Task folders remain immutable source links."""
    assert not (target / 'manifest.json').exists(), 'Use a new aggregate view'
    tasks, pending, origin_records = [], [], []
    manifests = []
    for config in configs:
        c = read(config)
        root = Path(c['run'])
        manifests.append((root, read(root / 'manifest.json')))
    manifests.append((previous, read(previous / 'manifest.json')))
    all_ids = set()
    for root, manifest in manifests:
        assert not manifest['pending'], 'Cannot aggregate missing inputs'
        for task in manifest['tasks']:
            assert task['task'] not in all_ids, 'Overlapping task ownership'
            all_ids.add(task['task'])
            source = root / 'tasks' / task['task']
            assert source.is_dir()
            link = target / 'tasks' / task['task']
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(source.resolve(), target_is_directory=True)
            tasks.append(task)
            origin_records.append(dict(task=task['task'], root=str(root),
                manifest_sha256=sha(source / 'manifest.json')))
    alpha2 = [t for t in tasks if t['group'] == 'alpha2']
    assert len(alpha2) == 213 and sum(t['turns'] for t in alpha2) == 874
    reference = manifests[-1][1]
    assert all(m['dataset_fingerprint'] == reference['dataset_fingerprint'] for _, m in manifests)
    assert all(m['source_commits'] == reference['source_commits'] for _, m in manifests)
    merged = dict(reference, tasks=tasks, pending=pending)
    write(target / 'manifest.json', merged)
    c = dict(read(configs[0]), run=str(target))
    c.pop('admissions', None)
    write(target / 'aggregate-config.json', c)
    write(target / 'task-origins.json', origin_records)
    scorer = load_runtime(runtime)
    scorer.aggregate(c, validate=True)
    paired = read(target / 'paired-comparisons.json')
    comparisons = {}
    alpha2_rows = {row['session']: row['differences'] for row in paired['alpha2']['sessions']}
    for comparator in ('baseline', 'alpha5', 'alpha10'):
        rows, per_metric = [], {}
        reference_rows = ({sid: {key: 0 for key in values} for sid, values in alpha2_rows.items()}
                          if comparator == 'baseline' else
                          {row['session']: row['differences'] for row in paired[comparator]['sessions']})
        for sid in sorted(alpha2_rows.keys() & reference_rows.keys()):
            a, b = alpha2_rows[sid], reference_rows[sid]
            values = {key: a[key] - b[key] for key in a.keys() & b.keys()}
            rows.append(dict(session=sid, differences=values))
            for key, value in values.items():
                per_metric.setdefault(sid.split('/')[0] + '/' + key, []).append(value)
        comparisons['alpha2-minus-' + comparator] = dict(sessions=rows,
            metrics={key: dict(mean_difference=statistics.mean(values), paired_sessions=len(values))
                     for key, values in per_metric.items()})
    write(target / 'alpha2-paired-comparisons.json', comparisons)
    return dict(status=read(target / 'validation.json')['status'],
        tasks=len(tasks), alpha2_sessions=213, alpha2_turns=874,
        target=str(target), model_requests=False,
        original_task_outputs_unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('install-runtime')
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--target', type=Path, required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--side', choices=('a100', 'a800'), required=True)
    p.add_argument('--inference', type=Path, required=True)
    p.add_argument('--previous', type=Path, required=True)
    p.add_argument('--check-only', action='store_true')
    p = sub.add_parser('summary-view')
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--target', type=Path, required=True)
    p.add_argument('--configs', type=Path, nargs='+', required=True)
    p.add_argument('--previous', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'install-runtime':
        result = install_runtime(args.source, args.target)
    elif args.command == 'prepare':
        result = prepare(args.runtime, args.config, args.split, args.side,
                         args.inference, args.previous, args.check_only)
    else:
        result = summary_view(args.runtime, args.target, args.configs, args.previous)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
