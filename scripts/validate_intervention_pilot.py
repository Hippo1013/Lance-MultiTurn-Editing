#!/usr/bin/env python3
"""Freeze, execute and independently inspect a fixed-history engineering pilot.

All output directories are create-only. Existing evidence is never overwritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
from PIL import Image

from lance_mice.images import image_hash


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def cases(scopes=False):
    result = [('native', None), ('noop', dict(objects=['T1'], alpha=1)),
              ('fp32_control', dict(objects=['T1'], alpha=1, recompute_noop=True))]
    for names in (['T1'], ['T2'], ['T1', 'T2'], ['T3'], ['I0'], ['I1'], ['I2']):
        result.append(('_'.join(names), dict(objects=names, alpha=2)))
    if scopes:
        for name, scope in [('early', dict(steps=list(range(1, 11)))),
                            ('deep', dict(layers=list(range(25, 37)))),
                            ('heads', dict(layer_heads=[[4, 1], [4, 8], [20, 3]])),
                            ('combined', dict(steps=list(range(21, 31)), layers=[25, 26],
                                              layer_heads=[[25, 1], [26, 2]]))]:
            result.extend([(name + '_control', dict(objects=['T1'], alpha=1, recompute_noop=True, **scope)),
                           (name, dict(objects=['T1'], alpha=2, **scope))])
    return result


def plan(args):
    root = args.repo / 'outputs/sixrun_20261007/edival_chat/run/edival'
    selected = sorted((p for p in root.iterdir() if (p / 'session.json').exists()), key=lambda p: int(p.name))[:2]
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = Path(__file__).resolve().parents[1]
    files = sorted([*runtime.glob('src/**/*.py'), *runtime.glob('scripts/*.py'), *runtime.glob('tests/*.py')])
    write(args.output / 'runtime_manifest.json', {str(p.relative_to(runtime)): sha(p) for p in files})
    sessions = []
    for i, folder in enumerate(selected):
        inputs = [folder / 'session.json', folder / 'turn_3.json', folder / 'turn_0_input.png', folder / 'turn_1.png', folder / 'turn_2.png', folder / 'turn_3.png']
        sessions.append(dict(folder=str(folder), shard=i, cases=cases(i == 0),
                             files={str(p): sha(p) for p in inputs}))
    write(args.output / 'plan.json', dict(hostname=socket.gethostname(), runtime=str(runtime),
          selection='first two numeric IDs, fixed original history, third turn', sessions=sessions,
          expected_generations=sum(len(s['cases']) for s in sessions), alpha=2, created=time.time()))


def execute(args):
    from lance_mice.backend import OmniBackend
    from lance_mice.settings import Settings
    plan = json.loads((args.output / 'plan.json').read_text())
    selection = plan['sessions'][args.shard]
    folder = Path(selection['folder'])
    out = args.output / f'shard{args.shard}'
    out.mkdir(exist_ok=False)
    session = json.loads((folder / 'session.json').read_text())
    source = json.loads((folder / 'turn_3.json').read_text())
    settings = dict(session['settings']['settings'])
    settings['attention_format'] = 'target-token-region-stats-v2'
    settings['cfg_interval'] = tuple(settings['cfg_interval'])
    images = [Image.open(folder / name).convert('RGB') for name in ['turn_0_input.png', 'turn_1.png', 'turn_2.png']]
    assert [image_hash(im) for im in images] == source['input_hashes']
    for p, expected in selection['files'].items():
        assert sha(Path(p)) == expected
    backend, records = None, []
    started = time.time()
    try:
        backend = OmniBackend(Path('/home/chs/model/Lance'), Settings(**settings), audit=True,
                              pipeline_class='lance_mice.semantic_pipeline.SemanticLancePipeline')
        for name, config in selection['cases']:
            case = out / name
            case.mkdir(exist_ok=False)
            write(case / 'request.json', dict(name=name, intervention=config, session_id=session['session_id'],
                  input_hashes=source['input_hashes'], original_output_hash=source['output_hash'], settings=settings))
            tick = time.time()
            image, metadata = backend.edit(session['session_id'], images, session['instructions'],
                                           end_session=True, intervention=config)
            image.save(case / 'output.png')
            digest = image_hash(image)
            receipt = dict(name=name, output_hash=digest, seconds=time.time()-tick, backend=metadata)
            write(case / 'receipt.json', receipt)
            assert metadata['image_hashes'] == source['input_hashes']
            assert metadata['seed'] == source['backend']['seed']
            assert metadata['cache_identity_audit']['status'] == 'passed'
            if name in ('native', 'noop'):
                assert digest == source['output_hash'], f'Frozen RGB reproduction failed: {name}'
            if config is not None:
                assert metadata['intervention']['status'] == 'passed'
            records.append(dict(name=name, output_hash=digest, seconds=receipt['seconds']))
            print(json.dumps(dict(shard=args.shard, completed=len(records), total=len(selection['cases']), **records[-1])), flush=True)
        write(out / 'completion.json', dict(status='passed', records=records, elapsed=time.time()-started))
    except BaseException as error:
        write(out / 'failure.json', dict(error=repr(error), completed=records, time=time.time()))
        raise
    finally:
        if backend is not None:
            backend.close()


def validate(args):
    plan = json.loads((args.output / 'plan.json').read_text())
    manifest = json.loads((args.output / 'runtime_manifest.json').read_text())
    for name, expected in manifest.items():
        assert sha(Path(plan['runtime']) / name) == expected, name
    summary = []
    max_formula, max_norm = 0., 0.
    for selected in plan['sessions']:
        for p, expected in selected['files'].items():
            assert sha(Path(p)) == expected, p
        root = args.output / f"shard{selected['shard']}"
        assert not (root / 'failure.json').exists()
        complete = json.loads((root / 'completion.json').read_text())
        assert complete['status'] == 'passed'
        assert [r['name'] for r in complete['records']] == [c[0] for c in selected['cases']]
        source = json.loads((Path(selected['folder']) / 'turn_3.json').read_text())
        arrays = {name: np.array(Image.open(root / name / 'output.png').convert('RGB')) for name, _ in selected['cases']}
        for name, config in selected['cases']:
            receipt = json.loads((root / name / 'receipt.json').read_text())
            meta = receipt['backend']
            assert image_hash(Image.fromarray(arrays[name])) == receipt['output_hash']
            assert meta['seed'] == source['backend']['seed'] and meta['image_hashes'] == source['input_hashes']
            assert meta['cache_identity_audit']['status'] == 'passed'
            if name in ('native', 'noop'):
                assert receipt['output_hash'] == source['output_hash']
            row = dict(session=Path(selected['folder']).name, case=name, seconds=receipt['seconds'],
                       peak_memory_gib=meta['peak_memory_bytes']/2**30,
                       native_rgb_mae=float(np.abs(arrays[name].astype(float)-arrays['native']).mean()))
            if config is not None:
                ev = meta['intervention']
                assert ev['status'] == 'passed' and ev['unselected_output_exact'] and ev['visited_positions'] == 1080
                steps = config.get('steps', list(range(1, 31)))
                layers = config.get('layers', list(range(1, 37)))
                pairs = config.get('layer_heads')
                heads = config.get('heads', list(range(1, 17)))
                expected = {(s, l, h) for s in steps for l in layers for h in heads if pairs is None or [l, h] in pairs}
                actual = [(r['step'], r['layer'], h) for r in ev['rows'] for h in r['heads']]
                assert len(actual) == len(expected) and set(actual) == expected
                # Independent span construction, without reusing region_layout/object_keys.
                keys = set()
                for obj in config['objects']:
                    matches = [t for t in meta['positive_trace'] if
                               (obj[0] == 'T' and t.get('role') in ('history', 'current') and t.get('turn') == int(obj[1:])) or
                               (obj[0] == 'I' and t.get('kind') in ('vit', 'vae') and t.get('image_index') == int(obj[1:]))]
                    assert len(matches) == (1 if obj[0] == 'T' else 2)
                    for t in matches:
                        lo, hi = t['tokens']
                        if t['kind'] == 'vit': lo, hi = lo+1, hi-1
                        if t['kind'] == 'vae': lo += 2
                        keys.update(range(lo, hi))
                assert sorted(keys) == ev['key_positions']
                stats = np.array([v for r in ev['rows'] for v in r.get('stats', [])])
                if stats.size:
                    assert np.isfinite(stats).all() and stats[:, 2:].max() <= 5e-6
                    assert np.all(stats[:, 1] + 2e-6 >= stats[:, 0])
                    max_formula = max(max_formula, float(stats[:, 2].max()))
                    max_norm = max(max_norm, float(stats[:, 3].max()))
                    row.update(pre_mass=float(stats[:, 0].mean()), post_mass=float(stats[:, 1].mean()), selected_head_positions=len(actual))
                if config['alpha'] > 1:
                    control = name + '_control' if name in ('early', 'deep', 'heads', 'combined') else 'fp32_control'
                    row.update(control=control, control_rgb_mae=float(np.abs(arrays[name].astype(float)-arrays[control]).mean()))
                    assert row['control_rgb_mae'] > 0, f'No generated effect: {name}'
            summary.append(row)
    assert len(summary) == plan['expected_generations']
    files = {str(p.relative_to(args.output)): sha(p) for p in sorted(args.output.rglob('*')) if p.is_file()}
    write(args.output / 'validation.json', dict(status='passed', generations=len(summary), summary=summary,
          max_formula_error=max_formula, max_probability_sum_error=max_norm,
          runtime_manifest_sha256=sha(args.output/'runtime_manifest.json'), files=files))
    print(json.dumps(dict(status='passed', generations=len(summary), max_formula_error=max_formula,
                         max_probability_sum_error=max_norm, summary=summary), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['plan', 'run', 'validate'])
    parser.add_argument('--repo', type=Path, default=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shard', type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    {'plan': plan, 'run': execute, 'validate': validate}[args.action](args)
