#!/usr/bin/env python3
"""Isolated cache trace verification; never updates baseline results.

prepare: installed CPU token probes, numerical-code AST equivalence and frozen
case selection. run: same seeds and first-output histories, exact RGB equality.
"""
from __future__ import annotations
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
sys.path.insert(0, str(PROJECT / 'tests'))
from test_cache_trace import trace_fields


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n')


def numerical_ast(path):
    class StripTrace(ast.NodeTransformer):
        def visit_Expr(self, node):
            if isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == 'trace.append':
                return None
            return self.generic_visit(node)
    return ast.dump(StripTrace().visit(ast.parse(path.read_text())), include_attributes=False)


def installed_probe(layouts):
    import torch
    from audit_lance_cache_order import extract, Probe
    source = Path(sys.prefix) / 'lib/python3.12/site-packages/vllm_omni/diffusion/models/bagel/bagel_transformer.py'
    methods = extract(source, 'PackedAttentionMoT', {'_forward_gen', '_forward_und'})
    if {m.name for m in methods} != {'_forward_gen', '_forward_und'}:
        raise ValueError('Native methods missing')
    env = dict(torch=torch, NaiveCache=type('Helpers', (), {'split_with_zeros': staticmethod(lambda x, lens: x.split(lens))}),
               left_pad_stack=lambda parts: (torch.stack(parts), None), DiffusionAttentionMetadata=lambda **kw: kw)
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *methods], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(source), 'exec'), env)
    for method in methods:
        setattr(Probe, method.name, env[method.name])
    checked = []
    for vit_hw, vae_hw in layouts:
        probe = Probe()
        cache = SimpleNamespace(key_cache=[None], value_cache=[None], key_values_lens=[0])
        expected = []
        next_id = 0
        for turn in range(10):
            for kind, hw in [('vit', vit_hw), ('vae', vae_hw)]:
                count = hw[0]*hw[1]
                ids = list(range(next_id, next_id+count+2))
                next_id += count+2
                if next_id >= 65536:
                    raise ValueError('Probe ID exceeds exact two-byte BF16 encoding')
                # Each byte is exactly representable in BF16; scalar large IDs are not.
                sequence = torch.tensor([[i//256, i%256] for i in ids], dtype=torch.float32)
                emb = (torch.ones(count+2, 2), torch.zeros(count+2, 2))
                start = len(expected)
                cache.key_values_lens = [start]
                if kind == 'vit':
                    probe._forward_und(sequence, emb, cache, False, True)
                    appended = ids
                else:
                    probe._forward_gen(sequence, torch.tensor([count+2]), emb, cache,
                                       torch.arange(1, count+1), torch.tensor([0, count+1]), True)
                    appended = [ids[0], ids[-1]] + ids[1:-1]
                expected += appended
                actual = [int(a)*256+int(b) for a, b in cache.key_cache[0][:, 0, :].float().tolist()]
                values = [int(a)*256+int(b) for a, b in cache.value_cache[0][:, 0, :].float().tolist()]
                if actual != expected or values != expected:
                    raise ValueError('Native cache token identity mismatch')
                trace = trace_fields(kind, start, count)
                lo, hi = trace['spatial_tokens']
                if actual[lo:hi] != ids[1:-1] or [actual[p] for p in trace['marker_key_positions']] != [ids[0], ids[-1]]:
                    raise ValueError('Trace selects wrong token identities')
                if kind == 'vae' and actual[start+1:start+count+1] == ids[1:-1]:
                    raise ValueError('Old-range negative control failed')
        checked.append(dict(vit_grid=vit_hw, vae_grid=vae_hw, image_history=10, tokens=len(expected)))
    return dict(status='passed', cpu_only=True, source=str(source), source_sha256=sha(source),
                layouts=checked, limitation='Native cache assembly with identity stubs; no model weights or real attention')


def prepare(args):
    from lance_mice.images import bucket_size
    data = json.loads((args.dataset / 'dataset.json').read_text())
    samples = data['samples']
    longest = max(samples, key=lambda s: len(s['instructions']))
    weave = max((s for s in samples if s['dataset'] == 'weave'), key=lambda s: len(s['instructions']))
    cases = {(s['session_id'], t) for s in (longest, weave) for t in range(1, len(s['instructions'])+1)}
    buckets = {}
    layouts = set()
    baseline_files = {}
    for s in samples:
        bucket = bucket_size(*s['source_size'], 768)
        buckets.setdefault(bucket, s['session_id'])
        directory = args.baseline / 'hosts/a800_0/gpu0/results' / s['session_id']
        for path in sorted(directory.glob('turn_*.json')):
            row = json.loads(path.read_text())
            trace = row['backend']['positive_trace']
            for i in range(row['turn']):
                vit = next(x for x in trace if x['kind'] == 'vit' and x['image_index'] == i)
                vae = next(x for x in trace if x['kind'] == 'vae' and x['image_index'] == i)
                layouts.add((tuple(vit['grid_hw']), tuple(vae['grid_hw'])))
        for path in directory.iterdir():
            if path.is_file():
                baseline_files[str(path)] = sha(path)
    cases.update((sid, 1) for sid in buckets.values())
    current = PROJECT / 'src/lance_mice/omni_pipeline.py'
    frozen = args.frozen / 'src/lance_mice/omni_pipeline.py'
    if numerical_ast(current) != numerical_ast(frozen):
        raise ValueError('Changes beyond trace.append in numerical pipeline')
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'cpu.json', installed_probe(sorted(layouts)))
    sources = {str(p.relative_to(PROJECT)): sha(p) for p in PROJECT.rglob('*.py')}
    plan = dict(status='prepared', hostname=socket.gethostname(), runtime=str(PROJECT), sources=sources,
                frozen=str(args.frozen), baseline=str(args.baseline), dataset=str(args.dataset),
                dataset_sha256=sha(args.dataset / 'dataset.json'), baseline_files=baseline_files,
                frozen_files={str(p): sha(p) for p in args.frozen.rglob('*') if p.is_file()},
                buckets={str(k): v for k, v in buckets.items()}, numerical_ast_equal=True,
                cases=[dict(session_id=sid, turn=t) for sid, t in sorted(cases)])
    write(args.output / 'plan.json', plan)
    print(json.dumps(dict(status='prepared', cases=len(cases), buckets=list(map(list, buckets)), layouts=len(layouts))))


def run(args):
    from PIL import Image
    from lance_mice.backend import OmniBackend
    from lance_mice.images import image_hash
    from lance_mice.settings import Settings
    from lance_mice.protocol import CHAT_PROTOCOL_VERSION
    plan = json.loads((args.output / 'plan.json').read_text())
    for name, expected in plan['sources'].items():
        if sha(PROJECT / name) != expected:
            raise ValueError('Validation source changed')
    if sha(Path(plan['dataset']) / 'dataset.json') != plan['dataset_sha256']:
        raise ValueError('Dataset changed')
    data = json.loads((Path(plan['dataset']) / 'dataset.json').read_text())
    samples = {s['session_id']: s for s in data['samples']}
    settings = Settings(cache_mode='prefix', history_protocol=CHAT_PROTOCOL_VERSION)
    backend = None
    rows = []
    started = time.time()
    try:
        backend = OmniBackend(Path(args.model), settings, audit=True,
                              pipeline_class='lance_mice.cache_trace_validation.CacheTraceValidationPipeline')
        for i, case in enumerate(plan['cases']):
            sid, turn = case['session_id'], case['turn']
            directory = Path(plan['baseline']) / 'hosts/a800_0/gpu0/results' / sid
            paths = [directory / 'turn_0_input.png'] + [directory / f'turn_{t}.png' for t in range(1, turn)]
            images = []
            for path in paths:
                with Image.open(path) as im:
                    images.append(im.convert('RGB'))
            before = json.loads((directory / f'turn_{turn}.json').read_text())
            if [image_hash(im) for im in images] != before['input_hashes']:
                raise ValueError('Frozen history changed')
            # Continue through each selected chain to exercise prefix reuse.
            end = i+1 == len(plan['cases']) or plan['cases'][i+1]['session_id'] != sid
            output, meta = backend.edit(sid, images, samples[sid]['instructions'][:turn], end_session=end)
            actual = image_hash(output)
            with Image.open(directory / f'turn_{turn}.png') as original:
                expected = image_hash(original)
            if expected != before['output_hash'] or actual != expected:
                raise ValueError(f'Exact RGB regression: {sid}/{turn}: {actual} != {expected}')
            for name in ('positive_trace', 'negative_trace'):
                for row in meta[name]:
                    if row['kind'] in ('vit', 'vae') and not row.get('cache_identity_verified'):
                        raise ValueError('Missing real cache verification')
            record = dict(**case, output_hash=actual, baseline_hash=expected, exact_rgb_equal=True,
                          output_size=list(output.size), backend=meta)
            write(args.output / f'case_{i:03d}.json', record)
            rows.append(case)
            print(f'PASS {sid}/{turn} exact RGB and all-layer prefill identity', flush=True)
    finally:
        if backend is not None:
            backend.close()
    for group in ('baseline_files', 'frozen_files'):
        for path, expected in plan[group].items():
            if sha(Path(path)) != expected:
                raise ValueError(f'Immutable artifact changed: {path}')
    write(args.output / 'validation.json', dict(status='passed', cases=len(rows), exact_rgb_equal=True,
          baseline_and_frozen_unchanged=True, wall_seconds=time.time()-started, hostname=socket.gethostname(),
          scope='selected first turns across all actual buckets, complete longest history and numbered WEAVE history; all-layer real prefill K identity; no scoring/intervention'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'run'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset', type=Path)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--frozen', type=Path)
    p.add_argument('--model', type=Path)
    args = p.parse_args()
    {'prepare': prepare, 'run': run}[args.command](args)


if __name__ == '__main__':
    main()
