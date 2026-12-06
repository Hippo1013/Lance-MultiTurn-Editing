#!/usr/bin/env python3
"""Independently compare frozen inference text to each dataset's native annotation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def audit(root):
    data = read(root / 'dataset.json')
    rows = []
    for sample in data['samples']:
        ds = sample['dataset']
        raw_path = root / sample['raw_annotation']
        raw = read(raw_path)
        if ds in ('magicbrush', 'compbench'):
            instructions = [r['record']['instruction'] for r in raw]
        elif ds == 'i2ebench':
            instructions = [r['record']['ori_exp'] for r in raw]
        elif ds == 'lme':
            instructions = raw['turns']
        elif ds == 'mice':
            instructions = raw['instruction']
        elif ds == 'mse':
            instructions = raw['record']['context']
        elif ds == 'omni':
            instructions = [r['modification_text'] for r in raw]
        elif ds == 'weave':
            instructions = [r['content'] for r in raw['chats'] if r['role'] == 'user']
            expected_outputs = [r['content'] for r in raw['chats'] if r['role'] == 'assistant']
            if expected_outputs != [f'Image #{i + 2}' for i in range(len(instructions))]:
                raise ValueError('Unexpected WEAVE output numbering')
        else:
            raise ValueError(ds)
        if instructions != sample['instructions']:
            raise ValueError(f'Native annotation mismatch: {sample["session_id"]}')
        rows.append(dict(session_id=sample['session_id'], turns=len(instructions),
                         native_annotation_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                         raw_instructions_equal=True))
    if len(rows) != 213 or sum(r['turns'] for r in rows) != 874:
        raise ValueError('Unexpected coverage')
    return dict(status='passed', sessions=213, turns=874,
                dataset_fingerprint=data['fingerprint'],
                counts=dict(Counter(s['dataset'] for s in data['samples'])), records=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.dataset)
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, ensure_ascii=False))
