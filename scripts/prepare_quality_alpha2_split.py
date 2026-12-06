#!/usr/bin/env python3
"""Freeze two disjoint, equally weighted whole-session alpha2 assignments."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def build(dataset):
    data = json.loads(dataset.read_text())
    assert data['fingerprint'] == '38c84b10a3abdb77b3569a32076da363cb37b3d7e5f780f64481be81bb14b634'
    items = data['samples']
    assert len(items) == 213 and sum(len(x['instructions']) for x in items) == 874
    parts, loads = [[], []], [0, 0]
    for item in sorted(items, key=lambda x: (-len(x['instructions']), x['session_id'])):
        side = min(range(2), key=lambda i: (loads[i], len(parts[i]), i))
        parts[side].append(item)
        loads[side] += len(item['instructions'])
    # The deterministic LPT split is 438/436. Exchange a same-source pair
    # differing by one turn, preserving source and session counts per side.
    pairs = sorted((a['session_id'], b['session_id'])
                   for a in parts[0] for b in parts[1]
                   if a['dataset'] == b['dataset']
                   and len(a['instructions']) - len(b['instructions']) == 1)
    assert loads == [438, 436] and pairs
    left, right = pairs[0]
    by_id = {x['session_id']: x for x in items}
    parts[0] = [by_id[right] if x['session_id'] == left else x for x in parts[0]]
    parts[1] = [by_id[left] if x['session_id'] == right else x for x in parts[1]]
    assignments = {}
    for side, name in enumerate(('a100', 'a800')):
        selected = {x['session_id'] for x in parts[side]}
        ordered = [x for x in items if x['session_id'] in selected]
        assignments[name] = dict(sessions=[x['session_id'] for x in ordered],
            session_count=len(ordered), turns=sum(len(x['instructions']) for x in ordered),
            source_counts=dict(sorted(Counter(x['dataset'] for x in ordered).items())))
    assert all(x['turns'] == 437 for x in assignments.values())
    a, b = (set(x['sessions']) for x in assignments.values())
    assert not a & b and a | b == set(by_id)
    result = dict(schema='quality-alpha2-split-v1', run_id='quality-alpha2-20261031-v1',
        alpha=2, dataset_fingerprint=data['fingerprint'],
        dataset_json_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
        sessions=213, turns=874, assignments=assignments,
        split_method='LPT descending turns/session_id, lighter turns/count side first; lexicographic same-source one-turn swap',
        balancing_swap=dict(a100_to_a800=left, a800_to_a100=right),
        protocol='Existing frozen alpha5/alpha10 prompt and generation settings; alpha=2; each group feeds back its own first PNGs',
        aggregation_host='a800_0', inference_monitor_minutes=30, scoring_monitor_minutes=10)
    result['identity'] = digest(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(dict(identity=result['identity'], assignments={k: {
        f: v[f] for f in ('session_count', 'turns', 'source_counts')}
        for k, v in result['assignments'].items()}), ensure_ascii=False))


if __name__ == '__main__':
    main()
