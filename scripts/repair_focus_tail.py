#!/usr/bin/env python3
"""Apply reviewed, request-bound alpha10 tail repairs after a finished batch."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--specifications', type=Path, required=True)
    a = p.parse_args()
    sys.path[:0] = [str(a.runtime / 'scripts'), str(a.runtime / 'src')]
    import quality_focus as q
    from lance_mice.focus_completion import POLICY, read_answer
    from lance_mice.images import image_hash
    from PIL import Image, ImageDraw

    state = q.baseline.read(a.job / 'state.json')
    assert state['state'] == 'awaiting_batch_repairs'
    plan, items = q.checked_plan(a.output)
    assert plan['alpha'] == 10 and len(items) == 34 and plan['turns'] == 115
    receipt = q.baseline.read(a.job / 'batch-1-preservation.json')
    assert q.digest({k: v for k, v in receipt.items() if k != 'identity'}) == receipt['identity']
    assert receipt['plan_fingerprint'] == plan['fingerprint']
    assert receipt['runtime_source'] == q.source_identity()
    assert all(sha(a.output / path) == expected for path, expected in receipt['preserved_files'].items())
    specs = q.baseline.read(a.specifications)
    prepared = []
    for spec in specs:
        sid, turn = spec['session'], spec['turn']
        assert sid in plan['sessions']
        directory = a.output / 'results' / sid / 'focus' / str(turn)
        raw = q.baseline.read(directory / 'response.json')
        assert sha(directory / 'response.json') == spec['raw_response_sha256']
        assert not (a.output / 'results' / sid / f'turn_{turn}.json').exists()
        q.resolve_focus(spec['parsed'], raw['request']['instructions'])
        for quote in spec.get('saved_reasoning_evidence', []):
            message = raw['response']['choices'][0]['message']
            assert quote in (message.get('reasoning') or message.get('reasoning_content') or '')
        for visual in spec['review']['images']:
            path = a.output / 'results' / sid / f"turn_{int(visual['image_id'][1:])}.png"
            im = Image.open(path).convert('RGB')
            assert image_hash(im) == raw['request']['image_hashes'][int(visual['image_id'][1:])]
            assert sha(path) == visual['file_sha256']
            overlay = im.copy()
            draw = ImageDraw.Draw(overlay)
            for box in visual['boxes']:
                xy = [box[0] * im.width / 1000, box[1] * im.height / 1000,
                      min(im.width - 1, box[2] * im.width / 1000),
                      min(im.height - 1, box[3] * im.height / 1000)]
                draw.rectangle(xy, outline='red', width=5)
            draw.text((8, 8), visual['image_id'] + ' reviewed input', fill='red')
            target = a.job / 'visual-review' / sid / f"{visual['image_id']}-review.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            overlay.save(target)
        note = dict(policy=POLICY, created_at=time.time(),
            authorization='2026-10-31 user: finish independent batch, then visually repair missing latest regions and recover saved first-answer selections; preserve first responses and outputs',
            raw_response_sha256=sha(directory / 'response.json'),
            request_fingerprint=raw['fingerprint'], image_hashes=raw['request']['image_hashes'],
            parsed=spec['parsed'], operations=spec['operations'], review=spec['review'])
        note['identity'] = q.digest(note)
        assert not (directory / 'authorized-repair.json').exists()
        prepared.append((directory, raw, note))
    # Publish only after every reviewed specification passes. The resident
    # coordinator waits for all pending first turns to have valid sidecars.
    proofs = []
    for directory, raw, note in prepared:
        q.write_json(directory / 'authorized-repair.json', note)
        parsed, _, proof = read_answer(raw, directory, raw['request']['instructions'])
        assert parsed == note['parsed'] and proof
        proofs.append(dict(directory=str(directory), proof=proof))
    assert all(sha(a.output / path) == expected for path, expected in receipt['preserved_files'].items())
    q.write_json(a.job / 'batch-1-repair-validation.json', dict(status='passed', time=time.time(),
        preservation_identity=receipt['identity'], preserved_outputs=receipt['validated_outputs'],
        preserved_first_responses=receipt['first_responses'], repairs=proofs,
        helper_sha256=sha(__file__), specifications_sha256=sha(a.specifications),
        no_vlm_request_dispatched=True, existing_outputs_unchanged=True))
    print(json.dumps(dict(status='passed', repairs=len(proofs), preserved_outputs=108,
                         preserved_first_responses=110)), flush=True)


if __name__ == '__main__':
    main()
