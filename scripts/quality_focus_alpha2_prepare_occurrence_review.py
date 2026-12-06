#!/usr/bin/env python3
"""Prepare a first-answer occurrence-key spelling repair without applying it."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--session', required=True)
    p.add_argument('--turn', type=int, required=True)
    a = p.parse_args()
    job = a.job.resolve()
    launch = json.loads((job / 'launch.json').read_text())
    runtime = Path(launch['runtime'])
    sys.path[:0] = [str(runtime / 'scripts'), str(runtime / 'src')]
    import quality_focus as q
    from PIL import Image
    output = Path(launch['groups'][0]['output']).resolve()
    plan, items = q.checked_plan(output)
    item = next(item for item in items if item['session_id'] == a.session)
    directory = output / 'results' / a.session
    focus = directory / 'focus' / str(a.turn)
    assert not (focus / 'authorized-repair.json').exists()
    assert not (directory / f'turn_{a.turn}.png').exists()
    assert not (directory / f'turn_{a.turn}.json').exists()
    assert len(q.validate_session(output / 'results', item, plan, complete=False)) == a.turn - 1
    raw = q.baseline.read(focus / 'response.json')
    request = q.baseline.read(focus / 'request.json')
    assert raw['request'] == request['request'] and raw['fingerprint'] == request['fingerprint']
    assert q.digest(raw['request']) == raw['fingerprint']
    choice = raw['response']['choices'][0]
    assert choice['finish_reason'] == 'stop'
    original = json.loads(choice['message']['content'])
    parsed = copy.deepcopy(original)
    changes = []
    for text_index, row in enumerate(parsed['texts']):
        for span_index, span in enumerate(row['spans']):
            keys = [key for key in span if re.fullmatch(r'occurrence [1-9][0-9]*', key)]
            if not keys:
                continue
            assert len(keys) == 1 and set(span) == {'quote', keys[0]}
            key = keys[0]
            value = span[key]
            assert type(value) is int and value == int(key.split()[1])
            span['occurrence'] = span.pop(key)
            changes.append(dict(text_index=text_index, span_index=span_index,
                old_key=key, new_key='occurrence', preserved_value=value))
    assert changes and parsed['images'] == original['images']
    resolved = q.resolve_focus(parsed, raw['request']['instructions'])
    history = []
    for t in range(a.turn):
        path = directory / ('turn_0_input.png' if t == 0 else f'turn_{t}.png')
        with Image.open(path) as image:
            pixel_hash = q.image_hash(image)
        assert pixel_hash == raw['request']['image_hashes'][t]
        history.append(dict(image_id=f'I{t}', path=str(path), sha256=sha(path), image_hash=pixel_hash))
    assert raw['request']['instructions'] == item['instructions'][:a.turn]
    spec = dict(schema='quality-focus-alpha2-prepared-occurrence-key-repair-v1',
        status='prepared_not_applied', time=time.time(), session=a.session, turn=a.turn,
        diagnosis='Complete first-answer JSON has a numeric suffix in the occurrence field name matching its existing numeric value; normalize only the field name',
        finish_reason=choice['finish_reason'], usage=raw['response'].get('usage'),
        original_parsed=original, parsed=parsed, resolved_focus=resolved,
        operations=['normalize_numeric_suffix_in_occurrence_key'], changes=changes,
        actual_latest_image_id=f'I{a.turn - 1}', strict_contract_after_key_normalization='passed',
        mapping_boundary='Exact source-character offsets and image identity validated with frozen r12; pending-turn live attention key mapping is not yet executed',
        request_path=str(focus / 'request.json'), request_sha256=sha(focus / 'request.json'),
        raw_response_path=str(focus / 'response.json'), raw_response_sha256=sha(focus / 'response.json'),
        request_fingerprint=raw['fingerprint'], image_hashes=raw['request']['image_hashes'],
        actual_history=history, plan_path=str(output / 'plan.json'),
        plan_sha256=sha(output / 'plan.json'), plan_fingerprint=plan['fingerprint'],
        selector_identity=plan['selector_identity'], prompt_sha256=plan['selector']['prompt_sha256'],
        source_identity=q.source_identity(), runtime=str(runtime),
        all_original_boxes_reasons_quotes_and_numeric_values_preserved=True,
        no_new_selection=True, visual_inspection_performed=False,
        no_model_call=True, original_files_modified=False,
        authorized_repair_published=False, application_phase='after_independent_sessions_finish',
        tool_source_sha256=sha(__file__))
    spec['identity'] = q.digest(spec)
    destination = job / 'repair-specifications' / (a.session.replace('/', '__') + f'__turn_{a.turn}.json')
    assert not destination.exists(), 'Existing specification must remain unchanged'
    q.write_json(destination, spec)
    print(json.dumps(dict(status=spec['status'], path=str(destination), identity=spec['identity'],
        changes=changes, resolved_texts=resolved['texts'])))


if __name__ == '__main__':
    main()
