#!/usr/bin/env python3
"""Prepare an unapplied, content-preserving focus JSON wrapper repair."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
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
    previous = q.validate_session(output / 'results', item, plan, complete=False)
    assert len(previous) == a.turn - 1
    raw = q.baseline.read(focus / 'response.json')
    request = q.baseline.read(focus / 'request.json')
    assert raw['request'] == request['request'] and raw['fingerprint'] == request['fingerprint']
    assert q.digest(raw['request']) == raw['fingerprint']
    choice = raw['response']['choices'][0]
    assert choice['finish_reason'] == 'stop'
    value, eof = q.decode_focus_json(choice['message']['content'])
    assert set(value) == {'images'} and isinstance(value['images'], list)
    wrappers = [row for row in value['images'] if set(row) == {'texts'}]
    assert len(wrappers) == 1
    images = [row for row in value['images'] if set(row) != {'texts'}]
    assert images and all('image_id' in row and 'boxes' in row for row in images)
    parsed = dict(images=copy.deepcopy(images), texts=copy.deepcopy(wrappers[0]['texts']))
    resolved = q.resolve_focus(parsed, raw['request']['instructions'])
    history = []
    for turn in range(a.turn):
        path = directory / ('turn_0_input.png' if turn == 0 else f'turn_{turn}.png')
        with Image.open(path) as image:
            pixel_hash = q.image_hash(image)
        assert pixel_hash == raw['request']['image_hashes'][turn]
        history.append(dict(path=str(path), sha256=sha(path), image_hash=pixel_hash))
    assert raw['request']['instructions'] == item['instructions'][:a.turn]
    operations = ([] if eof is None else ['append_missing_container_closers'])
    operations += ['move_existing_texts_wrapper_from_images_list_to_top_level']
    spec = dict(schema='quality-focus-alpha2-prepared-format-repair-v1',
        status='prepared_not_applied', time=time.time(), session=a.session, turn=a.turn,
        diagnosis='Pure container/wrapper syntax error; complete image and text selections are present in the first final content',
        finish_reason=choice['finish_reason'], usage=raw['response'].get('usage'),
        content_sha256=hashlib.sha256(choice['message']['content'].encode()).hexdigest(),
        request_path=str(focus / 'request.json'), request_sha256=sha(focus / 'request.json'),
        raw_response_path=str(focus / 'response.json'), raw_response_sha256=sha(focus / 'response.json'),
        request_fingerprint=raw['fingerprint'], image_hashes=raw['request']['image_hashes'],
        actual_history=history, plan_path=str(output / 'plan.json'),
        plan_sha256=sha(output / 'plan.json'), plan_fingerprint=plan['fingerprint'],
        selector_identity=plan['selector_identity'], prompt_sha256=plan['selector']['prompt_sha256'],
        source_identity=q.source_identity(), runtime=str(runtime), parsed=parsed,
        resolved_focus=resolved, operations=operations, eof_recovery=eof,
        no_new_selection=True, no_model_call=True, original_files_modified=False,
        authorized_repair_published=False, application_phase='after_independent_sessions_finish',
        tool_source_sha256=sha(__file__))
    spec['identity'] = q.digest(spec)
    destination = job / 'repair-specifications' / (a.session.replace('/', '__') + f'__turn_{a.turn}.json')
    assert not destination.exists(), 'Existing specification must remain unchanged'
    q.write_json(destination, spec)
    print(json.dumps(dict(status=spec['status'], path=str(destination), identity=spec['identity'],
        operations=operations, first_evidence_sha_bound=True)))


if __name__ == '__main__':
    main()
