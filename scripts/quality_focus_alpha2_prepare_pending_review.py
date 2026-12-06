#!/usr/bin/env python3
"""Bind a missing-latest-image first answer for later visual review only."""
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
    content = choice['message']['content']
    parsed = json.loads(content)
    decoded, eof = q.decode_focus_json(content)
    assert decoded == parsed and eof is None
    try:
        q.resolve_focus(parsed, raw['request']['instructions'])
    except ValueError as exc:
        assert str(exc) == 'Image selections must include the latest image'
    else:
        raise AssertionError('Expected the recorded missing-latest-image failure')
    latest = f'I{a.turn - 1}'
    selected_images = [row['image_id'] for row in parsed['images']]
    assert latest not in selected_images
    # This local validation of the existing text fields does not alter the
    # running parser or propose a new selection.
    text_validation = q.resolve_focus(dict(images=[], texts=parsed['texts']), raw['request']['instructions'])
    history = []
    for turn in range(a.turn):
        path = directory / ('turn_0_input.png' if turn == 0 else f'turn_{turn}.png')
        with Image.open(path) as image:
            pixel_hash = q.image_hash(image)
        assert pixel_hash == raw['request']['image_hashes'][turn]
        history.append(dict(image_id=f'I{turn}', path=str(path), sha256=sha(path), image_hash=pixel_hash))
    assert raw['request']['instructions'] == item['instructions'][:a.turn]
    spec = dict(schema='quality-focus-alpha2-pending-visual-review-v1',
        status='prepared_not_applied', time=time.time(), session=a.session, turn=a.turn,
        diagnosis='Valid, nontruncated JSON selects existing historical image(s) but omits the actual latest image',
        finish_reason=choice['finish_reason'], usage=raw['response'].get('usage'),
        selected_image_ids=selected_images, actual_latest_image_id=latest,
        current_instruction=raw['request']['instructions'][-1],
        parsed_first_answer=parsed, validated_existing_texts=text_validation['texts'],
        content_sha256=hashlib.sha256(content.encode()).hexdigest(),
        request_path=str(focus / 'request.json'), request_sha256=sha(focus / 'request.json'),
        raw_response_path=str(focus / 'response.json'), raw_response_sha256=sha(focus / 'response.json'),
        request_fingerprint=raw['fingerprint'], image_hashes=raw['request']['image_hashes'],
        actual_history=history, plan_path=str(output / 'plan.json'),
        plan_sha256=sha(output / 'plan.json'), plan_fingerprint=plan['fingerprint'],
        selector_identity=plan['selector_identity'], prompt_sha256=plan['selector']['prompt_sha256'],
        source_identity=q.source_identity(), runtime=str(runtime),
        preserve_existing_selections=parsed,
        visual_review_required=dict(latest=history[-1],
            selected_history=[row for row in history if row['image_id'] in selected_images],
            task='Inspect the actual latest and selected-history PNGs alongside the current instruction before choosing any latest-image box or correcting image identity',
            prohibition='Do not silently retag the original box or describe a new latest-image region as a pure format repair'),
        proposed_repair=None, new_boxes_created=False, visual_inspection_performed=False,
        no_model_call=True, original_files_modified=False,
        authorized_repair_published=False, application_phase='after_independent_sessions_finish',
        tool_source_sha256=sha(__file__))
    spec['identity'] = q.digest(spec)
    destination = job / 'pending-review' / (a.session.replace('/', '__') + f'__turn_{a.turn}.json')
    assert not destination.exists(), 'Existing review must remain unchanged'
    q.write_json(destination, spec)
    print(json.dumps(dict(status=spec['status'], path=str(destination), identity=spec['identity'],
        selected_images=selected_images, actual_latest=latest, visual_review_required=True)))


if __name__ == '__main__':
    main()
