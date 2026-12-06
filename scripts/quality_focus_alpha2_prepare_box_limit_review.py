#!/usr/bin/env python3
"""Bind a complete three-box answer that cannot pass the frozen two-box limit."""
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
    p.add_argument('--job',type=Path,required=True)
    p.add_argument('--session',required=True)
    p.add_argument('--turn',type=int,required=True)
    a = p.parse_args()
    job = a.job.resolve()
    launch = json.loads((job/'launch.json').read_text())
    runtime = Path(launch['runtime'])
    sys.path[:0] = [str(runtime/'scripts'),str(runtime/'src')]
    import quality_focus as q
    from lance_mice.focus_completion import format_value
    from PIL import Image
    output = Path(launch['groups'][0]['output']).resolve()
    plan,items = q.checked_plan(output)
    item = next(item for item in items if item['session_id'] == a.session)
    directory = output/'results'/a.session
    focus = directory/'focus'/str(a.turn)
    assert not (focus/'authorized-repair.json').exists()
    assert not (directory/f'turn_{a.turn}.png').exists()
    assert not (directory/f'turn_{a.turn}.json').exists()
    assert len(q.validate_session(output/'results',item,plan,complete=False)) == a.turn-1
    raw = q.baseline.read(focus/'response.json')
    request = q.baseline.read(focus/'request.json')
    assert raw['request'] == request['request'] and raw['fingerprint'] == request['fingerprint']
    assert q.digest(raw['request']) == raw['fingerprint']
    choice = raw['response']['choices'][0]
    assert choice['finish_reason'] == 'stop'
    original = json.loads(choice['message']['content'])
    formatted,operations = format_value(choice['message']['content'])
    assert formatted == original and operations == []
    assert len(original['images']) == 1 and original['images'][0]['image_id'] == f'I{a.turn-1}'
    boxes = original['images'][0]['boxes']
    assert len(boxes) == 3
    for box in boxes:
        assert len(box) == 4 and 0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000
    disjoint = all(min(a[2],b[2]) <= max(a[0],b[0]) or min(a[3],b[3]) <= max(a[1],b[1])
        for i,a in enumerate(boxes) for b in boxes[i+1:])
    assert disjoint
    try:
        q.resolve_focus(original,raw['request']['instructions'])
    except ValueError as exc:
        assert str(exc) == 'One or two boxes per image'
    else:
        raise AssertionError('Expected the frozen two-box contract failure')
    texts = q.resolve_focus(dict(images=[],texts=original['texts']),raw['request']['instructions'])['texts']
    history = []
    for t in range(a.turn):
        path = directory/('turn_0_input.png' if t == 0 else f'turn_{t}.png')
        with Image.open(path) as image:
            pixels = q.image_hash(image)
        assert pixels == raw['request']['image_hashes'][t]
        history.append(dict(image_id=f'I{t}',path=str(path),sha256=sha(path),image_hash=pixels))
    assert raw['request']['instructions'] == item['instructions'][:a.turn]
    prior_sidecars = [dict(path=str(path),sha256=sha(path),identity=q.baseline.read(path)['identity'])
        for path in sorted((directory/'focus').rglob('authorized-repair.json'))]
    prior_pack = job/'batch-1-reviewed-repairs.json'
    spec = dict(schema='quality-focus-alpha2-pending-box-limit-review-v1',
        status='prepared_not_applied',time=time.time(),observed_batch=2,session=a.session,turn=a.turn,
        diagnosis='Complete first-answer JSON selects the correct latest image with three disjoint boxes; frozen r12 limits each image to two boxes',
        finish_reason=choice['finish_reason'],usage=raw['response'].get('usage'),
        original_parsed=original,validated_existing_texts=texts,original_box_count=3,
        source_boxes_pairwise_disjoint=True,frozen_format_value_operations=operations,
        exact_union_preserving_two_rectangles_possible=False,
        representation_boundary='The existing format_value returns the same three boxes and strict resolve still rejects them. Dropping a box loses a selection; combining separated boxes into an enclosing rectangle adds previously unselected pixels. Neither is a pure representation repair.',
        request_path=str(focus/'request.json'),request_sha256=sha(focus/'request.json'),
        raw_response_path=str(focus/'response.json'),raw_response_sha256=sha(focus/'response.json'),
        request_fingerprint=raw['fingerprint'],image_hashes=raw['request']['image_hashes'],
        actual_history=history,plan_path=str(output/'plan.json'),plan_sha256=sha(output/'plan.json'),
        plan_fingerprint=plan['fingerprint'],selector_identity=plan['selector_identity'],
        prompt_sha256=plan['selector']['prompt_sha256'],source_identity=q.source_identity(),runtime=str(runtime),
        prior_published_sidecars=prior_sidecars,
        batch1_pack=dict(path=str(prior_pack),sha256=sha(prior_pack),identity=q.baseline.read(prior_pack)['identity']),
        visual_review_required=dict(latest=history[-1],
            url=f'http://127.0.0.1:18842/{a.session}/turn_{a.turn-1}.png',
            original_candidates=boxes,
            task='Inspect actual I9 and determine which visible shapes are fish versus other objects. Any revised at-most-two-region selection requires explicit primary-agent visual provenance and must retain all original proposals in the audit record.',
            boundary='Do not infer actual fish count from the instruction or reasoning, silently discard a box, claim an expanded enclosing box preserves the exact original attention union, or change the active parser.'),
        proposed_repair=None,new_boxes_created=False,visual_inspection_performed=False,
        no_model_call=True,original_files_modified=False,authorized_repair_published=False,
        application_phase='after_batch_2_independent_sessions_finish',tool_source_sha256=sha(__file__))
    spec['identity'] = q.digest(spec)
    destination = job/'pending-review'/(a.session.replace('/','__')+f'__turn_{a.turn}.json')
    assert not destination.exists()
    q.write_json(destination,spec)
    print(json.dumps(dict(status=spec['status'],path=str(destination),identity=spec['identity'],
        turn=a.turn,latest=f'I{a.turn-1}',boxes=boxes,format_value_unchanged=True,visual_review_required=True)))


if __name__ == '__main__':
    main()
