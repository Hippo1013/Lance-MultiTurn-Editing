#!/usr/bin/env python3
"""Bind an incomplete first answer and its explicit saved reasoning proposal."""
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
    a = p.parse_args()
    job = a.job.resolve()
    launch = json.loads((job / 'launch.json').read_text())
    runtime = Path(launch['runtime'])
    sys.path[:0] = [str(runtime / 'scripts'), str(runtime / 'src')]
    import quality_focus as q
    from PIL import Image
    output = Path(launch['groups'][0]['output']).resolve()
    sid, turn = 'lme/lme-0063', 9
    plan, items = q.checked_plan(output)
    item = next(item for item in items if item['session_id'] == sid)
    directory = output / 'results' / sid
    focus = directory / 'focus' / str(turn)
    assert not (focus / 'authorized-repair.json').exists()
    assert not (directory / f'turn_{turn}.png').exists()
    assert not (directory / f'turn_{turn}.json').exists()
    previous = q.validate_session(output / 'results', item, plan, complete=False)
    assert len(previous) == turn - 1
    raw = q.baseline.read(focus / 'response.json')
    request = q.baseline.read(focus / 'request.json')
    assert raw['request'] == request['request'] and raw['fingerprint'] == request['fingerprint']
    assert q.digest(raw['request']) == raw['fingerprint']
    choice = raw['response']['choices'][0]
    assert choice['finish_reason'] == 'length' and not choice['message'].get('content')
    reasoning = choice['message'].get('reasoning_content', choice['message'].get('reasoning'))
    marker = "Let's decide final:"
    offset = reasoning.rfind(marker)
    assert offset >= 0
    excerpt = reasoning[offset:]
    assert 'image_id:"I8", boxes:[[80,20,470,545]]' in excerpt
    quotes = ['man lower', 'fishing rod', 'point down at the water']
    assert all('"quote":"' + quote + '","occurrence":1' in excerpt for quote in quotes)
    reason = '当前指令需改变鱼竿角度，框选鱼竿及持竿区域'
    assert reason in excerpt
    candidate = dict(images=[dict(image_id='I8', boxes=[[80,20,470,545]], reason=reason)],
        texts=[dict(instruction_id='T9', spans=[dict(quote=quote, occurrence=1) for quote in quotes])])
    resolved = q.resolve_focus(candidate, raw['request']['instructions'])
    history = []
    for t in range(turn):
        path = directory / ('turn_0_input.png' if t == 0 else f'turn_{t}.png')
        with Image.open(path) as image:
            pixel_hash = q.image_hash(image)
        assert pixel_hash == raw['request']['image_hashes'][t]
        history.append(dict(image_id=f'I{t}', path=str(path), sha256=sha(path), image_hash=pixel_hash))
    assert raw['request']['instructions'] == item['instructions'][:turn]
    spec = dict(schema='quality-focus-alpha2-pending-reasoning-review-v1',
        status='prepared_not_applied', time=time.time(), session=sid, turn=turn,
        diagnosis='4096-token thinking truncation with empty final content; explicit complete last proposal survives in saved reasoning',
        finish_reason=choice['finish_reason'], usage=raw['response'].get('usage'),
        final_content=choice['message'].get('content'), reasoning_characters=len(reasoning),
        reasoning_sha256=hashlib.sha256(reasoning.encode()).hexdigest(),
        reasoning_proposal_location=dict(json_path='response.choices[0].message.reasoning',
            character_start=offset, character_end=len(reasoning), marker=marker,
            excerpt=excerpt, field_fallback='reasoning_content'),
        saved_reasoning_candidate=candidate, candidate_resolved_focus=resolved,
        candidate_provenance='Transcription of the explicit last saved reasoning proposal, not a VLM final answer or a pure format repair',
        earlier_reasoning_contains_alternative_boxes_and_spans=True,
        request_path=str(focus / 'request.json'), request_sha256=sha(focus / 'request.json'),
        raw_response_path=str(focus / 'response.json'), raw_response_sha256=sha(focus / 'response.json'),
        request_fingerprint=raw['fingerprint'], image_hashes=raw['request']['image_hashes'],
        actual_history=history, plan_path=str(output / 'plan.json'),
        plan_sha256=sha(output / 'plan.json'), plan_fingerprint=plan['fingerprint'],
        selector_identity=plan['selector_identity'], prompt_sha256=plan['selector']['prompt_sha256'],
        source_identity=q.source_identity(), runtime=str(runtime),
        next_review=dict(latest_image=history[-1],
            task='Review the actual latest I8 rod/hand region and the explicitly marked saved reasoning proposal before approving any content-restoration sidecar',
            decision='Whether to apply saved-reasoning content restoration; any different box requires explicit manual-visual provenance',
            no_new_vlm_response_required_to_transcribe_saved_proposal=True),
        visual_inspection_performed=False, candidate_applied=False,
        no_model_call=True, original_files_modified=False,
        authorized_repair_published=False, application_phase='after_independent_sessions_finish',
        tool_source_sha256=sha(__file__))
    spec['identity'] = q.digest(spec)
    destination = job / 'pending-review' / 'lme__lme-0063__turn_9.json'
    assert not destination.exists(), 'Existing review must remain unchanged'
    q.write_json(destination, spec)
    print(json.dumps(dict(status=spec['status'], path=str(destination), identity=spec['identity'],
        finish_reason='length', final_empty=True, saved_reasoning_last_proposal=True)))


if __name__ == '__main__':
    main()
