#!/usr/bin/env python3
"""Bind the MSE T3 truncated reasoning without adopting its unresolved boxes."""
import hashlib
import json
from pathlib import Path
import sys
import time

BASE = Path('/media/datasets/lihaoran/chs/exp0_attention/Lance-infer-on-EdiVal')
JOB = BASE/'outputs/quality_focus_alpha2_a800_20261031_v1'
OUTPUT = BASE/'outputs/quality_focus_alpha2_a800_results_20261031_v1'
RUNTIME = BASE/'runtime/quality_focus_alpha2_a800_20261031_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    sys.path[:0] = [str(RUNTIME/'scripts'),str(RUNTIME/'src')]
    import quality_focus as q
    from PIL import Image
    sid,turn = 'mse/mse-097',3
    plan,items = q.checked_plan(OUTPUT)
    item = next(item for item in items if item['session_id'] == sid)
    directory = OUTPUT/'results'/sid
    focus = directory/'focus'/str(turn)
    assert not (focus/'authorized-repair.json').exists()
    assert not (directory/f'turn_{turn}.png').exists()
    assert not (directory/f'turn_{turn}.json').exists()
    assert len(q.validate_session(OUTPUT/'results',item,plan,complete=False)) == 2
    raw = q.baseline.read(focus/'response.json')
    request = q.baseline.read(focus/'request.json')
    assert raw['request'] == request['request'] and raw['fingerprint'] == request['fingerprint']
    assert q.digest(raw['request']) == raw['fingerprint']
    choice = raw['response']['choices'][0]
    assert choice['finish_reason'] == 'length' and not choice['message'].get('content')
    field = 'reasoning' if choice['message'].get('reasoning') else 'reasoning_content'
    reasoning = choice['message'][field]
    start = reasoning.rfind('\n{\n "images":[')
    assert start >= 0
    start += 1
    candidate,offset = json.JSONDecoder().raw_decode(reasoning[start:])
    end = start+offset
    assert candidate['images'][0]['image_id'] == 'I2'
    assert candidate['images'][0]['boxes'] == [[0,560,430,980]]
    assert candidate['images'][1]['image_id'] == 'I1'
    assert candidate['images'][1]['boxes'] == [[15,80,630,495]]
    resolved = q.resolve_focus(candidate,raw['request']['instructions'])
    later = reasoning[end:]
    assert '[0,620,400,980]' in later and '[120,700,500,990]' in later
    assert later.rstrip().endswith('y7')
    history = []
    for t in range(turn):
        path = directory/('turn_0_input.png' if t == 0 else f'turn_{t}.png')
        with Image.open(path) as image:
            pixels = q.image_hash(image)
        assert pixels == raw['request']['image_hashes'][t]
        history.append(dict(image_id=f'I{t}',path=str(path),sha256=sha(path),image_hash=pixels))
    assert raw['request']['instructions'] == item['instructions'][:turn]
    prior_sidecars = [dict(path=str(path),sha256=sha(path),identity=q.baseline.read(path)['identity'])
        for path in sorted((directory/'focus').rglob('authorized-repair.json'))]
    pack1 = JOB/'batch-1-reviewed-repairs.json'
    spec = dict(schema='quality-focus-alpha2-pending-ambiguous-reasoning-review-v1',
        status='prepared_not_applied',time=time.time(),observed_batch=2,session=sid,turn=turn,
        diagnosis='4096-token reasoning exhaustion with empty final content. A complete provisional JSON is followed by continued unresolved latest-image box revisions and a truncated ending; no unique settled final selection is supported.',
        finish_reason=choice['finish_reason'],usage=raw['response'].get('usage'),
        final_content=choice['message'].get('content'),reasoning_characters=len(reasoning),
        reasoning_sha256=hashlib.sha256(reasoning.encode()).hexdigest(),
        complete_provisional_candidate=candidate,provisional_candidate_resolved_focus=resolved,
        complete_provisional_candidate_location=dict(json_path=f'response.choices[0].message.{field}',
            character_start=start,character_end=end,verbatim=reasoning[start:end]),
        subsequent_unresolved_discussion=dict(character_start=end,character_end=len(reasoning),verbatim=later),
        unique_last_complete_selection_supported=False,
        recoverable_source_proposals=dict(texts=candidate['texts'],historical_I1_box_proposal=[[15,80,630,495]],
            latest_I2_box_alternatives=[[0,560,430,980],[0,620,400,980],[120,700,500,990]],
            provenance='Saved reasoning proposals only; none is a final answer or an adopted repair'),
        request_path=str(focus/'request.json'),request_sha256=sha(focus/'request.json'),
        raw_response_path=str(focus/'response.json'),raw_response_sha256=sha(focus/'response.json'),
        request_fingerprint=raw['fingerprint'],image_hashes=raw['request']['image_hashes'],
        actual_history=history,plan_path=str(OUTPUT/'plan.json'),plan_sha256=sha(OUTPUT/'plan.json'),
        plan_fingerprint=plan['fingerprint'],selector_identity=plan['selector_identity'],
        prompt_sha256=plan['selector']['prompt_sha256'],source_identity=q.source_identity(),runtime=str(RUNTIME),
        prior_published_sidecars=prior_sidecars,
        batch1_pack=dict(path=str(pack1),sha256=sha(pack1),identity=q.baseline.read(pack1)['identity']),
        visual_review_required=dict(images=[history[1],history[2]],
            urls=['http://127.0.0.1:18842/mse/mse-097/turn_1.png','http://127.0.0.1:18842/mse/mse-097/turn_2.png'],
            task='Inspect actual I1 and latest I2. Determine whether the latest image contains a tart and explicitly choose any reference/placement or context region based on those PNGs; preserve the absence of a settled final answer and label any adopted choice as content recovery with manual visual provenance.',
            boundary='Do not adopt the provisional JSON as the unique final proposal, infer visible contents from reasoning alone, or silently choose among the conflicting I2 boxes.'),
        proposed_repair=None,visual_inspection_performed=False,new_boxes_created=False,
        no_model_call=True,original_files_modified=False,authorized_repair_published=False,
        application_phase='after_batch_2_independent_sessions_finish',tool_source_sha256=sha(__file__))
    spec['identity'] = q.digest(spec)
    path = JOB/'pending-review/mse__mse-097__turn_3.json'
    assert not path.exists()
    q.write_json(path,spec)
    state = q.baseline.read(JOB/'state.json')
    pending = q.baseline.read(OUTPUT/'pending-sessions.json')['sessions']
    print(json.dumps(dict(status='prepared_not_applied',path=str(path),identity=spec['identity'],
        turn=3,finish_reason='length',unique_final_candidate=False,
        state=state['state'],batch=state['batch'],pending=[row['session'] for row in pending])))


if __name__ == '__main__':
    main()
