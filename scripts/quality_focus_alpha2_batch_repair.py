#!/usr/bin/env python3
"""Check and explicitly publish reviewed alpha2 sidecars after a finished batch.

format-check validates prepared format repairs in a system-temporary staging
directory and never publishes. check captures original-file hashes and stages
the complete reviewed pack. publish requires that check receipt and revalidates
every sidecar before the resident coordinator can observe the final one.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit

BASE = Path('/media/datasets/lihaoran/chs/exp0_attention/Lance-infer-on-EdiVal')
JOB = BASE / 'outputs/quality_focus_alpha2_a800_20261031_v1'
OUTPUT = BASE / 'outputs/quality_focus_alpha2_a800_results_20261031_v1'
RUNTIME = BASE / 'runtime/quality_focus_alpha2_a800_20261031_v1'
SPLIT = BASE / 'outputs/quality_alpha2_20261031_v1/split.json'
PLAN_ID = '654b227c0c4a70f6daf905a8d849e307693a8e0367a2cb8c4fce6f9d33363243'
SPLIT_ID = '40064c92508e96e803476ded175d66cc2922f99d090083eaf1e46e16e8d03539'
FORMAT_SCHEMAS = {
    'quality-focus-alpha2-prepared-format-repair-v1',
    'quality-focus-alpha2-prepared-duplicate-repair-v1',
    'quality-focus-alpha2-prepared-occurrence-key-repair-v1',
}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bootstrap(job):
    assert job.resolve() == JOB and OUTPUT.is_dir() and RUNTIME.is_dir()
    sys.path[:0] = [str(RUNTIME / 'scripts'), str(RUNTIME / 'src')]
    import quality_focus as q
    from lance_mice.focus_completion import POLICY, read_answer
    plan, items = q.checked_plan(OUTPUT)
    assert socket.gethostname() == plan['execution']['hostname']
    assert plan['alpha'] == 2 and len(items) == 106 and plan['turns'] == 437
    assert plan['fingerprint'] == PLAN_ID
    split = read(SPLIT)
    assert split['identity'] == q.digest({k:v for k,v in split.items() if k != 'identity'}) == SPLIT_ID
    assert split['assignments']['a800']['sessions'] == plan['sessions']
    assert split['assignments']['a800']['turns'] == 437
    assert sha(SPLIT) == plan['execution_scope']['manifest_sha256']
    launch = read(JOB / 'launch.json')
    assert launch['runtime'] == str(RUNTIME)
    assert launch['groups'][0]['fingerprint'] == PLAN_ID
    return q, POLICY, read_answer, plan


def batch_state():
    state = read(JOB / 'state.json')
    assert state['state'] == 'awaiting_batch_repairs', 'Batch must have finished before capture/check/publication'
    assert state['alpha'] == 2 and isinstance(state['batch'], int)
    return state['batch']


def pending_turns():
    rows = read(OUTPUT / 'pending-sessions.json')['sessions']
    pending = {}
    for row in rows:
        sid = row['session']
        directory = OUTPUT / 'results' / sid
        total = len(read(directory / 'session.json')['instructions'])
        turn = next((t for t in range(1,total+1) if not (directory / f'turn_{t}.json').exists()), None)
        assert turn and sid not in pending
        assert not (directory / f'turn_{turn}.png').exists(), 'Orphan PNG must be resolved separately'
        pending[sid] = turn
    assert pending, 'No pending batch to repair'
    return pending


def verify_preservation(q, snapshot):
    assert snapshot['identity'] == q.digest({k:v for k,v in snapshot.items() if k != 'identity'})
    assert snapshot['plan_fingerprint'] == PLAN_ID and snapshot['plan_sha256'] == sha(OUTPUT / 'plan.json')
    assert snapshot['runtime_source'] == q.source_identity()
    for relative, expected in snapshot['preserved_files'].items():
        assert sha(OUTPUT / relative) == expected, f'Original artifact changed: {relative}'


def capture(q, batch):
    path = JOB / f'batch-{batch}-preservation.json'
    if path.exists():
        snapshot = read(path)
        assert snapshot['batch'] == batch
        verify_preservation(q, snapshot)
        return snapshot
    files = {str(p.relative_to(OUTPUT)):sha(p) for p in sorted((OUTPUT / 'results').rglob('*')) if p.is_file()}
    assert files
    snapshot = dict(schema='quality-focus-alpha2-preservation-v1',time=time.time(),batch=batch,
        plan_fingerprint=PLAN_ID,plan_sha256=sha(OUTPUT/'plan.json'),runtime_source=q.source_identity(),
        preserved_files=files,first_responses=sum(p.endswith('/response.json') for p in files),
        generated_pngs=sum(p.endswith('.png') and not p.endswith('/turn_0_input.png') for p in files),
        pending_turns=pending_turns(),source_sha256=sha(__file__))
    snapshot['identity'] = q.digest(snapshot)
    assert batch_state() == batch
    q.write_json(path,snapshot)
    return snapshot


def prepared(q, path, expected_identity, plan):
    path = Path(path).resolve()
    assert path.parent in {JOB/'repair-specifications', JOB/'pending-review'}
    spec = read(path)
    assert spec['identity'] == q.digest({k:v for k,v in spec.items() if k != 'identity'}) == expected_identity
    assert spec['status'] == 'prepared_not_applied'
    assert spec['plan_fingerprint'] == PLAN_ID and spec['plan_sha256'] == sha(OUTPUT/'plan.json')
    assert spec['source_identity'] == plan['source']
    sid, turn = spec['session'], spec['turn']
    assert sid in plan['sessions']
    directory = OUTPUT/'results'/sid
    focus = directory/'focus'/str(turn)
    assert not (focus/'authorized-repair.json').exists(), 'Do not overwrite an existing sidecar'
    raw = read(focus/'response.json')
    request = read(focus/'request.json')
    assert spec['raw_response_path'] == str(focus/'response.json')
    assert spec['request_path'] == str(focus/'request.json')
    assert sha(focus/'response.json') == spec['raw_response_sha256']
    assert sha(focus/'request.json') == spec['request_sha256']
    assert raw['request'] == request['request'] and raw['fingerprint'] == request['fingerprint'] == spec['request_fingerprint']
    assert q.digest(raw['request']) == raw['fingerprint']
    assert raw['request']['image_hashes'] == spec['image_hashes']
    assert len(spec['actual_history']) == turn == len(raw['request']['image_hashes'])
    from PIL import Image
    for t, history in enumerate(spec['actual_history']):
        actual = directory/('turn_0_input.png' if t == 0 else f'turn_{t}.png')
        assert history['path'] == str(actual) and history['sha256'] == sha(actual)
        with Image.open(actual) as image:
            pixels = q.image_hash(image)
        assert pixels == history['image_hash'] == raw['request']['image_hashes'][t]
    assert raw['request']['instructions'] == read(directory/'session.json')['instructions'][:turn]
    return spec, raw, focus


def visual_review(spec, raw, parsed, review):
    assert review['method'] == 'browser_actual_png'
    assert isinstance(review['reviewer'],str) and review['reviewer'].strip()
    assert isinstance(review['notes'],str) and review['notes'].strip()
    history = {f'I{i}':row for i,row in enumerate(spec['actual_history'])}
    evidence = review['evidence']
    log_path = Path(evidence['server_log_path']).resolve()
    assert log_path == JOB/'visual-review-server.log'
    assert sha(log_path) == evidence['server_log_sha256']
    log = log_path.read_text()
    seen = set()
    for image in review['images']:
        name = image['image_id']
        assert name in history and name not in seen
        seen.add(name)
        assert image['file_sha256'] == history[name]['sha256']
        assert image['image_hash'] == history[name]['image_hash']
        url = urlsplit(image['url'])
        assert url.scheme == 'http' and url.netloc == '127.0.0.1:18842'
        assert url.path == f'/{spec["session"]}/turn_{int(name[1:])}.png'
        assert f'GET {url.path} HTTP/1.1" 200 ' in log
        assert isinstance(image['observation'],str) and image['observation'].strip()
        actual = next((row for row in parsed['images'] if row['image_id'] == name),None)
        if actual is not None:
            assert image['boxes'] == actual['boxes']
    assert f'I{spec["turn"]-1}' in seen, 'Latest actual PNG must have been visually reviewed'
    return seen


def make_note(q, policy, plan, entry, authorization):
    spec, raw, focus = prepared(q,entry['prepared_path'],entry['prepared_identity'],plan)
    kind = entry['kind']
    operations = entry.get('operations')
    review = copy.deepcopy(entry.get('review',{}))
    visual_specification = None
    if kind != 'format':
        visual_path = Path(entry['visual_specification_path']).resolve()
        assert visual_path.parent == JOB/'visual-specifications'
        visual = read(visual_path)
        assert visual['identity'] == q.digest({k:v for k,v in visual.items() if k != 'identity'}) == entry['visual_specification_identity']
        assert visual['status'] == 'prepared_not_applied'
        assert visual['prepared_identity'] == spec['identity'] and visual['prepared_path'] == entry['prepared_path']
        assert visual['kind'] == kind and visual['parsed'] == entry['parsed']
        assert visual['operations'] == operations and visual['review'] == review
        assert visual['raw_response_sha256'] == spec['raw_response_sha256']
        assert visual['plan_fingerprint'] == PLAN_ID and visual['plan_sha256'] == sha(OUTPUT/'plan.json')
        assert visual['source_identity'] == plan['source']
        visual_specification = dict(path=str(visual_path),identity=visual['identity'],sha256=sha(visual_path))
    if kind == 'format':
        assert spec['schema'] in FORMAT_SCHEMAS
        parsed = copy.deepcopy(spec['parsed'])
        assert entry.get('parsed',parsed) == parsed
        assert operations is None or operations == spec['operations']
        operations = list(spec['operations'])
        review = dict(kind='pure_representation_repair',prepared_identity=spec['identity'])
    elif kind == 'manual_visual':
        assert spec['schema'] == 'quality-focus-alpha2-pending-visual-review-v1'
        parsed = copy.deepcopy(entry['parsed'])
        original = spec['preserve_existing_selections']
        assert parsed['texts'] == original['texts'], 'Preserve original valid text selection'
        for original_image in original['images']:
            assert original_image in parsed['images'], 'Preserve original valid historical image/boxes/reason'
        latest = f'I{spec["turn"]-1}'
        assert {r['image_id'] for r in parsed['images']} == {r['image_id'] for r in original['images']} | {latest}
        seen = visual_review(spec,raw,parsed,review)
        assert {row['image_id'] for row in original['images']} <= seen
        assert operations and 'human_visual_add_latest_image_region' in operations
        review['kind'] = 'human_visual_add_latest_image_region'
    elif kind == 'saved_reasoning_content_restoration':
        assert spec['schema'] == 'quality-focus-alpha2-pending-reasoning-review-v1'
        parsed = copy.deepcopy(spec['saved_reasoning_candidate'])
        assert entry.get('parsed',parsed) == parsed, 'Changing the candidate needs separate explicit manual provenance'
        visual_review(spec,raw,parsed,review)
        assert operations and 'restore_explicit_saved_reasoning_proposal' in operations
        reasoning = raw['response']['choices'][0]['message'].get('reasoning') or raw['response']['choices'][0]['message'].get('reasoning_content') or ''
        excerpt = spec['reasoning_proposal_location']['excerpt']
        assert excerpt in reasoning
        assert hashlib.sha256(reasoning.encode()).hexdigest() == spec['reasoning_sha256']
        review['kind'] = 'saved_reasoning_content_restoration'
        review['saved_reasoning_evidence'] = excerpt
        review['not_a_vlm_final_answer'] = True
    else:
        raise AssertionError('Unknown reviewed repair kind')
    q.resolve_focus(parsed,raw['request']['instructions'])
    note = dict(policy=policy,created_at=time.time(),authorization=authorization,
        raw_response_sha256=spec['raw_response_sha256'],request_fingerprint=raw['fingerprint'],
        image_hashes=raw['request']['image_hashes'],parsed=parsed,operations=operations,review=review,
        prepared_path=entry['prepared_path'],prepared_identity=spec['identity'],repair_kind=kind,
        plan_fingerprint=PLAN_ID,plan_sha256=sha(OUTPUT/'plan.json'))
    if visual_specification is not None:
        note['visual_specification'] = visual_specification
    note['identity'] = q.digest(note)
    return dict(session=spec['session'],turn=spec['turn'],focus=str(focus),raw=raw,note=note)


def stage_all(q, read_answer, rows):
    temp = Path(subprocess.check_output(['mktemp','-d','/tmp/umm-alpha2-sidecar-check.XXXXXX'],text=True).strip())
    proofs = []
    try:
        for i,row in enumerate(rows):
            directory = temp/str(i)
            directory.mkdir()
            source = Path(row['focus'])/'response.json'
            (directory/'response.json').write_bytes(source.read_bytes())
            q.write_json(directory/'authorized-repair.json',row['note'])
            parsed,_,proof = read_answer(row['raw'],directory,row['raw']['request']['instructions'])
            assert parsed == row['note']['parsed'] and proof
            q.resolve_focus(parsed,row['raw']['request']['instructions'])
            proofs.append(dict(session=row['session'],turn=row['turn'],identity=row['note']['identity']))
    finally:
        shutil.rmtree(temp)
    return proofs


def load_pack(q,path):
    pack = read(path)
    assert pack['schema'] == 'quality-focus-alpha2-reviewed-repairs-v1'
    assert pack['identity'] == q.digest({k:v for k,v in pack.items() if k != 'identity'})
    assert isinstance(pack['authorization'],str) and pack['authorization'].strip()
    return pack


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['format-check','pack-check','capture','check','publish'])
    p.add_argument('--job',type=Path,default=JOB)
    p.add_argument('--specifications',type=Path)
    a = p.parse_args()
    q,policy,read_answer,plan = bootstrap(a.job)
    if a.command == 'format-check':
        entries = []
        for path in sorted((JOB/'repair-specifications').glob('*.json')):
            spec = read(path)
            if spec['schema'] in FORMAT_SCHEMAS:
                entries.append(dict(prepared_path=str(path),prepared_identity=spec['identity'],kind='format'))
        rows = [make_note(q,policy,plan,e,'UNPUBLISHED STAGING CHECK ONLY') for e in entries]
        proofs = stage_all(q,read_answer,rows)
        receipt = dict(status='passed',command='format-check',time=time.time(),repairs=proofs,
            published=False,no_model_calls=True,source_sha256=sha(__file__))
        q.write_json(JOB/'format-staging-validation.json',receipt)
        print(json.dumps(dict(status='passed',checked=len(rows),published=False)))
        return
    if a.command == 'pack-check':
        assert a.specifications is not None
        pack = load_pack(q,a.specifications)
        rows = [make_note(q,policy,plan,e,pack['authorization']) for e in pack['repairs']]
        pending = pending_turns()
        assert len(rows) == len(pending) and len({r['session'] for r in rows}) == len(rows)
        assert {r['session']:r['turn'] for r in rows} == pending
        proofs = stage_all(q,read_answer,rows)
        receipt = dict(status='passed',command='pack-check',time=time.time(),repairs=proofs,
            specifications_sha256=sha(a.specifications),published=False,no_model_calls=True,
            source_sha256=sha(__file__),batch_capture_not_performed=True)
        q.write_json(JOB/'pack-staging-validation.json',receipt)
        print(json.dumps(dict(status='passed',checked=len(rows),published=False,batch_capture_not_performed=True)))
        return
    batch = batch_state()
    snapshot = capture(q,batch)
    if a.command == 'capture':
        print(json.dumps(dict(status='captured',identity=snapshot['identity'],files=len(snapshot['preserved_files']))))
        return
    assert a.specifications is not None
    pack = load_pack(q,a.specifications)
    pending = pending_turns()
    rows = [make_note(q,policy,plan,e,pack['authorization']) for e in pack['repairs']]
    assert len(rows) == len(pending)
    assert len({r['session'] for r in rows}) == len(rows)
    assert {r['session']:r['turn'] for r in rows} == pending == snapshot['pending_turns']
    proofs = stage_all(q,read_answer,rows)
    verify_preservation(q,snapshot)
    assert batch_state() == batch
    notes_path = JOB/f'batch-{batch}-prepared-sidecars.json'
    check_path = JOB/f'batch-{batch}-repair-check.json'
    if a.command == 'check':
        q.write_json(notes_path,dict(rows=[{k:v for k,v in r.items() if k != 'raw'} for r in rows]))
        receipt = dict(status='passed',time=time.time(),batch=batch,repairs=proofs,
            preservation_identity=snapshot['identity'],specifications_path=str(a.specifications.resolve()),
            specifications_sha256=sha(a.specifications),prepared_notes_sha256=sha(notes_path),
            source_sha256=sha(__file__),published=False,no_model_calls=True)
        q.write_json(check_path,receipt)
        print(json.dumps(dict(status='passed',checked=len(rows),published=False,receipt=str(check_path))))
        return
    checked = read(check_path)
    assert checked['status'] == 'passed' and not checked['published'] and checked['batch'] == batch
    assert checked['source_sha256'] == sha(__file__)
    assert checked['specifications_sha256'] == sha(a.specifications)
    assert checked['prepared_notes_sha256'] == sha(notes_path)
    assert checked['preservation_identity'] == snapshot['identity']
    saved_rows = read(notes_path)['rows']
    assert [(r['session'],r['turn']) for r in saved_rows] == [(r['session'],r['turn']) for r in rows]
    for saved,current in zip(saved_rows,rows):
        # Publication uses the exact prechecked note; no new timestamp/identity.
        assert {k:v for k,v in saved['note'].items() if k not in {'created_at','identity'}} == {
            k:v for k,v in current['note'].items() if k not in {'created_at','identity'}}
        current['note'] = saved['note']
    proofs = stage_all(q,read_answer,rows)
    verify_preservation(q,snapshot)
    assert batch_state() == batch
    for row in rows:
        assert not (Path(row['focus'])/'authorized-repair.json').exists()
    # All pending notes have passed read_answer and strict resolve in staging.
    # The existing coordinator may resume as soon as the final note is visible.
    for row in rows:
        q.write_json(Path(row['focus'])/'authorized-repair.json',row['note'])
    verify_preservation(q,snapshot)
    receipt = dict(status='published',time=time.time(),batch=batch,repairs=proofs,
        preservation_identity=snapshot['identity'],specifications_sha256=sha(a.specifications),
        source_sha256=sha(__file__),no_model_calls_dispatched_by_publisher=True,
        resident_coordinator_owns_resumption=True,existing_artifacts_unchanged=True)
    q.write_json(JOB/f'batch-{batch}-repair-publication.json',receipt)
    print(json.dumps(dict(status='published',repairs=len(rows),manual_worker_started=False)))


if __name__ == '__main__':
    main()
