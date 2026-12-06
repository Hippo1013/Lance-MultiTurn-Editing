#!/usr/bin/env python3
"""Request-bound, user-authorized repairs around the unchanged A100 runtime."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

POLICY = 'authorized-a100-focus-completion-20261031-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def file_identity(path):
    s = path.stat()
    return dict(inode=s.st_ino, bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def modules():
    runtime = Path(os.environ['FOCUS_FROZEN_RUNTIME']).resolve()
    sys.path[:0] = [str(runtime/'scripts'), str(runtime/'src')]
    import quality_focus_a100 as frozen
    import lance_mice.focus_selector as selector
    return frozen.q, selector


def repaired_value(raw, directory, instructions, q):
    note = read(directory/'authorized-repair.json')
    q.require(note['identity'] == q.digest({k:v for k,v in note.items() if k != 'identity'}), 'Repair identity changed')
    q.require(note['policy'] == POLICY and note['request_fingerprint'] == raw['fingerprint'], 'Repair request changed')
    q.require(note['raw_response_sha256'] == sha(directory/'response.json'), 'Original first response changed')
    q.require(note['image_hashes'] == raw['request']['image_hashes']
              and note['instructions'] == raw['request']['instructions'] == list(instructions), 'Repair history changed')
    focus = q.resolve_focus(note['parsed'], instructions)
    proof = dict(policy=POLICY, identity=note['identity'], sidecar_sha256=sha(directory/'authorized-repair.json'),
                 operations=note['operations'], kind=note['kind'])
    return focus, proof


def prepare():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--specifications', type=Path, required=True)
    a = p.parse_args(sys.argv[2:])
    q, selector = modules()
    from PIL import Image, ImageDraw
    from quality_focus_scope import scope_for
    plan, _ = q.checked_plan(a.output)
    scope = read(os.environ['FOCUS_SCOPE_FILE'])
    allowed = scope_for(plan, scope)
    primary = read(Path('/home/chs/outputs/quality_focus_a100_20261031_v5')/'state.json')
    q.require(primary['state'] == 'finished_with_pending', 'Primary batch has not finished')
    specs = read(a.specifications)
    pending = read(a.output/'pending-sessions.json')['sessions']
    q.require({s['session'] for s in specs} == {s['session'] for s in pending}, 'Repair scope differs from pending sessions')
    originals = {str(p.relative_to(a.output)):file_identity(p)
                 for p in (a.output/'results').rglob('*') if p.is_file()}
    first_answers = {str(p.relative_to(a.output)):sha(p) for p in (a.output/'results').glob('*/*/focus/*/response.json')}
    ready = []
    for spec in specs:
        sid, turn = spec['session'], spec['turn']
        q.require(sid in allowed, 'Delegated session cannot be repaired here')
        directory = a.output/'results'/sid/'focus'/str(turn)
        raw = read(directory/'response.json')
        session = read(a.output/'results'/sid/'session.json')
        q.require(raw['request']['instructions'] == session['instructions'][:turn], 'Instruction binding changed')
        q.require(not (directory/'authorized-repair.json').exists(), 'Repair already published')
        q.require(not (directory.parents[1]/f'turn_{turn}.png').exists(), 'First PNG already exists')
        q.resolve_focus(spec['parsed'], raw['request']['instructions'])
        reasoning = raw['response']['choices'][0]['message'].get('reasoning') or ''
        for evidence in spec.get('saved_reasoning_evidence', []):
            q.require(evidence in reasoning, 'Saved reasoning evidence absent')
        for visual in spec['review'].get('images', []):
            index = int(visual['image_id'][1:])
            path = a.output/'results'/sid/('turn_0_input.png' if index == 0 else f'turn_{index}.png')
            im = Image.open(path).convert('RGB')
            q.require(q.image_hash(im) == raw['request']['image_hashes'][index], 'Reviewed image differs from request')
            visual.update(file_sha256=sha(path), image_hash=raw['request']['image_hashes'][index], path=str(path))
            overlay = im.copy(); draw = ImageDraw.Draw(overlay)
            for box in visual['boxes']:
                draw.rectangle([box[0]*im.width/1000,box[1]*im.height/1000,
                                min(im.width-1,box[2]*im.width/1000),min(im.height-1,box[3]*im.height/1000)],
                               outline='red', width=4)
            dest = a.job/'visual-review'/sid/(visual['image_id']+'-review.png')
            dest.parent.mkdir(parents=True, exist_ok=True); overlay.save(dest)
        note = dict(policy=POLICY, created_at=time.time(), kind=spec['kind'],
            authorization='2026-10-31 user: after A100 primary scope, centrally repair errors using authorized alpha5 method',
            raw_response_sha256=sha(directory/'response.json'), request_fingerprint=raw['fingerprint'],
            image_hashes=raw['request']['image_hashes'], instructions=raw['request']['instructions'],
            parsed=spec['parsed'], operations=spec['operations'], review=spec['review'],
            saved_reasoning_evidence=spec.get('saved_reasoning_evidence', []),
            scope_manifest_identity=scope['identity'], original_final_answer_preserved=True)
        note['identity'] = q.digest(note)
        ready.append((directory, raw, note))
    # Preserve file identities without rereading all existing generated PNGs.
    preservation = dict(time=time.time(), pairs=primary['pairs'], original_plan_sha256=sha(a.output/'plan.json'),
                        files=originals, first_response_sha256=first_answers,
                        method='inode-size-mtime-ns plus SHA256 of every saved first response')
    preservation['identity'] = q.digest(preservation)
    q.write_json(a.job/'primary-preservation.json', preservation)
    for directory, raw, note in ready:
        q.write_json(directory/'authorized-repair.json', note)
        repaired_value(raw, directory, raw['request']['instructions'], q)
    rec = dict(policy=POLICY, time=time.time(), output=str(a.output), original_plan_fingerprint=plan['fingerprint'],
               scope_manifest_identity=scope['identity'], expected_turns=759,
               primary_pairs=primary['pairs'], missing_turns=759-primary['pairs'],
               sessions=[s['session'] for s in specs], repairs=[dict(session=s['session'],turn=s['turn']) for s in specs],
               original_source=q.source_identity(), runtime=str(Path(__file__).resolve().parents[1]),
               preservation_identity=preservation['identity'], specifications_sha256=sha(a.specifications))
    rec['identity'] = q.digest(rec)
    q.write_json(a.job/'repair-manifest.json', rec)
    q.require(all(file_identity(a.output/k) == v for k,v in originals.items()), 'Existing artifact changed during preparation')
    q.write_json(a.job/'repair-validation.json', dict(status='passed', repaired_first_answers=len(ready),
        preserved_pairs=primary['pairs'], preserved_files=len(originals), first_responses=len(first_answers),
        repair_manifest_identity=rec['identity'], no_vlm_request_dispatched=True, time=time.time()))
    print(json.dumps(dict(status='passed', repairs=len(ready), missing_turns=rec['missing_turns'], preserved_pairs=primary['pairs'])), flush=True)


def run():
    q, selector = modules()
    import quality_focus_scope as scope_entry
    job = Path(os.environ['FOCUS_A100_JOB'])
    manifest = read(job/'repair-manifest.json')
    q.require(manifest['identity'] == q.digest({k:v for k,v in manifest.items() if k != 'identity'}), 'Repair manifest changed')
    original_select = selector.FocusSelector.select
    original_execute = q.execute_sessions
    original_edit = q.FocusBackend.edit
    provenance = dict(policy=POLICY, manifest_identity=manifest['identity'], runtime=manifest['runtime'],
                      source_sha256=sha(__file__), primary_pairs=manifest['primary_pairs'])

    def select(self, sid, images, instructions, directory):
        directory = Path(directory)
        if not (directory/'authorized-repair.json').exists():
            return original_select(self, sid, images, instructions, directory)
        request = dict(selector=self.identity, session_id=sid, instructions=list(instructions),
                       image_hashes=[selector.image_hash(im) for im in images],
                       seed=selector.derive_seed(42, sid, 'focus', len(instructions)))
        raw = read(directory/'response.json')
        q.require(raw['request'] == request and raw['fingerprint'] == q.digest(request), 'Repaired request changed on resume')
        focus, proof = repaired_value(raw, directory, instructions, q)
        result = dict(fingerprint=raw['fingerprint'], focus=focus, focus_sha256=q.digest(focus),
                      selector_identity=self.identity, seconds=raw['seconds'], usage=raw['response'].get('usage'),
                      selection_repair=proof)
        path = directory/'focus.json'
        if path.exists():q.require(read(path) == result, 'Repaired focus plan changed')
        else:q.write_json(path, result)
        return result

    def execute(args, items, plan, root, backend):
        selected = [item for item in items if item['session_id'] in manifest['sessions']]
        q.require([item['session_id'] for item in selected] == manifest['sessions'], 'Repair session order/scope changed')
        return original_execute(args, selected, plan, root, backend)

    def edit(self, *args, **kwargs):
        result, diagnostics = original_edit(self, *args, **kwargs)
        diagnostics['repair_batch'] = provenance
        proof = diagnostics['focus_selection'].get('selection_repair')
        if proof:diagnostics['selection_repair'] = proof
        return result, diagnostics

    selector.FocusSelector.select = select
    q.execute_sessions = execute
    q.FocusBackend.edit = edit
    scope_entry.main()


if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='prepare-repairs':prepare()
    else:run()
