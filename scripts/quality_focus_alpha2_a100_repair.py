#!/usr/bin/env python3
"""Bound, punctuation-only tail recovery around the frozen A100 alpha=2 run."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path('/home/chs')
OUTPUT = ROOT / 'outputs/quality_focus_alpha2_a100_20261031_v1'
PRIMARY = ROOT / 'outputs/quality_focus_alpha2_a100_control_20261031_v1'
JOB = ROOT / 'outputs/quality_focus_alpha2_a100_repair_20261101_v1'
RUNTIME = ROOT / 'Lance-MultiTurn-Editing/runtime/quality_focus_alpha2_a100_20261031_v1'
SPLIT = ROOT / 'outputs/quality_alpha2_20261031_v1/split.json'
SPLIT_ID = '40064c92508e96e803476ded175d66cc2922f99d090083eaf1e46e16e8d03539'
PLAN_ID = 'bc09fefba4d3d10fdf6b5b0d27118e2522ab991005df60fb6b294557822ee91d'
POLICY = 'alpha2-a100-pure-json-bracket-repair-v1'


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v): return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
def identity(p):
    s = p.stat()
    return dict(inode=s.st_ino, bytes=s.st_size, mtime_ns=s.st_mtime_ns)
def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + '.part'); t.write_text(json.dumps(v, ensure_ascii=False, indent=2) + '\n'); t.replace(p)
def require(ok, message):
    if not ok: raise RuntimeError(message)


def binding():
    plan, split = read(OUTPUT/'plan.json'), read(SPLIT)
    require(split['identity'] == digest({k:v for k,v in split.items() if k!='identity'}) == SPLIT_ID, 'Split identity differs')
    require(plan['fingerprint'] == digest({k:v for k,v in plan.items() if k!='fingerprint'}) == PLAN_ID, 'Plan identity differs')
    own = split['assignments']['a100']
    require(plan['alpha'] == 2 and plan['turns'] == own['turns'] == 437, 'Wrong alpha/turn scope')
    require(plan['sessions'] == own['sessions'] and len(plan['sessions']) == 107, 'Wrong session scope')
    require(all(sha(RUNTIME/p) == h for p,h in plan['source'].items()), 'Frozen inference source changed')
    return plan


def specifications():
    plan = binding()
    pending = read(OUTPUT/'pending-sessions.json')['sessions']
    specs = [read(p) for p in sorted((PRIMARY/'repair-specifications').glob('*.json'))]
    require(len(specs) == len({s['session'] for s in specs}), 'Repeated specification')
    require({s['session'] for s in specs} == {s['session'] for s in pending}, 'Unreviewed or stale pending scope')
    by_session = {s['session']:s for s in specs}
    specs = [by_session[s] for s in plan['sessions'] if s in by_session]
    module = RUNTIME/'src/lance_mice/focus_compatible.py'
    scope = {}; exec(compile(module.read_text(), str(module), 'exec'), scope)
    tokens = lambda s: re.findall(r'"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?', s)
    for s in specs:
        require(s['identity'] == digest({k:v for k,v in s.items() if k!='identity'}), 'Specification identity differs')
        require(s['state'] == 'prepared_not_applied' and s['kind'] == 'pure_json_format', 'Non-format repair is outside this entry')
        directory = OUTPUT/'results'/s['session']/'focus'/str(s['turn'])
        raw = read(directory/'response.json'); request = read(directory/'request.json')
        require(sha(directory/'response.json') == s['raw_response_sha256'] and sha(directory/'request.json') == s['raw_request_sha256'], 'First answer/request changed')
        require(raw['request'] == request['request'] and raw['fingerprint'] == request['fingerprint'] == s['request_fingerprint'], 'Request binding differs')
        require(raw['request']['instructions'] == s['instructions'] and raw['request']['image_hashes'] == s['image_hashes'], 'Actual history differs')
        require(raw['response']['choices'][0]['finish_reason'] == 'stop', 'Truncated answer cannot use punctuation repair')
        content = raw['response']['choices'][0]['message']['content']
        marker = '],\n"reason"'
        require(content.count(marker) == 1 and s['corrected_content'] == content.replace(marker, ']],\n"reason"', 1), 'Repair is not exactly one closing bracket')
        require(tokens(content) == tokens(s['corrected_content']) and json.loads(s['corrected_content']) == s['parsed'], 'Original selection content changed')
        _, warnings = scope['resolve_compatible_focus'](s['parsed'], s['instructions'])
        require(not warnings, 'Repair would drop selection content')
        require(not (directory.parents[1]/f"turn_{s['turn']}.png").exists(), 'Repair turn already has a PNG')
        session = read(directory.parents[1]/'session.json')
        require(session['instructions'][:s['turn']] == s['instructions'], 'Session history binding differs')
        for i, expected in enumerate(s['image_hashes']):
            path = directory.parents[1]/('turn_0_input.png' if i==0 else f'turn_{i}.png')
            require(str(path) in s['original_files_sha256'] and sha(path)==s['original_files_sha256'][str(path)], 'Reviewed historical PNG changed')
    return plan, specs


def source_files():
    return {str(p):sha(p) for p in [Path(__file__), Path(__file__).with_name('run_quality_focus_alpha2_a100_repair.py')]}


def check():
    plan, specs = specifications()
    value = dict(status='passed', phase='dry_run_only', sessions=len(specs), turns=437,
        pending_sessions=[s['session'] for s in specs], sidecars_published=False, gpu_or_vlm_requests=False,
        plan_fingerprint=plan['fingerprint'], split_identity=SPLIT_ID, control_sources=source_files(), time=time.time())
    write(JOB/'dry-run.json', value); print(json.dumps(value))


def prepare():
    plan, specs = specifications()
    state = read(PRIMARY/'state.json')
    require(state['state'] == 'finished_with_pending', 'Primary batch has not finished')
    require(read(PRIMARY/'cleanup.json')['owned_process_groups_stopped'], 'Primary model processes not cleaned up')
    require(not (JOB/'repair-manifest.json').exists(), 'Repair manifest already exists; resume it instead')
    files = {str(p.relative_to(OUTPUT)):identity(p) for p in (OUTPUT/'results').rglob('*') if p.is_file()}
    answers = {str(p.relative_to(OUTPUT)):sha(p) for p in (OUTPUT/'results').glob('*/*/focus/*/response.json')}
    primary = dict(files=files, first_response_sha256=answers, plan_sha256=sha(OUTPUT/'plan.json'),
        primary_completion_sha256=sha(OUTPUT/'completion.json'), pairs=state['pairs'], time=time.time())
    primary['identity'] = digest(primary)
    ready = []
    for s in specs:
        directory=OUTPUT/'results'/s['session']/'focus'/str(s['turn'])
        require(not (directory/'authorized-repair.json').exists(), 'Sidecar already published')
        note=dict(policy=POLICY, kind='pure_json_format', specification_identity=s['identity'],
            raw_response_sha256=s['raw_response_sha256'], raw_request_sha256=s['raw_request_sha256'],
            request_fingerprint=s['request_fingerprint'], image_hashes=s['image_hashes'], instructions=s['instructions'],
            parsed=s['parsed'], corrected_content=s['corrected_content'], operations=s['operations'],
            original_final_answer_preserved=True, created=time.time())
        note['identity']=digest(note); ready.append((directory,note))
    write(JOB/'primary-preservation.json', primary)
    for directory,note in ready: write(directory/'authorized-repair.json',note)
    manifest=dict(policy=POLICY, sessions=[s['session'] for s in specs], repairs=[dict(session=s['session'],turn=s['turn']) for s in specs],
        expected_sessions=107, expected_turns=437, alpha=2, original_runtime=str(RUNTIME), output=str(OUTPUT),
        original_plan_fingerprint=PLAN_ID, split_identity=SPLIT_ID, primary_preservation_identity=primary['identity'],
        control_sources=source_files(), specification_identities=[s['identity'] for s in specs], time=time.time())
    manifest['identity']=digest(manifest);write(JOB/'repair-manifest.json',manifest)
    verify_preservation();print(json.dumps(dict(status='prepared',sessions=len(specs),primary_pairs=state['pairs'],manifest_identity=manifest['identity'])))


def ensure_ready():
    binding();m=read(JOB/'repair-manifest.json')
    require(m['identity']==digest({k:v for k,v in m.items() if k!='identity'}), 'Repair manifest identity differs')
    require(m['original_plan_fingerprint']==PLAN_ID and m['split_identity']==SPLIT_ID, 'Repair scope differs')
    require(m['control_sources']==source_files(), 'Repair control source changed')
    require(read(PRIMARY/'cleanup.json')['owned_process_groups_stopped'], 'Primary processes are not released')
    return m


def verify_preservation():
    p=read(JOB/'primary-preservation.json')
    require(p['identity']==digest({k:v for k,v in p.items() if k!='identity'}), 'Preservation identity differs')
    require(sha(OUTPUT/'plan.json')==p['plan_sha256'] and sha(OUTPUT/'completion.json')==p['primary_completion_sha256'], 'Primary plan/completion changed')
    require(all(identity(OUTPUT/k)==v for k,v in p['files'].items()), 'Primary result file identity changed')
    require(all(sha(OUTPUT/k)==v for k,v in p['first_response_sha256'].items()), 'Primary first response changed')
    return p


def modules():
    sys.path[:0]=[str(RUNTIME/'scripts'),str(RUNTIME/'src')]
    import quality_focus_a100 as frozen
    import lance_mice.focus_selector as selector
    return frozen.q,selector


def repaired(raw,directory,instructions,q):
    note=read(directory/'authorized-repair.json')
    require(note['identity']==digest({k:v for k,v in note.items() if k!='identity'}) and note['policy']==POLICY,'Invalid repair sidecar')
    require(note['raw_response_sha256']==sha(directory/'response.json') and note['raw_request_sha256']==sha(directory/'request.json'),'Original first answer/request changed')
    require(note['request_fingerprint']==raw['fingerprint'] and note['instructions']==list(instructions)==raw['request']['instructions'] and note['image_hashes']==raw['request']['image_hashes'],'Repaired history binding differs')
    original=raw['response']['choices'][0]
    require(original['finish_reason']=='stop' and original['message']['content'].count('],\n"reason"')==1,'Original is no longer the reviewed complete answer')
    require(note['corrected_content']==original['message']['content'].replace('],\n"reason"',']],\n"reason"',1) and json.loads(note['corrected_content'])==note['parsed'],'Punctuation repair changed')
    proof=dict(policy=POLICY,identity=note['identity'],sidecar_sha256=sha(directory/'authorized-repair.json'),operations=note['operations'],kind=note['kind'])
    return q.resolve_focus(note['parsed'],instructions),proof


def run():
    manifest=ensure_ready();verify_preservation();q,selector=modules()
    original_select=selector.FocusSelector.select;original_execute=q.execute_sessions;original_edit=q.FocusBackend.edit
    def select(self,sid,images,instructions,directory):
        directory=Path(directory)
        if not (directory/'authorized-repair.json').exists():return original_select(self,sid,images,instructions,directory)
        raw=read(directory/'response.json')
        request=dict(selector=self.identity,session_id=sid,instructions=list(instructions),image_hashes=[selector.image_hash(im) for im in images],seed=selector.derive_seed(42,sid,'focus',len(instructions)))
        require(raw['request']==request and raw['fingerprint']==digest(request),'Repaired input no longer matches original request')
        focus,proof=repaired(raw,directory,instructions,q)
        result=dict(fingerprint=raw['fingerprint'],focus=focus,focus_sha256=digest(focus),selector_identity=self.identity,seconds=raw['seconds'],usage=raw['response'].get('usage'),selection_repair=proof)
        path=directory/'focus.json'
        if path.exists():require(read(path)==result,'Repaired focus changed')
        else:write(path,result)
        return result
    def execute(args,items,plan,root,backend):
        selected=[item for item in items if item['session_id'] in manifest['sessions']]
        require([i['session_id'] for i in selected]==manifest['sessions'],'Repair session scope differs')
        return original_execute(args,selected,plan,root,backend)
    def edit(self,*args,**kwargs):
        image,diagnostics=original_edit(self,*args,**kwargs)
        diagnostics['repair_batch']=dict(policy=POLICY,manifest_identity=manifest['identity'])
        proof=diagnostics['focus_selection'].get('selection_repair')
        if proof:diagnostics['selection_repair']=proof
        return image,diagnostics
    selector.FocusSelector.select=select;q.execute_sessions=execute;q.FocusBackend.edit=edit
    q.main()


def validate():
    manifest=ensure_ready();primary=verify_preservation();q,_=modules()
    require(read(JOB/'cleanup.json')['owned_process_groups_stopped'],'Repair model cleanup incomplete')
    require(read(OUTPUT/'repair-completion.json')['complete'],'Repair queue has not completed')
    require(not read(OUTPUT/'pending-sessions.json')['sessions'],'Pending sessions remain')
    plan,items=q.checked_plan(OUTPUT)
    source=inspect.getsource(q.validate_session)
    old="        require(answer['finish_reason']=='stop', 'Incomplete saved VLM response')\n        parsed,repair=decode_focus_json(answer['message']['content'])"
    new="""        if (directory/'focus'/str(t)/'authorized-repair.json').exists():
            _, proof = repaired(raw, directory/'focus'/str(t), item['instructions'][:t], _q)
            parsed = baseline.read(directory/'focus'/str(t)/'authorized-repair.json')['parsed']
            repair = None
            require(selected.get('selection_repair') == proof == backend.get('selection_repair'), 'Repair proof changed')
        else:
            require(answer['finish_reason']=='stop', 'Incomplete saved VLM response')
            parsed,repair=decode_focus_json(answer['message']['content'])"""
    require(source.count(old)==1,'Frozen validator differs')
    namespace=dict(vars(q),repaired=repaired,_q=q);exec(compile(source.replace(old,new),'<alpha2-punctuation-sidecar-audit>','exec'),namespace)
    rows=[row for item in items for row in namespace['validate_session'](OUTPUT/'results',item,plan,complete=True)]
    require(len(rows)==437 and len(items)==107,'Wrong complete coverage')
    require(len(list((OUTPUT/'results').glob('*/*/turn_[1-9]*.png')))==437,'Unexpected extra PNG')
    require(len(list((OUTPUT/'results').glob('*/*/focus/*/response.json')))==437,'Wrong first-response coverage')
    new_metadata=[p for p in (OUTPUT/'results').glob('*/*/turn_[1-9]*.json') if str(p.relative_to(OUTPUT)) not in primary['files']]
    require(len(new_metadata)==437-primary['pairs'],'Unexpected number of newly completed turns')
    require(all(read(p)['backend']['repair_batch']['manifest_identity']==manifest['identity'] for p in new_metadata),'New output repair provenance differs')
    actual_sidecars={str(p.relative_to(OUTPUT/'results')) for p in (OUTPUT/'results').glob('*/*/focus/*/authorized-repair.json')}
    expected_sidecars={f"{r['session']}/focus/{r['turn']}/authorized-repair.json" for r in manifest['repairs']}
    require(actual_sidecars==expected_sidecars,'Unreviewed or missing repair sidecar')
    actual={str(p.parent.relative_to(OUTPUT/'results')) for p in (OUTPUT/'results').rglob('session.json')}
    require(actual==set(plan['sessions']),'Unexpected session output')
    verify_preservation()
    value=dict(status='passed',complete=True,sessions=107,turns=437,alpha=2,fingerprint=PLAN_ID,no_gt_history=True,
        repaired_first_answers=len(manifest['repairs']),repair_manifest_identity=manifest['identity'],
        preserved_primary_pairs=primary['pairs'],preserved_first_responses=len(primary['first_response_sha256']),time=time.time())
    write(OUTPUT/'validation.json',value);write(JOB/'final-validation.json',value);print(json.dumps(value))


def validate_cpu():
    temporary=Path(subprocess.check_output(['mktemp','-d','/tmp/umm-alpha2-a100-final-audit.XXXXXX'],text=True).strip())
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',LANCE_FOCUS_SELECTION_POLICY='compatible',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TMPDIR=str(temporary),XDG_CACHE_HOME=str(temporary/'cache'),
        TRITON_CACHE_DIR=str(temporary/'triton'),TORCHINDUCTOR_CACHE_DIR=str(temporary/'inductor'),
        LD_LIBRARY_PATH='/home/chs/tools/cuda-compat/compat:/home/chs/envs/quality-judge/lib:'+os.environ.get('LD_LIBRARY_PATH',''))
    try:subprocess.run([str(ROOT/'envs/quality-judge/bin/python'),'-B',str(Path(__file__)),'validate'],env=env,check=True)
    finally:
        shutil.rmtree(temporary)
        write(JOB/'manual-validation-cleanup.json',dict(temporary_directory_removed=str(temporary),time=time.time()))


if __name__=='__main__':
    command=sys.argv[1] if len(sys.argv)>1 else ''
    if command=='run':run()
    elif command in ('check','prepare','validate','validate-cpu'):
        require(len(sys.argv)==2,'This recovery entry has fixed run bindings')
        {'check':check,'prepare':prepare,'validate':validate,'validate-cpu':validate_cpu}[command]()
    else:raise SystemExit('Usage: quality_focus_alpha2_a100_repair.py {check|prepare|run|validate|validate-cpu}')
