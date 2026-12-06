#!/usr/bin/env python3
"""Serial quality-set VLM focus experiment; pilot and full runs are explicit."""
from __future__ import annotations

import argparse
import fcntl
from dataclasses import asdict, replace
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'src'))
sys.path.insert(0, str(PROJECT/'scripts'))
import quality_eval as baseline
from PIL import Image, ImageDraw
from lance_mice.backend import OmniBackend
from lance_mice.dataset import Sample
from lance_mice.focus import focus_keys, require, resolve_focus
from lance_mice.focus_selector import FocusSelector, FocusSelectionError, PROMPT, MODEL
from lance_mice.focus_json import decode_focus_json
from lance_mice.images import image_hash, bucket_size
from lance_mice.protocol import digest, derive_seed
from lance_mice.runner import run_session, write_json, model_identity
from prepare_focus_vlm import REVISION as SELECTOR_REVISION

PILOT = ['lme/lme-0002', 'weave/weave-023', 'i2ebench/i2e-BGReplacement-0032_jpg']
PROMPT_DEV_FIRST_TURN = [
    'weave/weave-023',
    'compbench/comp-remove-03c21af7_00020_t1_png',
    'magicbrush/magic-161047',
    'omni/sample-184',
    'i2ebench/i2e-BGReplacement-0032_jpg',
    'lme/lme-0002',
]
SETTINGS = replace(baseline.SETTINGS, attention_format='target-token-region-stats-v2')
QUERY_CHUNK = 256


def source_identity():
    scripts=['quality_focus.py','quality_eval.py','run_focus_vlm.sh','run_quality_focus.sh','qualify_quality_focus.py',
             'run_focus_qualification.sh','focus_resources.py','focus_review.py','prepare_focus_vlm.py',
             'patch_focus_vlm_sm80.py','qualify_focus_vlm_sm80.py']
    paths = list((PROJECT/'src/lance_mice').glob('*.py')) + [PROJECT/'scripts'/name for name in scripts]
    return {str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def environment_identity():
    return dict(python=sys.version,packages={name:importlib.metadata.version(name)
        for name in ('torch','vllm','vllm-omni','transformers','numpy','Pillow')})


def selector_model_identity(receipt,patch):
    require(receipt['status']=='downloaded' and receipt['repo']==MODEL,'Wrong/incomplete VLM download receipt')
    require(receipt['revision']==SELECTOR_REVISION,'Unexpected selector checkpoint revision')
    destination=Path(receipt['destination'])
    stats={}
    for relative,expected in receipt['files'].items():
        path=destination/relative
        stat=path.stat()
        require(stat.st_size==expected['bytes'],f'Incomplete VLM file: {relative}')
        stats[relative]=dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
    require(patch['status']=='patched' and patch['patch']=='sm80-ple-fp8-byte-gather-v1'
            and patch['weight_conversion'] is False,'Missing selector compatibility qualification')
    module=Path(patch['selector'])/'vllm'/patch['module']
    require(baseline.sha(module)==patch['patched_sha256'],'Selector compatibility module changed')
    require(baseline.sha(Path(patch['base'])/'vllm'/patch['module'])==patch['base_sha256'],'Shared Lance vLLM was modified')
    return dict(repo=receipt['repo'],revision=receipt['revision'],files=receipt['files'],destination=str(destination),
                local_stats=stats,runtime_patch=patch)


def prepare(args):
    require(not args.output.exists(), 'Prepare requires a fresh output directory')
    data = baseline.load_dataset(args.dataset)
    ids = PILOT if args.selection == 'pilot' else [s['session_id'] for s in data['samples']]
    items = [s for s in data['samples'] if s['session_id'] in ids]
    require(set(ids) == {s['session_id'] for s in items}, 'Requested sessions absent')
    receipt = baseline.read(args.model_receipt)
    require(receipt['status'] == 'downloaded' and receipt['repo'] == MODEL, 'Wrong/incomplete VLM download receipt')
    selector = FocusSelector(args.base_url, selector_model_identity(receipt,baseline.read(args.model_receipt.with_name('sm80-patch.json'))))
    plan = dict(schema='quality-focus-run-v1', run_id=args.run_id, alpha=args.alpha,
                recompute_noop=args.recompute_noop, query_chunk=QUERY_CHUNK, selection=args.selection, sessions=ids,
                turns=sum(len(s['instructions']) for s in items), dataset=str(args.dataset.resolve()),
                dataset_fingerprint=data['fingerprint'], dataset_json_sha256=baseline.sha(args.dataset/'dataset.json'),
                model=str(args.model.resolve()), model_files=model_identity(args.model), settings=asdict(SETTINGS),
                system_sha256=baseline.SYSTEM_SHA256, source=source_identity(), selector=selector.config,
                lance_environment=environment_identity(),
                selector_identity=selector.identity, base_url=args.base_url,
                execution=dict(host_alias='a800_0', hostname=socket.gethostname(), gpu_uuid=args.gpu_uuid,
                               worker_id='quality-focus', shard_id=0, num_shards=1, concurrency=1),
                formal_autostart=False)
    plan['fingerprint'] = digest(plan)
    args.output.mkdir(parents=True)
    write_json(args.output/'plan.json', plan)
    print(json.dumps(dict(state='prepared', alpha=args.alpha, turns=plan['turns'], fingerprint=plan['fingerprint'])))


def checked_plan(output):
    plan = baseline.read(output/'plan.json')
    require(digest({k:v for k,v in plan.items() if k != 'fingerprint'}) == plan['fingerprint'], 'Run plan changed')
    current_source=source_identity()
    recovery=None
    if plan['source']!=current_source:
        recovery=baseline.read(output/'recovery.json')
        require(digest({k:v for k,v in recovery.items() if k!='identity'})==recovery['identity'],'Recovery receipt changed')
        require(recovery['original_plan_fingerprint']==plan['fingerprint'] and recovery['runtime_source']==current_source,
                'Unapproved recovery runtime')
        original=Path(recovery['original_runtime'])
        require(all(baseline.sha(original/p)==sha for p,sha in plan['source'].items()),'Original frozen source changed')
        changes={p for p in set(plan['source'])|set(current_source) if plan['source'].get(p)!=current_source.get(p)}
        require(changes==set(recovery['changed_files']) and changes <= {
            'src/lance_mice/focus_json.py','src/lance_mice/focus_selector.py','scripts/quality_focus.py'},'Generation code changed')
        for path,sha in recovery['preserved_files'].items():
            require(baseline.sha(output/path)==sha,f'Preserved original artifact changed: {path}')
    require(plan['lance_environment']==environment_identity(),'Lance environment changed')
    require(plan['settings'] == json.loads(json.dumps(asdict(SETTINGS))) and plan['system_sha256'] == baseline.SYSTEM_SHA256,
            'Generation settings or official system changed')
    require(plan['model_files'] == model_identity(Path(plan['model'])), 'Lance weights changed')
    model=plan['selector']['model_identity']
    patch=model['runtime_patch']
    require(baseline.sha(Path(patch['selector'])/'vllm'/patch['module'])==patch['patched_sha256']
            and baseline.sha(Path(patch['base'])/'vllm'/patch['module'])==patch['base_sha256'],
            'Selector/shared runtime module changed')
    for relative,expected in model['local_stats'].items():
        stat=(Path(model['destination'])/relative).stat()
        require(dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)==expected,'VLM checkpoint files changed')
    data = baseline.load_dataset(Path(plan['dataset']))
    require(data['fingerprint'] == plan['dataset_fingerprint'] and baseline.sha(Path(plan['dataset'])/'dataset.json') == plan['dataset_json_sha256'],
            'Dataset changed')
    by_id = {s['session_id']:s for s in data['samples']}
    if recovery is not None:plan['_recovery']=recovery
    return plan, [by_id[sid] for sid in plan['sessions']]


def selector_for(plan):
    selector = FocusSelector(plan['base_url'], plan['selector']['model_identity'], prompt=plan['selector']['prompt'])
    require(selector.identity == plan['selector_identity'], 'Selector configuration changed')
    return selector


class FocusBackend:
    def __init__(self, lance, selector, root, alpha, recompute_noop=False):
        self.lance, self.selector, self.root = lance, selector, root
        self.alpha, self.recompute_noop = alpha, recompute_noop
        recovery_path=root.parent/'recovery.json'
        self.recovery_identity=baseline.read(recovery_path)['identity'] if recovery_path.exists() else None

    def edit(self, sid, images, instructions, **kwargs):
        t = len(instructions)
        started_unix=time.time()
        focus_directory=self.root/sid/'focus'/str(t)
        reused=(focus_directory/'response.json').exists()
        start=time.perf_counter()
        selected = self.selector.select(sid, images, instructions, focus_directory)
        selection_seconds=time.perf_counter()-start
        start = time.perf_counter()
        result, diagnostics = self.lance.edit(sid, images, instructions, **kwargs,
            intervention=dict(focus=selected['focus'], alpha=self.alpha, recompute_noop=self.recompute_noop,query_chunk=QUERY_CHUNK))
        diagnostics['focus_selection'] = selected
        diagnostics['lance_wall_seconds'] = time.perf_counter()-start
        diagnostics['focus_client_wall_seconds']=selection_seconds
        diagnostics['focus_response_reused']=reused
        diagnostics['focus_round_started_unix']=started_unix
        diagnostics['focus_round_completed_unix']=time.time()
        if self.recovery_identity:diagnostics['execution_recovery']=self.recovery_identity
        return result, diagnostics


def validate_session(root, item, plan, complete=True):
    directory = root/item['session_id']
    spec = baseline.read(directory/'session.json')
    fingerprint = digest([item['session_id'], item['instructions'], item['source_hash'], SETTINGS.identity(), plan['fingerprint']])
    require(spec['fingerprint'] == fingerprint and spec['instructions'] == item['instructions']
            and spec['source_hash'] == item['source_hash'], 'Session changed')
    with Image.open(directory/'turn_0_input.png') as image:
        require(image_hash(image) == item['source_hash'], 'Initial image changed')
    hashes, rows, missing = [item['source_hash']], [], False
    expected_files = {'turn_0_input.png'} | {f'turn_{t}.{ext}' for t in range(1, len(item['instructions'])+1) for ext in ('png','json')}
    require(not ({p.name for p in directory.glob('turn_*')}-expected_files), 'Orphan turn artifact')
    selector = selector_for(plan)
    for t, instruction in enumerate(item['instructions'], 1):
        png, meta_path = directory/f'turn_{t}.png', directory/f'turn_{t}.json'
        require(png.exists() == meta_path.exists(), 'Incomplete output pair')
        if not png.exists():
            require(not complete, f'Missing turn {item["session_id"]}/{t}')
            missing = True
            continue
        require(not missing, 'Gap in generated history')
        meta = baseline.read(meta_path)
        with Image.open(png) as image:
            require(image.size == bucket_size(*item['source_size'], SETTINGS.resolution), 'Output bucket changed')
            output_hash = image_hash(image)
        require(meta['session_fingerprint'] == fingerprint and meta['turn'] == t and meta['instruction'] == instruction
                and meta['input_hashes'] == hashes and meta['output_hash'] == output_hash, 'History/output identity mismatch')
        backend = meta['backend']
        recovery=plan.get('_recovery')
        if recovery:
            relative=str(meta_path.relative_to(root.parent))
            if relative in recovery['legacy_output_metadata']:
                require(baseline.sha(meta_path)==recovery['legacy_output_metadata'][relative],'Legacy output metadata changed')
            else:require(backend.get('execution_recovery')==recovery['identity'],'Missing recovery provenance')
        require(backend['seed'] == derive_seed(42,item['session_id'],'noise',t) and backend['image_hashes'] == hashes,
                'Seed or model input images changed')
        require(backend['quality_protocol'] == baseline.VERSION and backend['system_prompt_sha256'] == baseline.SYSTEM_SHA256
                and backend['system_segments'] == list(baseline.strings(t,item['numbered_images'])), 'Quality/system protocol changed')
        expected_segments = baseline.segments(item['instructions'][:t],item['numbered_images'])
        for name, positive in [('positive_trace',True),('negative_trace',False)]:
            trace = backend[name]
            require([(r['role'],r['turn'],r['text']) for r in trace if r['kind']=='text'] ==
                    [(r.role,r.turn,r.text) for r in expected_segments if r.kind=='text' and (positive or r.role!='current')],
                    'Actual text order differs from original full history')
            for kind in ('vit','vae'):
                require([r['image_index'] for r in trace if r['kind']==kind] == list(range(t)), 'Incomplete image history')
        selected = baseline.read(directory/'focus'/str(t)/'focus.json')
        raw = baseline.read(directory/'focus'/str(t)/'response.json')
        request = dict(selector=selector.identity,session_id=item['session_id'],instructions=item['instructions'][:t],
                       image_hashes=hashes,seed=derive_seed(42,item['session_id'],'focus',t))
        require(raw['request']==request and raw['fingerprint']==digest(request)==selected['fingerprint'], 'VLM input history changed')
        answer = raw['response']['choices'][0]
        require(answer['finish_reason']=='stop', 'Incomplete saved VLM response')
        parsed,repair=decode_focus_json(answer['message']['content'])
        require(selected['focus'] == resolve_focus(parsed,item['instructions'][:t]), 'VLM focus changed')
        if repair is not None:
            repair['raw_response_sha256']=baseline.sha(directory/'focus'/str(t)/'response.json')
            require(baseline.read(directory/'focus'/str(t)/'response-format-repair.json')==repair,'Completion provenance changed')
        require(selected == backend['focus_selection'] and selected['selector_identity']==selector.identity
                and selected['focus_sha256']==digest(selected['focus']), 'Focus metadata changed')
        keys, counts, mapping = focus_keys(backend['positive_trace'],selected['focus'])
        evidence = backend['intervention']
        require(evidence['config']['alpha']==plan['alpha'] and evidence['config']['recompute_noop']==plan['recompute_noop']
                and evidence['config']['query_chunk']==plan['query_chunk']
                and evidence['config']['focus']==selected['focus'] and evidence['branch']=='positive'
                and evidence['status']=='passed' and evidence['unselected_output_exact'], 'Wrong intervention condition')
        require(evidence['key_positions']==keys.tolist() and evidence['object_token_counts']==counts
                and evidence['focus_mapping']==mapping, 'Actual selected KV positions changed')
        require(evidence['selected_positions']==SETTINGS.steps*36, 'Incomplete step/layer intervention coverage')
        require(backend['prefill_identity_audit']['layers']==list(range(36)), 'Missing all-layer prefill identity audit')
        hashes.append(output_hash)
        rows.append(meta)
    return rows


def validate(args):
    plan, items = checked_plan(args.output)
    root = args.output/'results'
    rows = [row for item in items for row in validate_session(root,item,plan,complete=not args.partial)]
    actual = {str(p.parent.relative_to(root)) for p in root.rglob('session.json')}
    require(actual == set(plan['sessions']), 'Missing/extra sessions')
    if not args.partial:
        require(len(rows)==plan['turns'], 'Wrong total output coverage')
    receipt = dict(status='passed',complete=not args.partial,turns=len(rows),alpha=plan['alpha'],
                   fingerprint=plan['fingerprint'],no_gt_history=True)
    write_json(args.output/('partial-validation.json' if args.partial else 'validation.json'),receipt)
    print(json.dumps(receipt))


def execute_sessions(args,items,plan,root,backend):
    """Quarantine a bad selection/session without losing independent work."""
    failures=[]
    def record(item,error,phase):
        row=dict(session=item['session_id'],error_type=type(error).__name__,message=str(error),phase=phase,time=time.time())
        failures.append(row)
        write_json(args.output/'session-errors'/item['session_id']/f'{time.time_ns()}.json',row)
        write_json(args.output/'pending-sessions.json',dict(sessions=failures,rerun_original_vlm_response=False))
        print(json.dumps(dict(state='session_quarantined',**row)),flush=True)
    for item in items:
        directory=root/item['session_id']
        if directory.exists():
            require(args.resume,'Existing outputs require --resume')
            try:validate_session(root,item,plan,complete=False)
            except (ValueError,OSError) as error:
                record(item,error,'existing_session_validation');continue
        write_json(args.output/'status.json',dict(state='running',session=item['session_id'],pid=os.getpid(),
                   hostname=socket.gethostname(),pending_sessions=len(failures)))
        sample=Sample(item['dataset'],item['id'],Path(plan['dataset'])/item['source_image'],tuple(item['instructions']))
        try:
            run_session(sample,root,SETTINGS,backend,run_id=plan['fingerprint'],resume=args.resume,max_turns=args.max_turns)
        except ValueError as error:
            record(item,error,'selector' if isinstance(error,FocusSelectionError) else 'session');continue
        print(json.dumps(dict(state='session_done',session=item['session_id'])),flush=True)
    write_json(args.output/'pending-sessions.json',dict(sessions=failures,rerun_original_vlm_response=False))
    return failures


def run(args):
    plan, items = checked_plan(args.output)
    require(args.device=='cuda:0' and args.shard_id==0 and args.num_shards==1 and args.worker_id=='quality-focus', 'Serial worker only')
    require(os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-') and ',' not in os.environ['CUDA_VISIBLE_DEVICES'], 'Bind Lance to one GPU UUID')
    require(args.run_id==plan['run_id'] and socket.gethostname()==plan['execution']['hostname']
            and os.environ['CUDA_VISIBLE_DEVICES']==plan['execution']['gpu_uuid'],'Run/host/GPU identity mismatch')
    root = args.output/'results'
    if root.exists():
        require({str(p.parent.relative_to(root)) for p in root.rglob('session.json')} <= set(plan['sessions']),
                'Unexpected session output')
    start = time.perf_counter()
    started_unix=time.time()
    lance = OmniBackend(Path(plan['model']),SETTINGS,audit=True,pipeline_class='lance_mice.focus_pipeline.FocusQualityPipeline')
    load_seconds = time.perf_counter()-start
    backend = FocusBackend(lance,selector_for(plan),root,plan['alpha'],plan['recompute_noop'])
    try:
        failures=execute_sessions(args,items,plan,root,backend)
    except Exception as exc:
        write_json(args.output/'status.json',dict(state='failed',error_type=type(exc).__name__,message=str(exc)))
        raise
    finally:
        lance.close()
    write_json(args.output/f'worker-{time.time_ns()}.json',dict(model_load_seconds=load_seconds,
               seconds=time.perf_counter()-start,started_unix=started_unix,completed_unix=time.time(),
               generated_turns=lance.generated_turns))
    write_json(args.output/'status.json',dict(state='partial' if failures else 'exited',
               pending_sessions=[x['session'] for x in failures],formal_autostart=False))


def prompt_dev(args):
    """Tune on original images and first instructions, never generated histories."""
    data = baseline.load_dataset(args.dataset)
    by_id = {s['session_id']:s for s in data['samples']}
    cases = [(sid,1) for sid in PROMPT_DEV_FIRST_TURN]
    receipt = baseline.read(args.model_receipt)
    selector = FocusSelector(args.base_url,selector_model_identity(receipt,baseline.read(args.model_receipt.with_name('sm80-patch.json'))))
    frozen = dict(protocol='original-first-turn-v1',cases=cases,selector_identity=selector.identity,
                  dataset_fingerprint=data['fingerprint'],generated_history=False)
    manifest = args.output/'development.json'
    if manifest.exists():
        require(baseline.read(manifest)==json.loads(json.dumps(frozen)), 'Development cases/prompt changed; use new directory')
    else:
        require(not args.output.exists(), 'Fresh development directory required')
        write_json(manifest,frozen)
    rows = []
    for sid,t in cases:
        item = by_id[sid]
        paths = [Path(args.dataset)/item['source_image']]
        images = []
        for p in paths:
            with Image.open(p) as im:
                images.append(im.convert('RGB'))
        selected = selector.select(sid,images,item['instructions'][:t],args.output/sid/str(t))
        # Review overlays are durable experiment evidence, retained on server.
        review = args.output/sid/str(t)/'review'
        review.mkdir(exist_ok=True)
        for image_selection in selected['focus']['images']:
            image = images[int(image_selection['image_id'][1:])].copy()
            draw = ImageDraw.Draw(image)
            for box in image_selection['boxes']:
                draw.rectangle([box[0]*image.width/1000,box[1]*image.height/1000,
                                box[2]*image.width/1000,box[3]*image.height/1000],outline='red',width=max(2,image.width//250))
            image.save(review/(image_selection['image_id']+'.png'))
        rows.append(dict(session=sid,turn=t,**selected))
        print(json.dumps(dict(state='selected',session=sid,turn=t,seconds=selected['seconds'])),flush=True)
    write_json(args.output/'summary.json',dict(cases=len(rows),rows=rows))


def summarize(args):
    import statistics
    plan, items = checked_plan(args.output)
    rows = [row for item in items for row in validate_session(args.output/'results',item,plan)]
    times = [r['wall_seconds'] for r in rows]
    summary = dict(alpha=plan['alpha'],turns=len(rows),total_turn_seconds=sum(times),median_turn_seconds=statistics.median(times),
                   max_turn_seconds=max(times),vlm_seconds=sum(r['backend']['focus_client_wall_seconds'] for r in rows),
                   vlm_original_http_seconds=sum(r['backend']['focus_selection']['seconds'] for r in rows),
                   lance_seconds=sum(r['backend']['lance_wall_seconds'] for r in rows),
                   peak_lance_allocated_bytes=max(r['backend']['peak_memory_bytes'] for r in rows),
                   rows=[dict(session=r['backend']['session_id'],turn=r['turn'],wall_seconds=r['wall_seconds'],
                              vlm_seconds=r['backend']['focus_client_wall_seconds'],lance_seconds=r['backend']['lance_wall_seconds'],
                              stages=r['backend']['seconds'],intervention=r['backend']['intervention']['summary']) for r in rows])
    write_json(args.output/'summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    for command in ('prepare','run','validate','prompt-dev','summarize'):
        s = sub.add_parser(command)
        s.add_argument('--output',type=Path,required=True)
        if command in ('prepare','prompt-dev'):
            s.add_argument('--dataset',type=Path,default=baseline.DATASET)
            s.add_argument('--model-receipt',type=Path,required=True)
            s.add_argument('--base-url',default='http://127.0.0.1:38372/v1')
        if command=='prepare':
            s.add_argument('--model',type=Path,default=baseline.ROOT/'model/Lance')
            s.add_argument('--selection',choices=('pilot','all'),default='pilot')
            s.add_argument('--alpha',type=float,choices=(1.,5.,10.),required=True)
            s.add_argument('--recompute-noop',action='store_true')
            s.add_argument('--run-id',required=True)
            s.add_argument('--gpu-uuid',required=True)
        if command=='run':
            s.add_argument('--run-id',required=True)
            s.add_argument('--resume',action='store_true')
            s.add_argument('--max-turns',type=int,default=10)
            s.add_argument('--device',default='cuda:0')
            s.add_argument('--worker-id',default='quality-focus')
            s.add_argument('--shard-id',type=int,default=0)
            s.add_argument('--num-shards',type=int,default=1)
        if command=='validate':
            s.add_argument('--partial',action='store_true')
    args = p.parse_args()
    if getattr(args,'recompute_noop',False):
        require(args.alpha==1,'Recompute control requires alpha=1')
    if args.command=='run':
        require(1<=args.max_turns<=10,'max-turns must be 1..10')
    if args.command=='prepare':
        require(args.gpu_uuid.startswith('GPU-') and ',' not in args.gpu_uuid,'One GPU UUID required')
    if args.command=='run':
        with (args.output/'worker.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args)
    else:
        {'prepare':prepare,'validate':validate,'prompt-dev':prompt_dev,'summarize':summarize}[args.command](args)


if __name__=='__main__':
    main()
