#!/usr/bin/env python3
"""Latest-image-only controls with original or explicit-object instructions."""
from __future__ import annotations
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from lance_mice.custom10 import read, sha, settings, SYSTEM_PROMPT, SYSTEM_SHA256, system_segments
from lance_mice.protocol import derive_seed, digest, history_segments

INSTRUCTIONS = {
    3: ['把左边女士的工装改成深蓝色，款式不变。', '给左边女士戴上一副黑框眼镜。',
        '给左边女士戴上一顶灰色棒球帽。'],
    4: ['把右边女士的上衣改成白色，款式不变。', '在右边女士的脖子上系一条浅蓝色丝巾。',
        '给右边女士戴上一顶草帽，帽檐不要挡住脸。'],
}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + '.part')
    staged.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    staged.replace(path)


def identity():
    paths = list((PROJECT / 'src/lance_mice').glob('*.py'))
    paths += [Path(__file__), PROJECT / 'web/custom10-single-review.html',
              PROJECT / 'scripts/run_custom10_single_worker.sh']
    return {str(p.relative_to(PROJECT)): sha(p) for p in sorted(paths)}


def prepare(args):
    from lance_mice.runner import model_identity
    from lance_mice.images import image_hash
    from PIL import Image
    if args.output.exists():
        raise FileExistsError(args.output)
    baseline = read(args.baseline / 'plan.json')
    assert read(args.baseline / 'validation.json')['status'] == 'passed'
    assert baseline['system']['text'] == SYSTEM_PROMPT
    assert digest(baseline['protocols']['bare']) == digest(settings('bare').identity())
    assert model_identity(Path(baseline['model'])) == baseline['model_files']
    samples = []
    guard = {}
    selected = args.samples or [3, 4]
    assert len(selected) == len(set(selected)) and all(1 <= sid <= 10 for sid in selected)
    assert args.instruction_mode == 'original' or all(sid in INSTRUCTIONS for sid in selected)
    for sid in selected:
        original = next(x for x in baseline['dataset']['samples'] if x['id'] == sid)
        instructions = list(original['instructions'] if args.instruction_mode == 'original' else INSTRUCTIONS[sid])
        source = Path(baseline['dataset']['root']) / original['source_image']
        with Image.open(source) as im:
            assert image_hash(im) == original['source_hash']
        seeds = []
        for mode in ('bare', 'chat'):
            directory = args.baseline / mode / 'custom10' / str(sid)
            for path in sorted(directory.iterdir()):
                if path.is_file():
                    guard[str(path)] = sha(path)
        for turn in range(1, len(instructions) + 1):
            seed = derive_seed(42, f'custom10/{sid}', 'noise', turn)
            assert read(args.baseline / 'bare/custom10' / str(sid) / f'turn_{turn}.json')['backend']['seed'] == seed
            seeds.append(seed)
        samples.append(dict(id=sid, title=original['title'], instructions=instructions,
                            reference_instructions=original['instructions'], source=str(source),
                            source_file_sha256=sha(source), source_pixel_hash=original['source_hash'],
                            noise_seeds=seeds, turn_titles=original['turn_titles']))
    dataset = dict(schema='custom10-single-chain-v2', samples=samples,
                   instruction_mode=args.instruction_mode,
                   input_rule='One previous saved PNG and one current instruction; no other history')
    plan = dict(dataset=dataset, baseline=str(args.baseline), runtime=identity(),
                system=baseline['system'], model=baseline['model'], model_files=baseline['model_files'],
                settings=settings('bare').identity(), reference_files=guard,
                sampling='One first output per turn. Same target-noise and source-image ordinal RNG as reference.',
                interpretation=('Original instructions unchanged; only the latest generated image and current instruction are visible.'
                    if args.instruction_mode == 'original' else
                    'Both history availability and explicit-object wording change together; visual diagnostic, not an isolated causal test.'))
    plan['fingerprint'] = digest(plan)
    args.output.mkdir(parents=True)
    write(args.output / 'dataset.json', dataset)
    write(args.output / 'plan.json', plan)
    print(json.dumps(dict(state='prepared', samples=len(samples), images=sum(len(x['instructions']) for x in samples), fingerprint=plan['fingerprint'])))


def checked(output):
    plan = read(output / 'plan.json')
    assert digest({k:v for k,v in plan.items() if k!='fingerprint'}) == plan['fingerprint']
    assert plan['runtime'] == identity(), 'Runtime changed'
    assert read(output / 'dataset.json') == plan['dataset']
    assert plan['system']['text'] == SYSTEM_PROMPT
    for item in plan['dataset']['samples']:
        assert sha(item['source']) == item['source_file_sha256']
    for path, expected in plan['reference_files'].items():
        assert sha(path) == expected, f'Reference changed: {path}'
    return plan


def verify_turn(plan, item, turn, path, previous):
    from PIL import Image
    from lance_mice.images import image_hash
    meta = read(path / f'turn_{turn}.json')
    with Image.open(previous) as im:
        expected_input = image_hash(im)
    with Image.open(path / f'turn_{turn}.png') as im:
        assert im.size == (768,768)
        assert image_hash(im) == meta['output_hash']
    b = meta['backend']
    assert meta['experiment'] == plan['fingerprint']
    assert meta['instruction'] == item['instructions'][turn-1]
    assert meta['input_path'] == str(previous)
    assert meta['input_hashes'] == b['image_hashes'] == [expected_input]
    assert b['seed'] == item['noise_seeds'][turn-1]
    assert b['system_prompt_sha256'] == SYSTEM_SHA256
    assert tuple(b['system_segments']) == system_segments()
    assert b['input_image_count'] == b['input_instruction_count'] == 1
    assert b['single_edit_turn'] == turn and b['source_image_turn'] == turn-1
    assert b['context_reset'] and b['prefix_segments_reused'] == 0
    for name, positive in [('positive_trace',True),('negative_trace',False)]:
        trace = b[name]
        for kind in ('vit','vae'):
            selected = [x for x in trace if x['kind']==kind]
            assert len(selected)==1 and selected[0]['image_index']==0
            assert selected[0]['source_image_turn']==turn-1
        expected = [(x.role,x.turn,x.text) for x in history_segments([meta['instruction']])
                    if x.kind=='text' and (positive or x.role!='current')]
        assert [(x['role'],x['turn'],x['text']) for x in trace if x['kind']=='text'] == expected
    return meta


def run(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    plan = checked(args.output)
    from PIL import Image
    from lance_mice.backend import OmniBackend, history_payload, find_history_metadata
    from lance_mice.images import image_hash
    from lance_mice.runner import model_identity
    assert model_identity(Path(plan['model'])) == plan['model_files']
    status = dict(state='starting',gpu=args.gpu,pid=os.getpid(),completed_images=0)
    with (args.output / 'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        backend = None
        try:
            write(args.output / 'status.json', status)
            backend = OmniBackend(Path(plan['model']),settings('bare'),audit=True,
                pipeline_class='lance_mice.custom10_single_pipeline.Custom10SinglePipeline')
            for item in plan['dataset']['samples']:
                path = args.output / 'single' / str(item['id'])
                path.mkdir(parents=True,exist_ok=True)
                previous = Path(item['source'])
                for turn,instruction in enumerate(item['instructions'],1):
                    png,meta_path = path/f'turn_{turn}.png',path/f'turn_{turn}.json'
                    assert png.exists()==meta_path.exists(), 'Incomplete artifact pair; inspect before continuing'
                    if png.exists():
                        if not args.resume: raise FileExistsError(png)
                        verify_turn(plan,item,turn,path,previous)
                    else:
                        status.update(state='running',sample=item['id'],turn=turn)
                        write(args.output/'status.json',status)
                        with Image.open(previous) as im: image=im.convert('RGB')
                        payload=history_payload(f'custom10/{item["id"]}',[image],[instruction],settings('bare'),audit=True,end_session=True)
                        payload['extra_args']['lance_history']['single_edit_turn']=turn
                        params=copy.deepcopy(backend.engine.default_sampling_params_list)
                        params[0].num_inference_steps=30
                        params[0].seed=item['noise_seeds'][turn-1]
                        start=time.perf_counter()
                        outputs=list(backend.engine.generate(payload,sampling_params_list=params,use_tqdm=False))
                        assert len(outputs)==1 and len(outputs[0].images)==1
                        result=outputs[0].images[0].convert('RGB')
                        staged=png.with_suffix('.png.part');result.save(staged,format='PNG');staged.replace(png)
                        write(meta_path,dict(experiment=plan['fingerprint'],sample=item['id'],turn=turn,
                            instruction=instruction,input_path=str(previous),input_hashes=[image_hash(image)],
                            output_hash=image_hash(result),file_sha256=sha(png),wall_seconds=time.perf_counter()-start,
                            backend=find_history_metadata(outputs[0])))
                        verify_turn(plan,item,turn,path,previous)
                    previous=png
                    status['completed_images']+=1
                    write(args.output/'status.json',status)
                    print(f'COMPLETE sample={item["id"]} turn={turn}',flush=True)
            status.update(state='completed',sample=None,turn=None)
        except BaseException as exc:
            status.update(state='failed',error=repr(exc));raise
        finally:
            if backend is not None: backend.close()
            write(args.output/'status.json',{**status,'finished_at':time.time()})
    validate(args)


def validate(args):
    plan=checked(args.output)
    images=0
    first_turn_matches=[]
    for item in plan['dataset']['samples']:
        previous=Path(item['source']);path=args.output/'single'/str(item['id'])
        for turn in range(1,len(item['instructions'])+1):
            verify_turn(plan,item,turn,path,previous)
            previous=path/f'turn_{turn}.png'
            images+=1
        if plan['dataset'].get('instruction_mode') == 'original':
            from PIL import Image, ImageChops
            baseline=Path(plan['baseline'])/'bare/custom10'/str(item['id'])/'turn_1.png'
            with Image.open(path/'turn_1.png') as a, Image.open(baseline) as b:
                assert ImageChops.difference(a.convert('RGB'),b.convert('RGB')).getbbox() is None
            first_turn_matches.append(item['id'])
    receipt=dict(status='passed',images=images,isolated_single_image_requests=images,paired_target_noise_seeds=images,
                 first_turn_pixel_matches=first_turn_matches,
                 unchanged_reference_files=len(plan['reference_files']),time=time.time())
    write(args.output/'validation.json',receipt);print(json.dumps(receipt),flush=True)


def serve(args):
    plan=checked(args.output);images={};samples=[]
    for item in plan['dataset']['samples']:
        sid=item['id'];source=f'/image/{sid}/source';images[source]=Path(item['source'])
        variants={}
        for mode in ('bare','chat','single'):
            variants[mode]=[source]
            for turn in range(1,len(item['instructions'])+1):
                route=f'/image/{sid}/{mode}/{turn}'
                images[route]=(args.output/'single'/str(sid)/f'turn_{turn}.png' if mode=='single' else
                               Path(plan['baseline'])/mode/'custom10'/str(sid)/f'turn_{turn}.png')
                variants[mode].append(route)
        samples.append({**item,'variants':variants})
    page=(PROJECT/'web/custom10-single-review.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self): self.respond(False)
        def do_HEAD(self): self.respond(True)
        def respond(self,head):
            route=urlsplit(self.path).path
            if route=='/': body,mime=page,'text/html; charset=utf-8'
            elif route=='/api/catalog':
                body=json.dumps(dict(samples=samples,status=read(args.output/'status.json') if (args.output/'status.json').exists() else {},
                    validation=read(args.output/'validation.json') if (args.output/'validation.json').exists() else None),ensure_ascii=False).encode();mime='application/json'
            elif route in images and images[route].is_file(): body,mime=images[route].read_bytes(),'image/png'
            else: self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store');self.end_headers()
            if not head:
                try: self.wfile.write(body)
                except (BrokenPipeError,ConnectionResetError): pass
    for port in range(args.port,args.port+20):
        try: server=ThreadingHTTPServer(('127.0.0.1',port),Handler);break
        except OSError as exc:
            if exc.errno!=98: raise
    else: raise RuntimeError('No free port')
    write(args.output/'viewer.json',dict(port=port,pid=os.getpid(),host='127.0.0.1'))
    server.serve_forever()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','run','validate','serve'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--baseline',type=Path,default=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal/outputs/custom10_revised_20261025_v1'))
    p.add_argument('--gpu',default='0');p.add_argument('--resume',action='store_true');p.add_argument('--port',type=int,default=8788)
    p.add_argument('--samples',type=int,nargs='+',help='Sample IDs; defaults to 3 and 4')
    p.add_argument('--instruction-mode',choices=['explicit','original'],default='explicit')
    args=p.parse_args();globals()[args.command](args)

if __name__=='__main__': main()
