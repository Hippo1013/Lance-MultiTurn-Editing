#!/usr/bin/env python3
"""Prepare a frozen 4004-item plan, mirror fixed inputs, or run one persistent GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import sys
import time
import urllib.request

from lance_mice.global_intervention import (BATCH, FILES, Queue, read, result_dir, sha, task_key,
                                           validate_metadata, validate_result, verify_inputs, write, runtime_identity)


def environment():
    names=['torch','numpy','Pillow','vllm','vllm-omni','transformers','flash-attn','safetensors']
    versions={}
    for name in names:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    return dict(python=sys.version,executable=sys.executable,hostname=socket.gethostname(),versions=versions,platform=platform.platform())


def prepare(args):
    from lance_mice.images import image_hash
    from lance_mice.protocol import derive_seed
    from PIL import Image
    runtime=Path(__file__).resolve().parents[1]
    config=read(runtime/'configs/interventions'/f'{BATCH}.json')
    root=args.root; root.mkdir(parents=True,exist_ok=False)
    baseline=args.repo/config['native_baseline']
    folders=sorted(baseline.glob('*/session.json'),key=lambda p:int(p.parent.name))
    assert len(folders)==572
    entries={}
    for file in folders:
        folder=file.parent; session=read(file); source=read(folder/'turn_3.json')
        settings=dict(session['settings']['settings']); settings['attention_format']='target-token-region-stats-v2'
        assert settings==config['settings'], (folder,settings)
        assert len(session['instructions'])==3
        entry=dict(id=folder.name,folder=str(folder),session_id=session['session_id'],instructions=session['instructions'],
                   files={name:sha(folder/name) for name in FILES}, input_hashes=source['input_hashes'],
                   native_output_hash=source['output_hash'],seed=source['backend']['seed'])
        verify_inputs(folder,entry); entries[folder.name]=entry
    write(root/'baseline_manifest.json',dict(source=str(baseline),sessions=entries))
    runtime_files={str(p.relative_to(runtime)):sha(p) for p in sorted(runtime.rglob('*'))
                   if p.is_file() and p.suffix in ('.py','.json','.md','.toml') and '__pycache__' not in p.parts}
    write(root/'runtime_manifest.json',dict(runtime=str(runtime),files=runtime_files,environment=environment(),
          code_identity=read(runtime/'deployment_identity.json')))
    tasks=[dict(id=sid,condition=condition,key=task_key(sid,condition)) for sid in entries for condition in config['conditions']]
    plan=dict(batch=BATCH,created=time.time(),config=config,sessions=entries,tasks=tasks,
              runtime_manifest_sha256=sha(root/'runtime_manifest.json'),baseline_manifest_sha256=sha(root/'baseline_manifest.json'),
              cache_reuse=False,cache_policy='Use accepted end_session=True path until independent pixel AND cache-identity reuse gate passes; no optimized path authorized by unchecked output.')
    write(root/'plan.json',plan)
    pilot=args.repo/'outputs/intervention_pilot/20261019_v1'
    final=read(pilot/'final_receipt.json'); assert final['status']=='passed'
    assert sha(pilot/'validation.json')==final['validation_sha256']
    oldplan=read(pilot/'plan.json'); oldmanifest=read(pilot/'runtime_manifest.json')
    # All numerical and semantic modules must be byte-identical to accepted pilot.
    checked={}
    for rel,expected in oldmanifest.items():
        if rel.startswith('src/'):
            assert sha(runtime/rel)==expected, rel
            checked[rel]=expected
    reused={}
    for selected in oldplan['sessions']:
        sid=Path(selected['folder']).name
        assert sid in config['reuse_sessions']
        for path,expected in selected['files'].items():assert sha(Path(path))==expected
        for condition,objects in config['conditions'].items():
            name=condition[:-3]; src=pilot/f"shard{selected['shard']}"/name
            receipt=read(src/'receipt.json'); request=read(src/'request.json')
            assert request['intervention']==dict(objects=objects,alpha=2)
            entry=entries[sid]
            assert request['input_hashes']==entry['input_hashes'] and request['session_id']==entry['session_id']
            assert request['settings']==config['settings']
            assert request['original_output_hash']==entry['native_output_hash']
            validate_metadata(receipt['backend'],entry,objects)
            with Image.open(src/'output.png') as image:
                image.load(); assert image_hash(image.convert('RGB'))==receipt['output_hash']
            task=dict(id=sid,condition=condition,key=task_key(sid,condition))
            dest=result_dir(root,'a800_0',task); dest.mkdir(parents=True,exist_ok=False)
            shutil.copyfile(src/'output.png',dest/'turn_3.png')
            origin=dict(kind='pilot_reuse',host='a800_0',path=str(src),png_sha256=sha(src/'output.png'),
                        receipt_sha256=sha(src/'receipt.json'),request_sha256=sha(src/'request.json'),
                        validation_sha256=sha(pilot/'validation.json'),final_receipt_sha256=sha(pilot/'final_receipt.json'))
            write(dest/'turn_3.json',dict(key=task['key'],condition=condition,settings=config['settings'],instructions=entry['instructions'],
                  baseline_files=entry['files'],plan_sha256=sha(root/'plan.json'),backend=receipt['backend'],
                  output_hash=receipt['output_hash'],png_sha256=sha(dest/'turn_3.png'),seconds=receipt['seconds'],origin=origin))
            row=validate_result(dest,task,entry,objects,sha(root/'plan.json')); reused[task['key']]=row
    assert len(reused)==14
    write(root/'reuse_manifest.json',dict(status='passed',count=14,items=reused,pilot_source_modules=checked))
    Queue(root/'scheduler/queue.sqlite').initialize(plan,reused)
    write(root/'scheduler/prepared.json',dict(status='passed',tasks=4004,reused=14,pending=3990,time=time.time()))
    print(json.dumps(dict(status='prepared',tasks=4004,reused=14,pending=3990)),flush=True)


class Client:
    def __init__(self,url,token):self.url=url.rstrip('/'); self.token=token
    def request(self,path,data=None,raw=False,method=None,headers=None):
        body=data if raw else (json.dumps(data).encode() if data is not None else None)
        req=urllib.request.Request(self.url+path,data=body,headers={'Authorization':'Bearer '+self.token,**(headers or {})},method=method)
        with urllib.request.urlopen(req,timeout=120) as response:
            content=response.read()
        return content if raw else json.loads(content)
    def retry(self,*args,**kwargs):
        # Transport retries never invoke generation or release a live task.
        delay=1
        while True:
            try:return self.request(*args,**kwargs)
            except (OSError,TimeoutError) as error:
                if isinstance(error,urllib.error.HTTPError) and 400<=error.code<500:raise
                print(json.dumps(dict(event='transport_wait',error=str(error))),flush=True)
                time.sleep(delay); delay=min(30,delay*2)


def client(args):
    return Client(args.url,Path(args.token_file).read_text().strip())


def mirror(args):
    c=client(args); root=args.root; root.mkdir(parents=True,exist_ok=True)
    for name in ['plan.json','baseline_manifest.json','runtime_manifest.json','reuse_manifest.json']:
        data=c.request('/artifact/'+name,raw=True)
        target=root/name
        if target.exists():assert target.read_bytes()==data
        else:target.write_bytes(data)
    plan=read(root/'plan.json'); dest=root/'inputs/edival'
    def copy_one(item):
        sid,name,expected=item; path=dest/sid/name; path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():assert sha(path)==expected; return
        data=c.request('/input/'+sid+'/'+name,raw=True)
        assert __import__('hashlib').sha256(data).hexdigest()==expected
        with path.open('xb') as f:f.write(data)
    items=[(sid,name,h) for sid,entry in plan['sessions'].items() for name,h in entry['files'].items()]
    with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(copy_one,items))
    for sid,entry in plan['sessions'].items():verify_inputs(dest/sid,entry)
    runtime=Path(__file__).resolve().parents[1]
    manifest=read(root/'runtime_manifest.json')
    for rel,expected in manifest['files'].items():assert sha(runtime/rel)==expected,rel
    write(root/'hosts/a800_1/validation/input_mirror.json',dict(status='passed',sessions=572,files=len(items),plan_sha256=sha(root/'plan.json'),
          environment=environment(),time=time.time()))
    print(json.dumps(dict(status='mirrored',sessions=572,files=len(items))),flush=True)


def worker(args):
    from PIL import Image
    from lance_mice.backend import OmniBackend
    from lance_mice.settings import Settings
    from lance_mice.images import image_hash
    import torch
    c=client(args); root=args.root; plan=read(root/'plan.json'); config=plan['config']; owner=f'{args.host}/gpu{args.gpu}'+(f'/slot{args.slot}' if args.slot is not None else '')
    runtime=Path(__file__).resolve().parents[1]
    runtime_hash=runtime_identity(root,runtime)
    recovery_path=root/'scheduler/recovery_20261019_r2.json'
    recovery=read(recovery_path) if recovery_path.exists() else dict(retry_keys=[])
    assert c.request('/artifact/plan.json',raw=True)==(root/'plan.json').read_bytes()
    backend=None; task=None; completed=0; prior=None; session_cache={}; load_start=time.time()
    progress=root/'hosts'/args.host/'progress'/(f'gpu{args.gpu}_slot{args.slot}.json' if args.slot is not None else f'gpu{args.gpu}.json')
    def update(state,**kw):
        write(progress,dict(state=state,pid=os.getpid(),host=socket.gethostname(),owner=owner,completed=completed,
                            time=time.time(),task=task,**kw),replace=True)
    try:
        update('loading')
        backend=OmniBackend(Path('/home/chs/model/Lance'),Settings(**{**config['settings'],'cfg_interval':tuple(config['settings']['cfg_interval'])}),
                            audit=True,pipeline_class='lance_mice.semantic_pipeline.SemanticLancePipeline')
        load_seconds=time.time()-load_start
        while True:
            task=c.retry('/claim',dict(owner=owner,previous=prior))['task']
            if task is None:break
            update('running',load_seconds=load_seconds)
            entry=plan['sessions'][task['id']]
            base=Path(entry['folder']) if args.host=='a800_0' else root/'inputs/edival'/task['id']
            if prior!=task['id'] or not session_cache:
                session,source=verify_inputs(base,entry)
                session_cache=dict(session=session,source=source,images=[Image.open(base/n).convert('RGB') for n in ['turn_0_input.png','turn_1.png','turn_2.png']])
            dest=result_dir(root,args.host,task); dest.mkdir(parents=True,exist_ok=False)
            write(dest/'request.json',dict(task=task,owner=owner,plan_sha256=sha(root/'plan.json'),time=time.time()))
            tick=time.time()
            image,meta=backend.edit(entry['session_id'],session_cache['images'],entry['instructions'],end_session=True,
                                    intervention=dict(objects=config['conditions'][task['condition']],alpha=2))
            seconds=time.time()-tick
            io_start=time.time(); image.save(dest/'turn_3.png')
            receipt=dict(key=task['key'],condition=task['condition'],settings=config['settings'],instructions=entry['instructions'],baseline_files=entry['files'],
                 plan_sha256=sha(root/'plan.json'),backend=meta,output_hash=image_hash(image),png_sha256=sha(dest/'turn_3.png'),seconds=seconds,
                 runtime_manifest_sha256=runtime_hash,load_seconds=load_seconds,created=time.time(),origin=dict(kind='first_generation',host=args.host,owner=owner,pid=os.getpid(),runtime=str(runtime),
                     technical_retry=task['key'] in recovery['retry_keys'], recovery_sha256=sha(recovery_path) if task['key'] in recovery['retry_keys'] else None))
            write(dest/'turn_3.json',receipt)
            row=validate_result(dest,task,entry,config['conditions'][task['condition']],sha(root/'plan.json'))
            if args.host=='a800_1':
                for name in ['turn_3.png','turn_3.json']:
                    c.retry('/upload/'+task['condition']+'/'+task['id']+'/'+name,(dest/name).read_bytes(),raw=True,method='POST',
                            headers={'X-Owner':owner,'X-SHA256':sha(dest/name)})
            c.retry('/commit',dict(owner=owner,key=task['key'],receipt=row))
            completed+=1; prior=task['id']; task=None
            gpu=dict(memory_allocated=torch.cuda.memory_allocated(),memory_reserved=torch.cuda.memory_reserved())
            try:gpu['utilization']=torch.cuda.utilization()
            except Exception as error:gpu['telemetry_error']=str(error)
            update('idle',load_seconds=load_seconds,generation_seconds=seconds,write_validate_commit_seconds=time.time()-io_start,gpu=gpu,
                   backend_seconds=meta['seconds'])
            print(json.dumps(dict(event='completed',owner=owner,completed=completed,key=row['key'],seconds=seconds)),flush=True)
        update('completed',load_seconds=load_seconds)
    except BaseException as error:
        update('failed',error=repr(error))
        if task is not None:
            try:c.request('/fail',dict(owner=owner,key=task['key'],error=repr(error)))
            except Exception:pass
        raise
    finally:
        if backend is not None:backend.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','mirror','worker','environment'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--repo',type=Path,default=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal'))
    parser.add_argument('--url',default='http://172.17.217.107:18879')
    parser.add_argument('--token-file',type=Path)
    parser.add_argument('--host',choices=['a800_0','a800_1'])
    parser.add_argument('--gpu',type=int,choices=[0,1])
    parser.add_argument('--slot',type=int,choices=range(4))
    args=parser.parse_args()
    if args.action=='environment':print(json.dumps(environment()))
    else:globals()[args.action](args)
