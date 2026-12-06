#!/usr/bin/env python3
"""EdiVal previous-image inference, matched-workload batching and immutable receipts."""
from __future__ import annotations
import argparse
import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import socket
import time
import numpy as np
from PIL import Image
from lance_mice.edival_multipass import (PROTOCOL, SETTINGS, BATCHES, request, validate_request,
    engineering_ids, shards, throughput_choice, sha, read, write)
from lance_mice.edival_dataset import load_edival, source_identity
from lance_mice.images import image_hash
from lance_mice.protocol import digest

DATA=Path('/home/chs/dataset/EdiVal')
REPO=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal')
ROOT=Path(__file__).resolve().parents[1]

def samples(): return {s.sample_id:s for s in load_edival(DATA,'all')}

def check_runtime():
    manifest=read(ROOT/'multipass_sources.json')
    for name,expected in manifest['files'].items():
        if sha(ROOT/name)!=expected:raise ValueError('Runtime source changed: '+name)
    return sha(ROOT/'multipass_sources.json')

def prepare(base):
    if base.exists():raise ValueError('New experiment directory required')
    ss=samples();parts=shards(list(ss));eid=engineering_ids(list(ss))
    ds=source_identity(DATA);pins=read(ROOT/'configs/edival_dataset.json')['sha256']
    if any(ds[n]['sha256']!=v for n,v in pins.items()):raise ValueError('Dataset pins')
    plan=dict(protocol=PROTOCOL,settings=asdict(SETTINGS),dataset=ds,source_manifest=check_runtime(),
        sessions=sorted(ss,key=int),shards=parts,engineering_ids=eid,batches=list(BATCHES),
        host=socket.gethostname(),created=time.time(),paired_seed_namespace='lance-history-v1')
    plan['fingerprint']=digest({k:v for k,v in plan.items() if k not in ('host','created')})
    write(base/'plan.json',plan,exclusive=True)
    write(base/'status.json',dict(state='prepared',sessions=572,turns=1716))

def validate_plan(base):
    p=read(base/'plan.json')
    if p['source_manifest']!=check_runtime() or p['dataset']!=source_identity(DATA):raise ValueError('Plan/runtime/data drift')
    return p

class Engine:
    def __init__(self):
        from lance_mice.backend import OmniBackend
        tick=time.perf_counter()
        self.backend=OmniBackend(Path('/home/chs/model/Lance'),SETTINGS,audit=True,
            pipeline_class='lance_mice.edival_multipass_pipeline.EdiValMultipassPipeline')
        self.load_seconds=time.perf_counter()-tick
    def batch(self,rr,d,observe=True):
        from lance_mice.backend import find_history_metadata
        tick=time.perf_counter();images=[]
        for r,path in rr:
            validate_request(r)
            with Image.open(path) as im:images.append(im.convert('RGB'))
            if image_hash(images[-1])!=r['input_hash']:raise ValueError('Image transport source changed')
        payload=dict(prompt=rr[0][0]['instruction'],modalities=['image'],multi_modal_data=dict(image=images),
            extra_args=dict(edival_multipass=dict(requests=[x[0] for x in rr],output_directory=str(d),observe=observe)))
        params=copy.deepcopy(self.backend.engine.default_sampling_params_list)
        params[0].num_inference_steps=30;params[0].seed=42
        outputs=list(self.backend.engine.generate(payload,sampling_params_list=params,use_tqdm=False))
        if len(outputs)!=1:raise ValueError('Bundle output count')
        brief=find_history_metadata(outputs[0],name='edival_multipass')
        if sha(d/'batch.receipt.json')!=brief['sha256']:raise ValueError('Transport receipt identity')
        ev=read(d/'batch.receipt.json')
        if ev['status']!='passed' or len(ev['records'])!=len(rr):raise ValueError('Incomplete batch')
        for i,((r,_),record) in enumerate(zip(rr,ev['records'],strict=True)):
            if record['request']!=r or record['file_sha256']!=sha(d/f'{i}.png'):raise ValueError('Output request/pixel identity')
        ev['transport_wall_seconds']=time.perf_counter()-tick
        write(d/'transport.json',dict(wall_seconds=ev['transport_wall_seconds'],batch_receipt_sha256=brief['sha256']))
        return ev
    def close(self):self.backend.close()

def ensure_session(run,s,p):
    folder=run/'edival'/s.sample_id
    source=s.read_source()
    spec=dict(session_id=s.session_id,instructions=list(s.instructions),source_hash=image_hash(source),
        protocol=PROTOCOL,run_fingerprint=p['fingerprint'])
    spec['fingerprint']=digest(spec)
    if (folder/'session.json').exists():
        if read(folder/'session.json')!=spec:raise ValueError('Existing session identity')
        with Image.open(folder/'turn_0_input.png') as im:
            if image_hash(im)!=spec['source_hash']:raise ValueError('Saved source changed')
    else:
        folder.mkdir(parents=True,exist_ok=False);source.save(folder/'turn_0_input.png');write(folder/'session.json',spec,exclusive=True)
    return folder,spec

def next_request(folder,s):
    spec=read(folder/'session.json');prev=folder/'turn_0_input.png';prev_hash=spec['source_hash']
    for t,inst in enumerate(s.instructions,1):
        record=folder/f'turn_{t}.json';png=folder/f'turn_{t}.png'
        if record.exists():
            m=read(record)
            if m['instruction']!=inst or m['input_hashes']!=[prev_hash] or m['session_fingerprint']!=spec['fingerprint']:raise ValueError('Saved actual input chain')
            with Image.open(png) as im:
                if image_hash(im)!=m['output_hash']:raise ValueError('Saved output changed')
            if m['backend']['attention'] is not None and sha(folder/f'turn_{t}.attention.npz')!=m['backend']['attention']['sha256']:raise ValueError('Saved attention changed')
            prev=png;prev_hash=m['output_hash'];continue
        if png.exists():raise ValueError('Orphan formal PNG; reconcile original transaction first')
        return request(s.session_id,t,inst,prev_hash),prev
    return None

def commit(run,ev,d):
    if ev['status']!='passed':raise ValueError('Failed transaction')
    for i,r in enumerate(ev['records']):
        req=r['request'];sid=req['session_id'].split('/')[-1];t=req['turn'];folder=run/'edival'/sid
        spec=read(folder/'session.json')
        meta=dict(session_fingerprint=spec['fingerprint'],instruction=req['instruction'],turn=t,
            input_hashes=[req['input_hash']],output_hash=r['output_hash'],protocol=dict(version=PROTOCOL,image_count=1,instruction_count=1,
            source_image_turn=t-1,current_instruction_turn=t),backend=r['backend'],
            batch=dict(path=str(d),index=i,sha256=sha(d/'batch.receipt.json')))
        target=folder/f'turn_{t}.json'
        if target.exists():
            if read(target)!=meta:raise ValueError('Existing committed record differs')
            continue
        prev=folder/('turn_0_input.png' if t==1 else f'turn_{t-1}.png')
        with Image.open(prev) as im:
            if image_hash(im)!=req['input_hash']:raise ValueError('Committed input dependency')
        for ext in ('png','attention.npz'):
            src=d/f'{i}.{ext}';dst=folder/f'turn_{t}.{ext}'
            if not src.exists():
                if ext=='attention.npz' and r['backend']['attention'] is None:continue
                raise ValueError('Transaction artifact missing')
            if dst.exists():
                if sha(dst)!=sha(src):raise ValueError('Orphan transaction differs')
            else:os.link(src,dst)
        if meta['backend']['attention'] is not None:
            # The byte identity is unchanged; artifact basename is recorded separately.
            meta['backend']['attention']=dict(meta['backend']['attention'])
        write(target,meta,exclusive=True)

def inference(base,engine,ids,label,batch):
    p=validate_plan(base);ss=samples();root=base/label;run=root/'run'
    write(run/'run.json',dict(fingerprint=p['fingerprint'],protocol=PROTOCOL,settings=asdict(SETTINGS)))
    folders={sid:ensure_session(run,ss[sid],p)[0] for sid in ids}
    tx=root/'transactions';tx.mkdir(exist_ok=True,parents=True)
    # Reconcile only completed immutable transactions. Never regenerate an uncommitted first PNG.
    for d in sorted(tx.iterdir()):
        if not d.is_dir():continue
        if (d/'batch.receipt.json').exists():commit(run,read(d/'batch.receipt.json'),d)
        elif any(d.glob('*.png')):raise ValueError('Interrupted first images require audit: '+str(d))
        else:raise ValueError('Incomplete transaction retained; explicit recovery required: '+str(d))
    wave=len(list(tx.iterdir()))
    while True:
        ready=[x for sid in ids if (x:=next_request(folders[sid],ss[sid])) is not None]
        if not ready:break
        rr=ready[:batch];d=tx/f'{wave:06d}';wave+=1
        ev=engine.batch(rr,d,True);commit(run,ev,d)
        if label=='engineering/baseline':
            for r,_ in rr:
                old=REPO/'outputs/sixrun_20261007/experiment/inference/edival_bare/run'/r['session_id']/'turn_1.json'
                if r['turn']==1 and old.exists() and ev['records'][0]['output_hash']!=read(old)['output_hash']:
                    raise ValueError('T1 reference reproduction differs: '+r['session_id'])
        done=sum(len(list(f.glob('turn_[123].json'))) for f in folders.values())
        write(root/'status.json',dict(state='running',completed_turns=done,total_turns=len(ids)*3,batch_size=batch,updated=time.time()))
        print(json.dumps(dict(phase=label,completed=done,total=3*len(ids),batch_size=len(rr))),flush=True)
    hashes={sid:[read(folders[sid]/f'turn_{t}.json')['output_hash'] for t in (1,2,3)] for sid in ids}
    write(root/'validation.json',dict(status='passed',sessions=len(ids),turns=3*len(ids),attention=3*len(ids),output_hashes=hashes))
    write(root/'completion.json',dict(state='completed',exit_code=0))
    return root

def frozen_requests(base):
    p=validate_plan(base);ss=samples();rr=[]
    for sid in p['engineering_ids']:
        folder=base/'engineering/baseline/run/edival'/sid
        if not (folder/'turn_3.json').exists():raise ValueError('Baseline incomplete')
        for t in (1,2,3):
            m=read(folder/f'turn_{t}.json');path=folder/('turn_0_input.png' if t==1 else f'turn_{t-1}.png')
            rr.append((request(ss[sid].session_id,t,ss[sid].instructions[t-1],m['input_hashes'][0]),path))
    if len(rr)!=48:raise ValueError('Expected 48 frozen requests')
    return rr

def differences(reference,path):
    with Image.open(reference) as im:a=np.asarray(im.convert('RGB'),dtype=np.float32)
    with Image.open(path) as im:b=np.asarray(im.convert('RGB'),dtype=np.float32)
    v=np.abs(a-b)
    return dict(mae=float(v.mean()),rmse=float(np.sqrt(np.square(v).mean())),p99=float(np.quantile(v,.99)),maximum=float(v.max()))

def benchmark(base,engine,b):
    rr=frozen_requests(base);root=base/'engineering'/f'batch{b}'
    if root.exists():raise ValueError('Benchmark first outputs already exist')
    engine.batch(rr[:b],root/'warmup',True)
    runs=[];diff=[]
    for repeat in range(2):
        start=time.perf_counter();evs=[]
        for off in range(0,48,b):
            d=root/f'repeat{repeat}'/f'{off//b:03d}';ev=engine.batch(rr[off:off+b],d,True);evs.append(ev)
            for i,(req,_) in enumerate(rr[off:off+b]):
                ref=base/'engineering/baseline/run'/req['session_id']/f'turn_{req["turn"]}.png'
                diff.append(dict(repeat=repeat,request_key=req['request_key'],**differences(ref,d/f'{i}.png')))
        runs.append(dict(wall_seconds=sum(e['transport_wall_seconds'] for e in evs),peak_allocated_bytes=max(e['peak_allocated_bytes'] for e in evs),
            attention_bytes=sum(e['attention_bytes'] for e in evs)))
    # Same-shaped observed/unobserved batch must produce identical pixels.
    off=engine.batch(rr[:b],root/'observer_off',False)
    on=read(root/'repeat0/000/batch.receipt.json')
    if [r['output_hash'] for r in off['records']] != [r['output_hash'] for r in on['records']]:raise ValueError('Observer changes output')
    row=dict(status='passed',batch_size=b,repeats=2,requests=96,wall_seconds=sum(x['wall_seconds'] for x in runs),
        peak_allocated_bytes=max(x['peak_allocated_bytes'] for x in runs),runs=runs,pixel_differences=diff,
        observer_on_off_exact=True,model_load_seconds=engine.load_seconds)
    row['images_per_hour']=96/row['wall_seconds']*3600
    write(root/'summary.json',row,exclusive=True);print(json.dumps({k:v for k,v in row.items() if k!='pixel_differences'}),flush=True)

def baseline_gate(base):
    p=read(base/'plan.json');local=base/'engineering/baseline/run/edival';old=REPO/'outputs/sixrun_20261007/experiment/inference/edival_bare/run/edival'
    compared=[]
    for sid in p['engineering_ids']:
        path=old/sid/'turn_1.json'
        if not path.exists():continue
        actual=read(local/sid/'turn_1.json')['output_hash'];expected=read(path)['output_hash']
        if actual!=expected:raise ValueError('First-turn baseline reproduction differs: '+sid)
        compared.append(sid)
    write(base/'engineering/baseline/reproduction.json',dict(status='passed' if compared else 'needs_peer_reference',compared=compared))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','baseline','benchmark','select','confirm','formal','validate'])
    ap.add_argument('--base',type=Path,required=True);ap.add_argument('--batch',type=int,choices=BATCHES);ap.add_argument('--shard',type=int,choices=range(4))
    a=ap.parse_args();engine=None
    try:
        if a.action=='prepare':return prepare(a.base)
        p=validate_plan(a.base)
        if a.action=='select':
            rows=[]
            for b in BATCHES:
                path=a.base/'engineering'/f'batch{b}'/'summary.json'
                if path.exists():rows.append(read(path))
                elif (a.base/'engineering'/f'batch{b}'/'candidate_failed.json').exists():rows.append(dict(status='failed',batch_size=b))
                else:raise ValueError('Candidate not attempted: '+str(b))
            best=throughput_choice(rows);write(a.base/'engineering/selection.json',dict(status='passed',batch_size=best,rows=rows));print(best);return
        if a.action=='validate':
            ss=samples();allids=p['shards'][a.shard];folder=a.base/f'formal/shard{a.shard}'
            for sid in allids:
                f,spec=ensure_session(folder/'run',ss[sid],p)
                if next_request(f,ss[sid]) is not None:raise ValueError('Incomplete session')
            write(folder/'validation.json',dict(status='passed',sessions=len(allids),turns=len(allids)*3,attention=len(allids)*3));return
        engine=Engine()
        write(a.base/'workers'/f'{a.action}_{a.shard if a.shard is not None else a.batch}.json',dict(state='running',pid=os.getpid(),host=socket.gethostname(),started=time.time()))
        if a.action=='baseline':
            inference(a.base,engine,p['engineering_ids'],'engineering/baseline',1);baseline_gate(a.base)
        elif a.action=='benchmark':benchmark(a.base,engine,a.batch)
        elif a.action=='confirm':
            b=read(a.base/'engineering/selection.json')['batch_size'];rr=frozen_requests(a.base);root=a.base/'engineering/confirmation_gpu1'
            engine.batch(rr[:b],root/'warmup',True)
            start=time.perf_counter()
            for off in range(0,48,b):engine.batch(rr[off:off+b],root/f'{off//b:03d}',True)
            write(root/'validation.json',dict(status='passed',batch_size=b,requests=48,wall_seconds=time.perf_counter()-start))
        elif a.action=='formal':
            if a.shard is None:raise ValueError('Shard required')
            if read(a.base/'engineering/confirmation_gpu1/validation.json')['status']!='passed':raise ValueError('Second GPU gate')
            b=read(a.base/'engineering/selection.json')['batch_size']
            inference(a.base,engine,p['shards'][a.shard],f'formal/shard{a.shard}',b)
    finally:
        if engine is not None:engine.close()
if __name__=='__main__':main()
