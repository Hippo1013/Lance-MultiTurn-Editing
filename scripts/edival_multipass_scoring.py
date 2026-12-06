#!/usr/bin/env python3
"""Source-preserving adapter from isolated EdiVal inference to official scoring."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path
import math
import os
import sys
import numpy as np
from PIL import Image
import edival_scoring as official
from lance_mice.edival_multipass import PROTOCOL, read, write, sha, validate_request, request
from lance_mice.edival_dataset import load_edival, source_identity
from lance_mice.images import image_hash

ROOT=Path(__file__).resolve().parents[1]

def prepare(base,host):
    import pandas as pd
    plan=read(base/'plan.json');ss={s.sample_id:s for s in load_edival(Path('/home/chs/dataset/EdiVal'),'all')}
    source=Path('/home/chs/tools/EdiVal')/official.REVISION;upstream=official.verify_official(source)
    if plan['dataset']!=source_identity(Path('/home/chs/dataset/EdiVal')):raise ValueError('Dataset changed')
    df=pd.read_csv('/home/chs/dataset/EdiVal/oai_instruction_generation_output.csv')
    parser=official.official_namespace(source,['parse_multipass_instruction_data'],dict(pd=pd))
    records=[];split=[]
    for shard in (host*2,host*2+1):
        root=base/f'formal/shard{shard}';valid=read(root/'validation.json')
        if valid['status']!='passed' or valid['sessions']!=143 or valid['turns']!=429:raise ValueError('Unvalidated inference shard')
        split.append([])
        for sid in plan['shards'][shard]:
            f=root/'run/edival'/sid;spec=read(f/'session.json');images=[];trs=[];turns=[]
            for t in range(4):
                p=f/('turn_0_input.png' if t==0 else f'turn_{t}.png')
                with Image.open(p) as im:
                    if im.size!=(512,512):raise ValueError('Resolution')
                    pixel=image_hash(im)
                expected=spec['source_hash'] if t==0 else read(f/f'turn_{t}.json')['output_hash']
                if pixel!=expected:raise ValueError('Saved pixel identity')
                images.append(dict(path=str(p),sha256=sha(p),pixel_sha256=pixel))
            if images[0]['pixel_sha256']!=image_hash(ss[sid].read_source()):raise ValueError('Canonical original')
            for t in (1,2,3):
                p=f/f'turn_{t}.json';m=read(p)
                expected=request(ss[sid].session_id,t,ss[sid].instructions[t-1],images[t-1]['pixel_sha256'])
                if m['input_hashes']!=[images[t-1]['pixel_sha256']] or m['instruction']!=expected['instruction']:raise ValueError('Actual single-image/current-instruction chain')
                if m['protocol']['version']!=PROTOCOL or m['backend']['prefix_segments_reused']!=0:raise ValueError('Protocol/cache contamination')
                ap=f/f'turn_{t}.attention.npz'
                if sha(ap)!=m['backend']['attention']['sha256']:raise ValueError('Attention identity')
                row=df[(df.image_index==int(sid)) & (df.turns==t)]
                if len(row)!=1:raise ValueError('CSV coverage')
                parsed=parser['parse_multipass_instruction_data'](row.iloc[0],int(sid),t)
                if parsed['instruction']!=m['instruction']:raise ValueError('Official instruction mismatch')
                turns.append(parsed);trs.append(dict(path=str(p),sha256=sha(p)))
            records.append(dict(index=int(sid),turns=turns,images=images,turn_records=trs,
                session_record=dict(path=str(f/'session.json'),sha256=sha(f/'session.json'))))
            split[-1].append(int(sid))
    files=['scripts/edival_scoring.py','scripts/full_edival_scoring_job.py','scripts/edival_multipass_scoring.py',
        'configs/edival_dataset.json','configs/edival_scoring_models.json']
    manifest=dict(protocol=official.PROTOCOL,inference_protocol=PROTOCOL,mode='multipass',created_at=official.now(),
        inference=str(base),run_fingerprint=plan['fingerprint'],official_source=str(source),official_revision=official.REVISION,
        official_files=upstream['files'],model_root='/home/chs/model',dataset='/home/chs/dataset/EdiVal',
        dataset_sha256={n:v['sha256'] for n,v in plan['dataset'].items()},sessions=records,session_count=len(records),turn_count=3*len(records),
        shards=split,runtime_files={n:sha(ROOT/n) for n in files},
        hps_protocol='official backfill: empty prompt, first raw dimension, no rounding',
        sampling=dict(temperature=0.0,max_tokens=1024,min_tokens=1,object_name_max_tokens=20))
    out=base/'scoring'
    if out.exists():raise ValueError('Scoring directory already exists')
    write(out/'manifest.json',manifest,exclusive=True)
    write(out/'preflight.json',dict(status='passed',sessions=len(records),turns=len(records)*3,host=host),exclusive=True)

def aggregate(base):
    # The unchanged official collector and worker operate on our validated single-image records.
    official.aggregate(argparse.Namespace(output=base/'scoring'))
    summary=read(base/'scoring/summary.json')
    summary['note']='Official EdiVal multipass scoring; Lance previous image/current instruction only; no full-history input.'
    write(base/'scoring/summary.json',summary)
    ir=read(base/'scoring/results/multipass/image_rate.json');rows=[]
    task=read(base/'scoring/results/multipass/task_rate.json')
    for t in (1,2,3):
        tr=task[str(t)];obj=tr.get('object_dinov3_consistency',[]);bg=tr.get('background_dinov3_consistency',[])
        marginal=sum(x[t-1] for x in ir.values())/len(ir)
        cumulative=sum(all(x[:t]) for x in ir.values())/len(ir)
        cc=(sum(obj)/len(obj)+sum(bg)/len(bg))/2 if obj and bg else None
        hps=tr['human_preference_score']
        rows.append(dict(turn=t,if_marginal=marginal,if_cumulative=cumulative,cc=cc,
            object_count=len(obj),background_count=len(bg),hps=sum(hps)/len(hps),hps_count=len(hps),
            O=math.sqrt(cumulative*cc) if cc is not None else None,
            task_if={k:dict(count=len(v),mean=sum(v)/len(v) if v else None) for k,v in tr.items() if k in official.official_namespace(Path(summary.get('official_source','/home/chs/tools/EdiVal/'+official.REVISION)),['LOCAL_TASK_TYPES','GLOBAL_TASK_TYPES'])['LOCAL_TASK_TYPES']+['background_change']}))
    write(base/'scoring/paper_metrics.json',dict(protocol=PROTOCOL,sessions=len(ir),rows=rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','aggregate']);p.add_argument('--base',type=Path,required=True);p.add_argument('--host',type=int,choices=(0,1));a=p.parse_args()
    if a.action=='prepare':prepare(a.base,a.host)
    else:aggregate(a.base)
