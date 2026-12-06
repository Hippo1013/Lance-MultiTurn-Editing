#!/usr/bin/env python3
"""Resume interrupted engineering B4 without replacing any completed first artifact."""
import argparse
import importlib.util
from pathlib import Path
import os
import sys
import time
from lance_mice.edival_multipass import read,write,sha
from lance_mice.attention_regions_v2 import validate_attention


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True);a=p.parse_args()
    spec=importlib.util.spec_from_file_location('multipass_driver',a.runtime/'scripts/edival_multipass.py')
    driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
    driver.validate_plan(a.base);rr=driver.frozen_requests(a.base);root=a.base/'engineering/batch4';b=4
    if (root/'summary.json').exists():raise ValueError('Candidate already completed')
    recovery=[]
    for repeat in (0,1):
        for off in range(0,48,b):
            d=root/f'repeat{repeat}'/f'{off//b:03d}'
            if d.exists() and not (d/'batch.receipt.json').exists():
                if list(d.glob('*.png')) or list(d.glob('*.attention.npz')):raise ValueError('First artifact exists without completed receipt; manual audit required')
                dest=root/'interrupted_transactions'/f'repeat{repeat}_{off//b:03d}'
                dest.parent.mkdir(exist_ok=True)
                if dest.exists():raise ValueError('Interrupted transaction already archived')
                d.rename(dest);recovery.append(dict(original=str(d),preserved=str(dest),no_first_png=True))
    write(root/'recovery.json',dict(status='validated',interrupted=recovery,policy='Reuse completed original receipts; regenerate only requests without any saved first artifact'),exclusive=True)
    engine=driver.Engine()
    try:
        engine.batch(rr[:b],root/'resume_warmup',True)
        runs=[];diff=[];used=[]
        for repeat in (0,1):
            evs=[]
            for off in range(0,48,b):
                d=root/f'repeat{repeat}'/f'{off//b:03d}'
                if not (d/'batch.receipt.json').exists():engine.batch(rr[off:off+b],d,True)
                ev=read(d/'batch.receipt.json');timing=read(d/'transport.json')
                if ev['status']!='passed' or len(ev['records'])!=b:raise ValueError('Invalid completed batch')
                for i,((r,path),row) in enumerate(zip(rr[off:off+b],ev['records'],strict=True)):
                    if row['request']!=r or row['file_sha256']!=sha(d/f'{i}.png'):raise ValueError('Original request/artifact mismatch')
                    att=row['backend']['attention'];validate_attention(d/f'{i}.attention.npz',att,row['backend']['positive_trace'],row['backend']['positive_kv_tokens'],30)
                    ref=a.base/'engineering/baseline/run'/r['session_id']/f'turn_{r["turn"]}.png'
                    diff.append(dict(repeat=repeat,request_key=r['request_key'],**driver.differences(ref,d/f'{i}.png')))
                evs.append(dict(wall_seconds=timing['wall_seconds'],peak_allocated_bytes=ev['peak_allocated_bytes'],attention_bytes=ev['attention_bytes']))
                used.append(dict(path=str(d),receipt_sha256=sha(d/'batch.receipt.json')))
            runs.append(dict(wall_seconds=sum(e['wall_seconds'] for e in evs),peak_allocated_bytes=max(e['peak_allocated_bytes'] for e in evs),attention_bytes=sum(e['attention_bytes'] for e in evs)))
        off=engine.batch(rr[:b],root/'observer_off',False);on=read(root/'repeat0/000/batch.receipt.json')
        if [x['output_hash'] for x in off['records']]!=[x['output_hash'] for x in on['records']]:raise ValueError('Observer changed generation')
        row=dict(status='passed',batch_size=b,repeats=2,requests=96,wall_seconds=sum(x['wall_seconds'] for x in runs),
            peak_allocated_bytes=max(x['peak_allocated_bytes'] for x in runs),runs=runs,pixel_differences=diff,
            observer_on_off_exact=True,model_load_seconds=engine.load_seconds,recovered_after_controller_interrupt=True,
            timing_note='Sum of completed original/resumed batch calls; controller gap, model reload and resume warmup excluded',
            batch_receipts=used)
        row['images_per_hour']=96/row['wall_seconds']*3600;write(root/'summary.json',row,exclusive=True)
    finally:engine.close()

if __name__=='__main__':main()
