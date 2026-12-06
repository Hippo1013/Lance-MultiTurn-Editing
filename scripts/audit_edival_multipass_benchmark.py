#!/usr/bin/env python3
"""Read-back audit of the five matched-workload throughput candidates."""
import argparse
import importlib.util
from pathlib import Path
import json
import os
import time
import numpy as np
from PIL import Image
from lance_mice.edival_multipass import BATCHES, request, read, write, sha, throughput_choice
from lance_mice.images import image_hash
from lance_mice.attention_regions_v2 import validate_attention


def audit(base,rt):
    spec=importlib.util.spec_from_file_location('mp_benchmark_driver',rt/'scripts/edival_multipass.py')
    driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
    driver.validate_plan(base);rr=driver.frozen_requests(base);summaries=[];batch_hashes={};attention_count=0;rows=[]
    for b in BATCHES:
        root=base/'engineering'/f'batch{b}'
        if (root/'candidate_failed.json').exists():
            summaries.append(dict(status='failed',batch_size=b));continue
        summary=read(root/'summary.json');summaries.append(summary)
        if summary['status']!='passed' or summary['requests']!=96 or summary['repeats']!=2:raise ValueError('Candidate coverage')
        times=[];seen=set();peak=0;attention_bytes=0
        for repeat in (0,1):
            for off in range(0,48,b):
                d=root/f'repeat{repeat}'/f'{off//b:03d}';ev=read(d/'batch.receipt.json');timing=read(d/'transport.json')
                if ev['status']!='passed' or ev['batch_size']!=b or len(ev['records'])!=b:raise ValueError('Batch count/status')
                shapes=ev['audit']['model_forward_shapes']
                if len(shapes)!=30 or any(x['q'][0] not in (b,2*b) or x['q'][1]!=1026 for x in shapes):raise ValueError('True tensor batch evidence')
                if ev['audit']['status']!='passed' or ev['audit']['layers']!=36:raise ValueError('Tensor identity audit')
                if ev['audit']['checks'].get('cross_branch_poison:layer0',0)<1:raise ValueError('Cross-request isolation probe absent')
                receipt_hash=sha(d/'batch.receipt.json')
                if timing['batch_receipt_sha256']!=receipt_hash:raise ValueError('Timing belongs to a different batch receipt')
                batch_hashes[str(d/'batch.receipt.json')]=receipt_hash
                for i,((r,path),record) in enumerate(zip(rr[off:off+b],ev['records'],strict=True)):
                    if record['request']!=r or record['backend']['prefix_segments_reused']!=0:raise ValueError('Frozen request differs')
                    key=(repeat,r['request_key'])
                    if key in seen:raise ValueError('Duplicate measured request')
                    seen.add(key)
                    with Image.open(d/f'{i}.png') as im:
                        if image_hash(im)!=record['output_hash'] or im.size!=(512,512):raise ValueError('Actual saved output pixels')
                    if sha(d/f'{i}.png')!=record['file_sha256']:raise ValueError('Saved output bytes')
                    backend=record['backend'];att=backend['attention'];ap=d/f'{i}.attention.npz'
                    validate_attention(ap,att,backend['positive_trace'],backend['positive_kv_tokens'],30)
                    with np.load(ap,allow_pickle=False) as z:
                        if z['region_mean'].shape!=(30,36,16,1,2,8,8):raise ValueError('Attention image/step/layer/head axes')
                    attention_bytes+=ap.stat().st_size;attention_count+=1
                if timing['wall_seconds']<=0:raise ValueError('Invalid wall time')
                times.append(timing['wall_seconds']);peak=max(peak,ev['peak_allocated_bytes'])
        if len(seen)!=96 or abs(sum(times)-summary['wall_seconds'])>1e-6:raise ValueError('Matched-workload timing differs')
        if {(x['repeat'],x['request_key']) for x in summary['pixel_differences']}!=seen or len(summary['pixel_differences'])!=96:raise ValueError('Pixel comparison coverage differs')
        off=read(root/'observer_off/batch.receipt.json');on=read(root/'repeat0/000/batch.receipt.json')
        if [r['output_hash'] for r in off['records']]!=[r['output_hash'] for r in on['records']]:raise ValueError('Observer on/off output mismatch')
        if any(x['backend']['attention'] is not None for x in off['records']):raise ValueError('Observer off still exports')
        if abs(96/sum(times)*3600-summary['images_per_hour'])>1e-6 or peak!=summary['peak_allocated_bytes']:raise ValueError('Throughput or memory summary differs')
        rows.append(dict(batch_size=b,requests=96,images_per_hour=summary['images_per_hour'],peak_allocated_bytes=peak,attention_bytes=attention_bytes,
            observer_exact=True,recovered=summary.get('recovered_after_controller_interrupt',False)))
    selection=read(base/'engineering/selection.json')
    if selection['batch_size']!=throughput_choice(summaries):raise ValueError('Not the fastest accepted candidate')
    confirmation=read(base/'engineering/confirmation_gpu1/validation.json')
    if confirmation['status']!='passed' or confirmation['batch_size']!=selection['batch_size'] or confirmation['requests']!=48:raise ValueError('Second GPU gate')
    confirmation_rows=[];confirmation_pixels=[]
    cb=selection['batch_size'];cr=base/'engineering/confirmation_gpu1'
    for off in range(0,48,cb):
        d=cr/f'{off//cb:03d}';ev=read(d/'batch.receipt.json')
        original=read(base/f'engineering/batch{cb}'/'repeat0'/f'{off//cb:03d}'/'batch.receipt.json')
        if ev['status']!='passed' or ev['batch_size']!=min(cb,48-off):raise ValueError('Second GPU batch status')
        for i,((r,_),record) in enumerate(zip(rr[off:off+cb],ev['records'],strict=True)):
            if record['request']!=r:raise ValueError('Second GPU actual request')
            with Image.open(d/f'{i}.png') as im:
                if image_hash(im)!=record['output_hash']:raise ValueError('Second GPU actual image')
            backend=record['backend']
            validate_attention(d/f'{i}.attention.npz',backend['attention'],backend['positive_trace'],backend['positive_kv_tokens'],30)
            confirmation_rows.append(r['request_key']);confirmation_pixels.append(record['output_hash']==original['records'][i]['output_hash'])
    if len(confirmation_rows)!=48 or len(set(confirmation_rows))!=48:raise ValueError('Second GPU unique coverage')
    confirm_log=(base/'logs/confirm_1_.log').read_text()
    if '0->1' not in confirm_log:raise ValueError('Physical GPU1 mapping not recorded')
    env=read(base/'environment_start.json')
    for path,expected in env['files'].items():
        if sha(path)!=expected:raise ValueError('Installed numerical source changed')
    for name,expected in env['model_files'].items():
        s=(Path('/home/chs/model/Lance')/name).stat()
        if dict(size=s.st_size,mtime_ns=s.st_mtime_ns)!=expected:raise ValueError('Weight identity changed')
    if (base/'formal').exists() or (base/'scoring').exists():raise ValueError('Formal work started despite pause')
    result=dict(status='passed',selected_batch=selection['batch_size'],rows=rows,measured_attention_count=attention_count,
        batch_receipt_sha256=batch_hashes,pause_marker_sha256=sha(base/'pause_before_formal.json'),auditor_sha256=sha(__file__),
        inference_runtime_manifest_sha256=sha(rt/'multipass_sources.json'),formal_started=False,scoring_started=False,confirmation_requests=48,confirmation_pixels_exact=all(confirmation_pixels),completed_at=time.time())
    write(base/'engineering/independent_benchmark_audit.json',result,exclusive=True)
    print(json.dumps({k:v for k,v in result.items() if k!='batch_receipt_sha256'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True);a=p.parse_args();audit(a.base,a.runtime)
