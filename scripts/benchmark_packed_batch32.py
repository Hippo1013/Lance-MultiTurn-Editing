#!/usr/bin/env python3
"""One selected GPU: B32 only, reuse 32 original B12 production results and timing.

Formal queue and first outputs are read-only. Full native guards remain enabled.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
from lance_mice.global_intervention import Queue,read,write,sha,verify_inputs,validate_metadata,runtime_identity
from lance_mice.backend import OmniBackend,history_payload,find_history_metadata
from lance_mice.settings import Settings
from lance_mice.images import image_hash


def select_cases(root,plan):
    # Reuse 32 first production results and whole-wave timing from this exact GPU.
    waves=[]
    for file in sorted((root/'hosts/a800_0/attempts/r7b12/batches').glob('gpu0_b*/batch.receipt.json')):
        ev=read(file)
        if ev['batch_size']!=12:continue
        tasks=read(file.parent.with_suffix('.request.json'))['tasks']
        assert len(tasks)==12
        candidates=[]
        for i,task in enumerate(tasks):
            source=root/'hosts/a800_0/run'/task['condition']/'edival'/task['id']
            if not (source/'turn_3.json').exists():break
            rec=read(source/'turn_3.json')
            assert rec['origin']['batch_receipt_sha256']==sha(file) and rec['origin']['batch_index']==i
            candidates.append(dict(id=task['id'],key=task['key'],condition=task['condition'],source=str(source),
                positive_kv_tokens=rec['backend']['positive_kv_tokens'],source_png_sha256=sha(source/'turn_3.png'),
                source_receipt_sha256=sha(source/'turn_3.json'),historical_batch_receipt=str(file),historical_batch_sha256=sha(file),
                historical_pipeline_seconds=ev['elapsed_seconds']/12,historical_transport_seconds=rec['batch_seconds']/12))
        if len(candidates)==12:waves.append(candidates)
        if len(waves)==3:break
    assert len(waves)==3
    cases=[c for wave in waves for c in wave][:32]
    assert len({c['key'] for c in cases})==32 and len({c['positive_kv_tokens'] for c in cases})>1
    q=Queue(root/'scheduler/queue.sqlite')
    with q.connect() as db:
        for case in cases:
            row=db.execute('SELECT state,receipt FROM tasks WHERE key=?',(case['key'],)).fetchone()
            assert row['state']=='done';case['queue_receipt']=row['receipt']
    return cases


def check_evidence(ev,cases,plan,wave):
    n=len(cases);assert ev['batch_size']==n and len(ev['records'])==n
    assert ev['unique_weight_storages']==1051 and ev['unique_weight_bytes']==13707780192
    assert ev['native_mask_poison_exact'] is True and ev['native_cross_request_exact'] is True
    assert ev['cfg_normalization']=='native _combine_cfg_per_request; independent 1024-token norms'
    shapes=ev['model_forward_shapes'];assert len(shapes)==30
    assert [x['step'] for x in shapes]==list(range(1,31))
    assert {x['q'][0] for x in shapes}=={n,2*n}
    assert all(x['q'][1:]==[1026,16,128] and x['k'][0]==x['q'][0] and x['k'][2:]==[2,128] for x in shapes)
    cfg_steps=sum(x['q'][0]==2*n for x in shapes);rows=[]
    for i,(case,record) in enumerate(zip(cases,ev['records'],strict=True)):
        assert record['index']==i;meta=record['backend'];entry=plan['sessions'][case['id']]
        assert meta['image_hashes']==entry['input_hashes'] and meta['seed']==entry['seed'] and meta['session_id']==entry['session_id']
        stats=validate_metadata(meta,entry,plan['config']['conditions'][case['condition']])
        audit=meta['cache_identity_audit'];assert len(audit['batch_padding'])==36
        for layer in range(36):
            assert audit['checks'][f'negative_key:layer{layer}']==cfg_steps
            pads=audit['batch_padding'][str(layer)];assert len(pads)==1 and type(pads[0]) is int and pads[0]>=0
        for r in meta['intervention']['rows']:assert r['physical_key_padding']==audit['batch_padding'][str(r['layer']-1)][0]
        with Image.open(wave/f'{i}.png') as image:image.load();assert image_hash(image.convert('RGB'))==record['output_hash']
        rows.append(dict(key=case['key'],png=str(wave/f'{i}.png'),png_sha256=sha(wave/f'{i}.png'),output_hash=record['output_hash'],**stats))
    return rows


def main(a):
    plan=read(a.root/'plan.json');runtime=Path(__file__).resolve().parents[1];identity=runtime_identity(a.root,runtime)
    settings=Settings(**{**plan['config']['settings'],'cfg_interval':tuple(plan['config']['settings']['cfg_interval'])})
    a.output.mkdir(parents=True,exist_ok=False);cases=select_cases(a.root,plan);requests=[]
    for case in cases:
        entry=plan['sessions'][case['id']];folder=Path(entry['folder']);verify_inputs(folder,entry)
        images=[Image.open(folder/name).convert('RGB') for name in ['turn_0_input.png','turn_1.png','turn_2.png']]
        requests.append(history_payload(entry['session_id'],images,entry['instructions'],settings,audit=True,end_session=True,
            intervention=dict(objects=plan['config']['conditions'][case['condition']],alpha=2)))
    write(a.output/'plan.json',dict(cases=cases,formal_plan_sha256=sha(a.root/'plan.json'),runtime_revision_sha256=identity,
        reference_batches='historical production B12 only; no regeneration',candidate_batches=[32],selection='first 32 fixed completed requests from three original B12 waves on a800_0 GPU0',
        timed_scope='request transport + isolated prefill + packed denoise + decode + first PNG/raw receipt write; validation excluded, model loading excluded',
        policy='user accepts pixel variation; identity/mask/RoPE/CFG/isolation/formula checks mandatory; no formal queue writes',time=time.time()))
    backend=None;results={}
    try:
        tick=time.perf_counter();backend=OmniBackend(Path('/home/chs/model/Lance'),settings,audit=True,pipeline_class='lance_mice.packed_pipeline.PackedLancePipeline')
        write(a.output/'model_ready.json',dict(pid=os.getpid(),load_seconds=time.perf_counter()-tick,time=time.time()))
        for batch,parts in ((32,[32]),):
            run=a.output/f'b{batch}';run.mkdir();rows=[];waves=[];offset=0
            for j,n in enumerate(parts):
                wave=run/f'wave{j}';wave.mkdir();reqs=requests[offset:offset+n]
                payload=dict(prompt=reqs[0]['prompt'],modalities=['image'],multi_modal_data=dict(image=[im for r in reqs for im in r['multi_modal_data']['image']]),
                    extra_args=dict(lance_batch=dict(histories=[r['extra_args']['lance_history'] for r in reqs],output_directory=str(wave))))
                params=copy.deepcopy(backend.engine.default_sampling_params_list);params[0].num_inference_steps=settings.steps;params[0].seed=plan['sessions'][cases[offset]['id']]['seed']
                write(a.output/'progress.json',dict(state='running',batch=batch,wave=j,size=n,time=time.time()),replace=True)
                started=time.perf_counter();outputs=list(backend.engine.generate(payload,sampling_params_list=params,use_tqdm=False));elapsed=time.perf_counter()-started
                assert len(outputs)==1;ev=find_history_metadata(outputs[0],name='lance_batch');disk=read(wave/'batch.receipt.json')
                assert disk==json.loads(json.dumps(ev));ev=disk
                rows+=check_evidence(ev,cases[offset:offset+n],plan,wave)
                waves.append(dict(size=n,seconds=elapsed,prefill_seconds=ev['prefill_seconds'],denoise_seconds=ev['denoise_seconds'],
                    receipt_sha256=sha(wave/'batch.receipt.json'),peak_denoise_allocated_mib=max(r['backend']['peak_memory_bytes'] for r in ev['records'])/2**20,
                    model_pid=ev['model_pid'],weight_storages=ev['unique_weight_storages'],weight_bytes=ev['unique_weight_bytes']))
                print(json.dumps(dict(event='wave_passed',batch=batch,wave=j,**waves[-1])),flush=True);offset+=n
            total=sum(w['seconds'] for w in waves)
            results[str(batch)]=dict(status='passed',requests=32,timed_seconds=total,samples_per_hour=32/total*3600,waves=waves,records=rows)
            write(run/'validation.json',results[str(batch)])
        differences=[]
        for case,y in zip(cases,results['32']['records'],strict=True):
            assert case['key']==y['key']
            with Image.open(Path(case['source'])/'turn_3.png') as im:ref=np.asarray(im.convert('RGB')).astype(np.int16)
            with Image.open(y['png']) as im:arr=np.asarray(im.convert('RGB')).astype(np.int16)
            diff=np.abs(ref-arr);differences.append(dict(key=case['key'],rgb_exact=not bool(diff.any()),rgb_mae=float(diff.mean()),rgb_max=int(diff.max())))
        historical_transport_seconds=sum(c['historical_transport_seconds'] for c in cases)
        historical_pipeline_seconds=sum(c['historical_pipeline_seconds'] for c in cases)
        historical=dict(requests=32,transport_equivalent_seconds=historical_transport_seconds,pipeline_equivalent_seconds=historical_pipeline_seconds,
            samples_per_hour=32/historical_transport_seconds*3600,pipeline_samples_per_hour=32/historical_pipeline_seconds*3600,
            timing_caveat='Historical whole B12 wave times allocated equally per request, including 8/12 of third wave; no measured standalone B8 tail and no new B12 inference',
            source_wave_receipts=sorted({c['historical_batch_receipt'] for c in cases}))
        q=Queue(a.root/'scheduler/queue.sqlite')
        with q.connect() as db:
            for case in cases:
                row=db.execute('SELECT state,receipt FROM tasks WHERE key=?',(case['key'],)).fetchone()
                assert row['state']=='done' and row['receipt']==case['queue_receipt']
                source=Path(case['source']);assert sha(source/'turn_3.png')==case['source_png_sha256'] and sha(source/'turn_3.json')==case['source_receipt_sha256']
        write(a.output/'validation.json',dict(status='passed',results=results,historical_b12_reference=historical,throughput_ratio=results['32']['samples_per_hour']/historical['samples_per_hour'],
            pixels=differences,formal_first_outputs_and_queue_unchanged=True,reference_caveat=historical['timing_caveat'],time=time.time()))
        write(a.output/'progress.json',dict(state='completed',time=time.time()),replace=True)
    except BaseException as error:
        write(a.output/'failure.json',dict(error=repr(error),completed_results=results,time=time.time()));raise
    finally:
        if backend is not None:backend.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
