#!/usr/bin/env python3
"""Matched true single-weight packed batch benchmark; formal queue is read-only."""
import argparse
import copy
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
from lance_mice.global_intervention import read,write,sha,verify_inputs,validate_metadata
from lance_mice.backend import OmniBackend,history_payload,find_history_metadata
from lance_mice.settings import Settings
from lance_mice.images import image_hash


def main(a):
    formal=read(a.root/'plan.json');settings=Settings(**{**formal['config']['settings'],'cfg_interval':tuple(formal['config']['settings']['cfg_interval'])})
    a.output.mkdir(parents=True,exist_ok=False)
    cases=[];requests=[]
    # Interleave two genuinely different history lengths in each batch2 group.
    selected=[('0','T1_a2'),('2','I0_a2'),('0','T2_a2'),('2','I2_a2')]
    if a.suite=='larger':
        selected += [('0','T1_T2_a2'),('2','T1_a2'),('0','T3_a2'),('2','T2_a2'),
                     ('0','I0_a2'),('2','T1_T2_a2'),('0','I1_a2'),('2','T3_a2')]
    for sid,condition in selected:
        entry=formal['sessions'][sid];folder=Path(entry['folder']);verify_inputs(folder,entry)
        source=a.root/'hosts/a800_0/run'/condition/'edival'/sid
        receipt=read(source/'turn_3.json')
        cases.append(dict(id=sid,condition=condition,key=f'{sid}:3:{condition}',expected_rgb_hash=receipt['output_hash'],source=str(source),
            source_png_sha256=sha(source/'turn_3.png'),source_receipt_sha256=sha(source/'turn_3.json')))
        images=[Image.open(folder/name).convert('RGB') for name in ['turn_0_input.png','turn_1.png','turn_2.png']]
        requests.append(history_payload(entry['session_id'],images,entry['instructions'],settings,audit=True,end_session=True,
            intervention=dict(objects=formal['config']['conditions'][condition],alpha=2)))
    write(a.output/'plan.json',dict(cases=cases,formal_plan_sha256=sha(a.root/'plan.json'),
        scope='single shared model weights; sequential isolated prefill; real packed denoise batch; engineering outputs only',
        batch2_pairs=[[c['key'] for c in cases[i:i+2]] for i in range(0,4,2)],time=time.time()))
    backend=None;results={}
    def assess(case,record,path):
        entry=formal['sessions'][case['id']]
        stats=validate_metadata(record['backend'],entry,formal['config']['conditions'][case['condition']])
        with Image.open(path) as image:
            image=image.convert('RGB');image.load();assert image_hash(image)==record['output_hash'];arr=np.asarray(image).astype(np.int16)
        with Image.open(Path(case['source'])/'turn_3.png') as image:ref=np.asarray(image.convert('RGB')).astype(np.int16)
        diff=np.abs(arr-ref)
        return dict(key=case['key'],rgb_exact=record['output_hash']==case['expected_rgb_hash'],rgb_mae=float(diff.mean()),
            rgb_max=int(diff.max()),rgb_changed_pixels=int(np.any(diff,axis=-1).sum()),png_sha256=sha(path),**stats)
    try:
        tick=time.perf_counter()
        backend=OmniBackend(Path('/home/chs/model/Lance'),settings,audit=True,pipeline_class='lance_mice.packed_pipeline.PackedLancePipeline')
        write(a.output/'model_ready.json',dict(pid=os.getpid(),load_seconds=time.perf_counter()-tick,time=time.time()))
        for batch in ((1,2,4) if a.suite=='initial' else (4,) if a.suite=='guard' else (4,8,12)):
            if a.suite=='initial' and batch==4 and not results['2']['samples_per_hour']>results['1']['samples_per_hour']:
                write(a.output/'batch4_skipped.json',dict(reason='batch2 throughput did not improve',time=time.time()));break
            run=a.output/f'b{batch}';run.mkdir();rows=[];wave_times=[];tick=time.perf_counter()
            case_count=8 if a.suite=='larger' and batch==8 else len(cases)
            for start in range(0,case_count,batch):
                wave=run/f'wave{start//batch}';wave.mkdir();wave_started=time.perf_counter()
                if batch==1:
                    case=cases[start];entry=formal['sessions'][case['id']];request=requests[start]
                    image,meta=backend.edit(entry['session_id'],request['multi_modal_data']['image'],entry['instructions'],end_session=True,
                        intervention=dict(objects=formal['config']['conditions'][case['condition']],alpha=2))
                    image.save(wave/'0.png');records=[dict(backend=meta,output_hash=image_hash(image))]
                    write(wave/'batch.receipt.json',dict(records=records,batch_size=1))
                else:
                    reqs=requests[start:start+batch]
                    payload=dict(prompt=reqs[0]['prompt'],modalities=['image'],multi_modal_data=dict(image=[im for r in reqs for im in r['multi_modal_data']['image']]),
                        extra_args=dict(lance_batch=dict(histories=[r['extra_args']['lance_history'] for r in reqs],output_directory=str(wave))))
                    params=copy.deepcopy(backend.engine.default_sampling_params_list);params[0].num_inference_steps=settings.steps;params[0].seed=cases and formal['sessions'][cases[start]['id']]['seed']
                    outputs=list(backend.engine.generate(payload,sampling_params_list=params,use_tqdm=False))
                    assert len(outputs)==1
                    evidence=find_history_metadata(outputs[0],name='lance_batch');records=evidence['records']
                    assert evidence['batch_size']==batch and len(evidence['model_forward_shapes'])==settings.steps
                    assert all(s['q'][0] in (batch,batch*2) and s['q'][1]==1026 for s in evidence['model_forward_shapes'])
                # Timed interval includes transport, prefill, denoise, decode, PNG and raw receipt writes.
                wave_times.append(time.perf_counter()-wave_started)
                for j,record in enumerate(records):rows.append(assess(cases[start+j],record,wave/f'{j}.png'))
            elapsed=sum(wave_times)
            result=dict(status='passed',batch_size=batch,timed_seconds=elapsed,samples_per_hour=case_count/elapsed*3600,requests=case_count,
                wave_seconds=wave_times,all_rgb_exact=all(r['rgb_exact'] for r in rows),records=rows)
            write(run/'validation.json',result);results[str(batch)]=result
            print(json.dumps(dict(event='batch_benchmark_complete',**{k:v for k,v in result.items() if k!='records'})),flush=True)
        if a.suite=='initial':
            ratios={b:r['samples_per_hour']/results['1']['samples_per_hour'] for b,r in results.items()}
        else:
            ratios={b:r['samples_per_hour']/(r['requests']/sum(results['4']['wave_seconds'][:r['requests']//4])*3600) for b,r in results.items()}
        write(a.output/'validation.json',dict(status='passed',results=results,throughput_ratios=ratios,ratio_reference='batch1' if a.suite=='initial' else 'batch4, exact matched prefix requests',suite=a.suite,
            eligibility='deployment requires exact RGB plus full identity/formula/queue acceptance; no production changes in benchmark',time=time.time()))
    except BaseException as error:
        write(a.output/'failure.json',dict(error=repr(error),completed_results=results,time=time.time()));raise
    finally:
        if backend is not None:backend.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--suite',choices=['initial','larger','guard'],default='initial')
    main(p.parse_args())
