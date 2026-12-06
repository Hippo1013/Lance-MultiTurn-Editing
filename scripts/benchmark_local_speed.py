#!/usr/bin/env python3
"""Independent one-model engineering runs; no formal queue writes."""
import argparse,copy,json,os,time
from pathlib import Path
import numpy as np
from PIL import Image
from lance_mice.global_intervention import read,write,sha,verify_inputs,validate_metadata
from lance_mice.local_intervention import conditions
from lance_mice.backend import OmniBackend,history_payload,find_history_metadata
from lance_mice.settings import Settings


def run(a):
    plan=read(a.root/'plan.json');a.output.mkdir(parents=True,exist_ok=False)
    settings=Settings(**{**plan['config']['settings'],'cfg_interval':tuple(plan['config']['settings']['cfg_interval'])})
    specs=[(sid,c,spec) for sid in ('0','1','2') for c,spec in conditions().items() if c.startswith('S01_10_')][:16]
    requests=[]
    for sid,c,spec in specs:
        entry=plan['sessions'][sid];folder=Path(entry['folder']);verify_inputs(folder,entry)
        images=[Image.open(folder/n).convert('RGB') for n in ('turn_0_input.png','turn_1.png','turn_2.png')]
        requests.append(history_payload(entry['session_id'],images,entry['instructions'],settings,audit=True,end_session=True,intervention=spec))
    write(a.output/'cases.json',dict(cases=[dict(sid=s,condition=c,spec=sp) for s,c,sp in specs],plan_sha256=sha(a.root/'plan.json')))
    backend=None;results=[]
    try:
        tick=time.perf_counter();backend=OmniBackend(Path('/home/chs/model/Lance'),settings,audit=True,pipeline_class=f'lance_mice.packed_{a.mode}.PackedLancePipeline')
        write(a.output/'model_ready.json',dict(pid=os.getpid(),mode=a.mode,load_seconds=time.perf_counter()-tick))
        waves=[('profile12',0,12,True),('b12',0,12,False)]+([('b4',12,4,False)] if a.mode=='speed_reference' else [('b16',0,16,False)])
        for name,offset,n,profile in waves:
            wave=a.output/name;wave.mkdir();reqs=requests[offset:offset+n]
            if name=='profile12' and a.mode=='speed_reference':os.environ['LANCE_SPEED_CAPTURE']=str(a.output.parent/'fusion_input.pt')
            else:os.environ.pop('LANCE_SPEED_CAPTURE',None)
            payload=dict(prompt=reqs[0]['prompt'],modalities=['image'],multi_modal_data=dict(image=[im for r in reqs for im in r['multi_modal_data']['image']]),extra_args=dict(lance_batch=dict(histories=[r['extra_args']['lance_history'] for r in reqs],output_directory=str(wave),speed_profile=profile)))
            params=copy.deepcopy(backend.engine.default_sampling_params_list);params[0].num_inference_steps=30;params[0].seed=plan['sessions'][specs[offset][0]]['seed']
            write(a.output/'progress.json',dict(state='running',wave=name,time=time.time()),replace=True)
            tick=time.perf_counter();outputs=list(backend.engine.generate(payload,sampling_params_list=params,use_tqdm=False));seconds=time.perf_counter()-tick
            assert len(outputs)==1;ev=read(wave/'batch.receipt.json');assert ev==json.loads(json.dumps(find_history_metadata(outputs[0],name='lance_batch')))
            tick=time.perf_counter();assert ev['batch_size']==n and len(ev['records'])==n
            assert ev['unique_weight_storages']==1051 and ev['unique_weight_bytes']==13707780192
            assert ev['native_mask_poison_exact'] and ev['native_cross_request_exact']
            assert len(ev['model_forward_shapes'])==30 and {x['q'][0] for x in ev['model_forward_shapes']}=={n,2*n}
            for (sid,c,sp),rec in zip(specs[offset:offset+n],ev['records'],strict=True):validate_metadata(rec['backend'],plan['sessions'][sid],sp)
            result=dict(wave=name,requests=n,profiled=profile,transport_seconds=seconds,prefill_seconds=ev['prefill_seconds'],denoise_seconds=ev['denoise_seconds'],pipeline_seconds=ev['elapsed_seconds'],validation_seconds=time.perf_counter()-tick,samples_per_hour=n/seconds*3600,peak_memory_mib=max(x['backend']['peak_memory_bytes'] for x in ev['records'])/2**20,receipt_sha256=sha(wave/'batch.receipt.json'),deferred_checks=ev.get('deferred_gpu_checks'))
            results.append(result);write(wave/'validation.json',dict(status='passed',**result));print(json.dumps(result),flush=True)
        write(a.output/'result.json',dict(status='passed',mode=a.mode,waves=results))
    except BaseException as e:
        write(a.output/'failure.json',dict(error=repr(e),waves=results));raise
    finally:
        if backend is not None:backend.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--mode',choices=['speed_reference','deferred'],required=True);run(p.parse_args())
