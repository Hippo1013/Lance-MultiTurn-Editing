#!/usr/bin/env python3
"""One loaded model per GPU, atomic batch reservations and individual commits."""
import argparse
import copy
import json
import os
from pathlib import Path
import socket
import time
from lance_mice.global_intervention import read,write,sha,runtime_identity,result_dir,verify_inputs,validate_result
from lance_mice.batch_contract import split_wave
from run_global_intervention import client


def worker(args):
    from PIL import Image
    from lance_mice.backend import OmniBackend,history_payload,find_history_metadata
    from lance_mice.settings import Settings
    from lance_mice.images import image_hash
    from lance_mice.protocol import digest
    c=client(args);root=args.root;plan=read(root/'plan.json');config=plan['config']
    owner=f'{args.host}/gpu{args.gpu}/slot0';assert args.slot==0
    runtime=Path(__file__).resolve().parents[1];runtime_hash=runtime_identity(root,runtime)
    attempt=os.environ['GLOBAL_INTERVENTION_ATTEMPT'];base=root/'hosts'/args.host/'attempts'/attempt/'batches';base.mkdir(parents=True,exist_ok=True)
    policy=root/'scheduler/batch_pixel_error_user_acceptance_20261019.json';assert read(policy)['status']=='user_accepted'
    recovery_path=root/'scheduler/recovery_20261019_r2.json';recovery=read(recovery_path) if recovery_path.exists() else dict(retry_keys=[])
    assert c.request('/artifact/plan.json',raw=True)==(root/'plan.json').read_bytes()
    progress=root/'hosts'/args.host/'progress'/f'gpu{args.gpu}_batch.json'
    settings=Settings(**{**config['settings'],'cfg_interval':tuple(config['settings']['cfg_interval'])})
    backend=None;outstanding={};completed=0;wave_index=0;prior=None;load_start=time.time()
    def update(state,**extra):
        write(progress,dict(state=state,pid=os.getpid(),host=socket.gethostname(),owner=owner,completed=completed,
            batch_size=args.batch_size,tasks=list(outstanding.values()),time=time.time(),**extra),replace=True)
    def protect_pngs(wave,tasks):
        for i,task in enumerate(tasks):
            source=wave/f'{i}.png';dest=result_dir(root,args.host,task)/'turn_3.png'
            if source.exists():
                if dest.exists():assert sha(dest)==sha(source)
                else:os.link(source,dest)
    try:
        update('loading')
        backend=OmniBackend(Path('/home/chs/model/Lance'),settings,audit=True,pipeline_class='lance_mice.packed_pipeline.PackedLancePipeline')
        load_seconds=time.time()-load_start
        while True:
            tasks=c.retry('/claim_batch',dict(owner=owner,size=args.batch_size,previous=prior))['tasks']
            if not tasks:break
            outstanding={t['key']:t for t in tasks};update('running',load_seconds=load_seconds)
            local=plan['batch']=='edival_local_t3_a2_v1'
            for group in ([tasks] if local else split_wave(tasks)):
                wave_name=f'gpu{args.gpu}_'+(group[0]['wave_id'] if local else f'b{wave_index:05d}')
                wave=base/wave_name;wave_index+=1;wave.mkdir(exist_ok=False)
                write(wave.with_suffix('.request.json'),dict(tasks=group,owner=owner,time=time.time(),plan_sha256=sha(root/'plan.json')))
                payloads=[];request_rows=[];image_cache={}
                for task in group:
                    entry=plan['sessions'][task['id']]
                    if task['id'] not in image_cache:
                        source=Path(entry['folder']) if args.host=='a800_0' else root/'inputs/edival'/task['id']
                        verify_inputs(source,entry)
                        image_cache[task['id']]=[Image.open(source/n).convert('RGB') for n in ['turn_0_input.png','turn_1.png','turn_2.png']]
                    images=image_cache[task['id']]
                    dest=result_dir(root,args.host,task);dest.mkdir(parents=True,exist_ok=False)
                    write(dest/'request.json',dict(task=task,owner=owner,plan_sha256=sha(root/'plan.json'),batch_wave=str(wave.relative_to(root)),time=time.time()))
                    spec=config['conditions'][task['condition']]
                    intervention=spec if isinstance(spec,dict) else dict(objects=spec,alpha=2)
                    payloads.append(history_payload(entry['session_id'],images,entry['instructions'],settings,audit=True,end_session=True,
                        intervention=intervention))
                    request_rows.append(dict(key=task['key'],session_id=entry['session_id'],seed=entry['seed'],input_hashes=entry['input_hashes']))
                n=len(group);tick=time.time()
                try:
                    if n==1:
                        entry=plan['sessions'][group[0]['id']]
                        image,meta=backend.edit(entry['session_id'],payloads[0]['multi_modal_data']['image'],entry['instructions'],end_session=True,
                            intervention=payloads[0]['extra_args']['lance_history']['intervention'])
                        image.save(wave/'0.png');evidence=dict(batch_size=1,records=[dict(output_hash=image_hash(image),backend=meta)])
                        write(wave/'batch.receipt.json',evidence)
                    else:
                        payload=dict(prompt=payloads[0]['prompt'],modalities=['image'],multi_modal_data=dict(image=[im for p in payloads for im in p['multi_modal_data']['image']]),
                            extra_args=dict(lance_batch=dict(histories=[p['extra_args']['lance_history'] for p in payloads],output_directory=str(wave))))
                        params=copy.deepcopy(backend.engine.default_sampling_params_list);params[0].num_inference_steps=settings.steps;params[0].seed=request_rows[0]['seed']
                        outputs=list(backend.engine.generate(payload,sampling_params_list=params,use_tqdm=False));assert len(outputs)==1
                        evidence=find_history_metadata(outputs[0],name='lance_batch')
                    seconds=time.time()-tick
                finally:protect_pngs(wave,group)
                raw=wave/'batch.receipt.json';assert read(raw)==json.loads(json.dumps(evidence))
                evidence=read(raw)
                raw_sha=sha(raw);relative=str(raw.relative_to(root))
                execution={k:v for k,v in evidence.items() if k not in ['records','output_directory']}
                execution.update(requests=request_rows,one_model_per_gpu=True)
                # Preserve the raw first batch receipt before adding formal bindings.
                for i,(task,record) in enumerate(zip(group,evidence['records'],strict=True)):
                    entry=plan['sessions'][task['id']];dest=result_dir(root,args.host,task);meta=copy.deepcopy(record['backend'])
                    meta['batch_execution']=dict(execution,index=i)
                    receipt=dict(key=task['key'],condition=task['condition'],settings=config['settings'],instructions=entry['instructions'],baseline_files=entry['files'],
                        plan_sha256=sha(root/'plan.json'),backend=meta,output_hash=record['output_hash'],png_sha256=sha(dest/'turn_3.png'),
                        seconds=seconds/n,batch_seconds=seconds,runtime_manifest_sha256=runtime_hash,load_seconds=load_seconds,created=time.time(),
                        origin=dict(kind='first_generation',host=args.host,owner=owner,pid=os.getpid(),runtime=str(runtime),
                            technical_retry=task['key'] in recovery['retry_keys'],recovery_sha256=sha(recovery_path) if task['key'] in recovery['retry_keys'] else None,
                            batch_receipt=relative,batch_receipt_sha256=raw_sha,batch_index=i,batch_policy_sha256=sha(policy),batch_execution_sha256=digest(meta['batch_execution'])))
                    write(dest/'turn_3.json',receipt)
                if args.host=='a800_1':
                    c.retry('/upload_batch/'+attempt+'/'+wave.name,raw.read_bytes(),raw=True,method='POST',
                        headers={'X-Owner':owner,'X-SHA256':raw_sha,'X-Keys':','.join(t['key'] for t in group)})
                for task in group:
                    entry=plan['sessions'][task['id']];dest=result_dir(root,args.host,task)
                    row=validate_result(dest,task,entry,config['conditions'][task['condition']],sha(root/'plan.json'))
                    if args.host=='a800_1':
                        for name in ['turn_3.png','turn_3.json']:
                            c.retry('/upload/'+task['condition']+'/'+task['id']+'/'+name,(dest/name).read_bytes(),raw=True,method='POST',headers={'X-Owner':owner,'X-SHA256':sha(dest/name)})
                    c.retry('/commit',dict(owner=owner,key=task['key'],receipt=row));del outstanding[task['key']];completed+=1;prior=task['id']
                update('idle' if not outstanding else 'running',load_seconds=load_seconds,last_wave_size=n,batch_seconds=seconds,amortized_seconds=seconds/n)
                print(json.dumps(dict(event='batch_completed',owner=owner,completed=completed,batch_size=n,seconds=seconds,keys=[t['key'] for t in group])),flush=True)
        update('completed',load_seconds=load_seconds)
    except BaseException as error:
        update('failed',error=repr(error))
        for task in outstanding.values():
            try:c.request('/fail',dict(owner=owner,key=task['key'],error=repr(error)))
            except Exception:pass
        raise
    finally:
        if backend is not None:backend.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['worker']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--url',default='http://172.17.217.107:18879');p.add_argument('--token-file',type=Path,required=True)
    p.add_argument('--host',choices=['a800_0','a800_1'],required=True);p.add_argument('--gpu',type=int,choices=[0,1],required=True)
    p.add_argument('--slot',type=int,choices=[0],default=0);p.add_argument('--batch-size',type=int,choices=[1,2,4,8,12],required=True)
    worker(p.parse_args())
