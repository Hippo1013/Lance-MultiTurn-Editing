#!/usr/bin/env python3
"""Compare one versus two or four isolated model workers on one physical GPU.

All benchmark images are separately identified; formal results are read-only.
Models load before the timed barrier. Every generated PNG/receipt is saved first.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from lance_mice.global_intervention import read,write,sha,verify_inputs,validate_metadata


def assigned_cases(cases,concurrency,slot):
    if concurrency not in (1,2,4) or not 0<=slot<concurrency:
        raise ValueError('Invalid concurrency or slot')
    return cases[slot::concurrency]


def worker(args):
    from PIL import Image
    from lance_mice.backend import OmniBackend
    from lance_mice.settings import Settings
    from lance_mice.images import image_hash
    plan=read(args.output/'plan.json'); formal=read(args.formal_root/'plan.json')
    run=args.output/f'c{args.concurrency}'; dest=run/f'worker{args.slot}';dest.mkdir(exist_ok=False)
    cases=assigned_cases(plan['cases'],args.concurrency,args.slot)
    settings=formal['config']['settings']; backend=None; rows=[];tick=time.monotonic()
    try:
        backend=OmniBackend(Path('/home/chs/model/Lance'),Settings(**{**settings,'cfg_interval':tuple(settings['cfg_interval'])}),
                            audit=True,pipeline_class='lance_mice.semantic_pipeline.SemanticLancePipeline')
        write(dest/'ready.json',dict(pid=os.getpid(),load_seconds=time.monotonic()-tick,time=time.time()))
        while not (run/'start.json').exists():time.sleep(.05)
        started=time.monotonic()
        for case in cases:
            entry=formal['sessions'][case['id']]; source=Path(entry['folder']);verify_inputs(source,entry)
            images=[Image.open(source/name).convert('RGB') for name in ['turn_0_input.png','turn_1.png','turn_2.png']]
            out=dest/case['key'].replace(':','_');out.mkdir(exist_ok=False)
            write(out/'request.json',case);tick=time.monotonic()
            image,meta=backend.edit(entry['session_id'],images,entry['instructions'],end_session=True,
                                    intervention=dict(objects=formal['config']['conditions'][case['condition']],alpha=2))
            seconds=time.monotonic()-tick
            image.save(out/'output.png')
            receipt=dict(key=case['key'],seconds=seconds,backend=meta,output_hash=image_hash(image),png_sha256=sha(out/'output.png'))
            write(out/'receipt.json',receipt)
            with Image.open(out/'output.png') as decoded:
                decoded.load();assert image_hash(decoded.convert('RGB'))==receipt['output_hash']
            stats=validate_metadata(read(out/'receipt.json')['backend'],entry,formal['config']['conditions'][case['condition']])
            assert receipt['output_hash']==case['expected_rgb_hash'],f"RGB difference: {case['key']}"
            row=dict(key=case['key'],seconds=seconds,output_hash=receipt['output_hash'],receipt_sha256=sha(out/'receipt.json'),**stats)
            rows.append(row)
            print(json.dumps(dict(event='benchmark_result',concurrency=args.concurrency,slot=args.slot,**row)),flush=True)
        write(dest/'completion.json',dict(status='passed',records=rows,elapsed_seconds=time.monotonic()-started))
    except BaseException as error:
        write(dest/'failure.json',dict(error=repr(error),records=rows,time=time.time()))
        raise
    finally:
        if backend is not None:backend.close()


def execute(args):
    formal=read(args.formal_root/'plan.json'); args.output.mkdir(parents=True,exist_ok=False)
    cases=[]
    for sid,condition in [('0','T1_a2'),('0','T2_a2'),('2','I0_a2'),('2','I2_a2')]:
        source=args.formal_root/'hosts/a800_0/run'/condition/'edival'/sid
        receipt=read(source/'turn_3.json')
        cases.append(dict(id=sid,condition=condition,key=f'{sid}:3:{condition}',expected_rgb_hash=receipt['output_hash'],
                          source_receipt_sha256=sha(source/'turn_3.json'),source_png_sha256=sha(source/'turn_3.png')))
    write(args.output/'plan.json',dict(cases=cases,physical_gpu=args.gpu,formal_plan_sha256=sha(args.formal_root/'plan.json'),
                                      scope='engineering performance only; never commit benchmark outputs to formal queue',time=time.time()))
    runtime=Path(__file__).resolve().parents[1];results={}
    for concurrency in (1,args.parallel):
        run=args.output/f'c{concurrency}';run.mkdir(exist_ok=False);children=[];samples=[]
        for slot in range(concurrency):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(args.gpu),LANCE_AUDIT_ALL_LAYERS='1',PYTHONPATH=str(runtime/'src'),
                     PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
            log=(run/f'worker{slot}.log').open('x')
            cmd=[sys.executable,str(Path(__file__).resolve()),'worker','--formal-root',str(args.formal_root),'--output',str(args.output),
                 '--concurrency',str(concurrency),'--slot',str(slot),'--gpu',str(args.gpu)]
            children.append((subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True),log))
        start=None;wall_start=time.monotonic();failure=None
        try:
            while True:
                now=time.monotonic()
                ready=all((run/f'worker{s}/ready.json').exists() for s in range(concurrency))
                if ready and start is None:
                    start=now;write(run/'start.json',dict(monotonic=now,time=time.time()))
                    print(json.dumps(dict(event='timed_generation_started',concurrency=concurrency)),flush=True)
                gpu=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
                mem,util=map(int,gpu.split(','));samples.append(dict(elapsed=now-wall_start,memory_mib=mem,utilization=util,timed=start is not None))
                failed=[p.returncode for p,_ in children if p.poll() not in (None,0)]
                if failed:failure=f'Worker failure: {failed}';break
                if all((run/f'worker{s}/completion.json').exists() for s in range(concurrency)):
                    elapsed=time.monotonic()-start;break
                if now-wall_start>1200:failure='Benchmark timeout';break
                time.sleep(1)
            if failure:raise RuntimeError(failure)
            for p,log in children:
                assert p.wait(timeout=120)==0;log.close()
            records=[row for s in range(concurrency) for row in read(run/f'worker{s}/completion.json')['records']]
            assert len(records)==4 and {r['key'] for r in records}=={c['key'] for c in cases}
            result=dict(status='passed',concurrency=concurrency,timed_seconds=elapsed,samples_per_hour=4/elapsed*3600,
                        peak_memory_mib=max(s['memory_mib'] for s in samples),mean_gpu_utilization=sum(s['utilization'] for s in samples if s['timed'])/sum(s['timed'] for s in samples),
                        records=records,samples=samples)
            write(run/'validation.json',result);results[str(concurrency)]={k:v for k,v in result.items() if k not in ('records','samples')}
            print(json.dumps(results[str(concurrency)]),flush=True)
        except BaseException as error:
            write(run/'failure.json',dict(error=repr(error),samples=samples,time=time.time()))
            for p,log in children:
                if p.poll() is None:p.terminate()
            for p,log in children:
                try:p.wait(timeout=120)
                except subprocess.TimeoutExpired:pass
                log.close()
            raise
    ratio=results[str(args.parallel)]['samples_per_hour']/results['1']['samples_per_hour']
    result=dict(status='passed',results=results,throughput_ratio=ratio,parallel_workers=args.parallel,all_parallel_rgb_exact=True,
                switch_recommended=ratio>1.0,criterion='independent workers stable, exact RGB, all audits, measured throughput greater than serial',time=time.time())
    write(args.output/'validation.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['execute','worker'])
    p.add_argument('--formal-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0);p.add_argument('--parallel',type=int,choices=[2,4],default=4);p.add_argument('--concurrency',type=int,choices=[1,2,4],default=1);p.add_argument('--slot',type=int,default=0)
    a=p.parse_args();globals()[a.action](a)
