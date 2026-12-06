from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.metadata
import os
from pathlib import Path
import sys
import threading
import time
from .common import *
from .batching import BatchBroker, PreservedTrace


def official():
    sys.path.insert(0,str(SOURCE/'scripts'))
    import edival_scoring as old
    return old


class TaskOutput:
    """Thread-local capture of swallowed upstream component errors."""
    def __init__(self,stream): self.stream=stream;self.local=threading.local();self.mutex=threading.Lock()
    def bind(self):self.local.errors=[];self.local.pending=''
    def write(self,text):
        # Preserve diagnostics but suppress chatty normal upstream output.
        pending=getattr(self.local,'pending','')+text
        while '\n' in pending:
            line,pending=pending.split('\n',1)
            if line.startswith(('Error ', 'Warning: DINOv3 masked background similarity failed')):
                if hasattr(self.local,'errors'):self.local.errors.append(line)
                with self.mutex:self.stream.write(line+'\n');self.stream.flush()
        self.local.pending=pending
        return len(text)
    def flush(self):self.stream.flush()
    def __getattr__(self,key):return getattr(self.stream,key)


class Judge:
    def __init__(self,m,root,gpu,concurrency):
        import torch
        if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or torch.cuda.device_count()!=1:
            raise RuntimeError('Exactly the assigned physical GPU must be visible')
        self.m,self.root,self.gpu,self.concurrency=m,Path(root),gpu,concurrency
        old=official();old.verify_official(Path(m['official_source']))
        sys.path.insert(0,m['official_source'])
        from detector import instruction_detector as inst
        from vllm import LLM
        self.inst=inst;self.gd=old.GroundingClient(self.root,0,gpu)
        self.gd_lock=threading.Lock()
        def predict(*args,**kwargs):
            with self.gd_lock:return self.gd.predict(*args,**kwargs)
        inst.predict=predict
        started=time.monotonic()
        self.llm=LLM(model=str(Path(m['model_root'])/'Qwen2-VL-7B-Instruct'),trust_remote_code=True,
            max_model_len=2048,limit_mm_per_prompt={'image':2},gpu_memory_utilization=.5,
            tensor_parallel_size=1,dtype='bfloat16',enforce_eager=True,seed=0)
        self.load_seconds=time.monotonic()-started
        self.original_stdout=sys.stdout;self.stream=TaskOutput(sys.stdout);sys.stdout=self.stream
        self.broker=None

    def start(self,concurrency,folder):
        if self.broker is not None:self.broker.close()
        self.concurrency=concurrency;self.broker=BatchBroker(self.llm,concurrency,folder)

    def evaluate(self,r,folder,reference=False):
        key=f"{r['sid']}__{r.get('condition','native')}";folder=Path(folder)
        p=folder/'results'/f'{key}.json'
        with lock(folder,key):
            if p.exists():
                result=read(p)
                if result['status']!='passed' or result['input_identity']!=r['input_identity']:
                    raise RuntimeError('Existing IF result identity/status differs')
                return result
            state=folder/'started'/f'{key}.json'
            if not state.exists():write(state,dict(key=key,input_identity=r['input_identity'],started_at=now()))
            trace=PreservedTrace(self.broker,folder,key);self.stream.bind();start=time.monotonic()
            try:
                a=r['annotation']
                score,reason=self.inst.evaluate_instruction_following(str(actual(r['previous']['path'])),str(actual(r['target']['path'])),
                    formatted_instruction=a['format_instruction'],instruction=a['instruction'],task_type=a['task_type'],
                    grounding_model=self.gd,vlm_model=trace,output_reason=True)
                errors=trace.errors+getattr(self.stream.local,'errors',[])
                if errors:raise RuntimeError('Upstream component failure: '+str(errors))
                if score not in (0,1):raise ValueError('Official IF must be 0 or 1')
                result=dict(status='passed',stage='if',key=r.get('key',key),input_identity=r['input_identity'],
                    score=score,reason=reason,calls=trace.calls,runtime=runtime_identity(),seconds=time.monotonic()-start,completed_at=now(),
                    annotation_identity=identity(a),source=r['previous'],target=r['target'])
                write(p,result);return result
            except BaseException as exc:
                failure=folder/'failures'/f'{key}.json'
                if not failure.exists():write(failure,dict(status='unresolved' if 'UNRESOLVED' in str(exc) else 'failed',
                    key=r.get('key',key),input_identity=r['input_identity'],error=f'{type(exc).__name__}: {exc}',
                    calls=trace.calls,trace_errors=trace.errors,upstream_errors=getattr(self.stream.local,'errors',[]),at=now()))
                raise

    def run(self,rows,folder,concurrency):
        self.start(concurrency,Path(folder)/'model');start=time.monotonic()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures={pool.submit(self.evaluate,r,folder):r for r in rows};results=[]
            for f in as_completed(futures):results.append(f.result())
        elapsed=time.monotonic()-start
        result=dict(seconds=elapsed,images=len(rows),images_per_hour=len(rows)*3600/elapsed,
            requests=sum(len(r['calls']) for r in results),batch_events=list(self.broker.events),
            results=sorted(results,key=lambda r:r['key']))
        result['requests_per_second']=result['requests']/elapsed
        return result

    def close(self):
        if self.broker:self.broker.close();self.broker=None
        sys.stdout=self.original_stdout
        self.gd.close()


def score_if(args,m):
    config=read(args.output/'production'/f'card_{args.shard}.json')
    assert config['status']=='passed' and config['manifest_sha256']==sha(args.output/'manifest.json')
    from .compatibility import acceptance_policy
    policy=acceptance_policy(args.output)
    if config.get('acceptance_policy')!=policy:raise RuntimeError('Production policy binding differs')
    if sha(config['selection']['path'])!=config['selection']['sha256']:raise RuntimeError('Selection binding differs')
    b=config['concurrency'];rows=records_for(m,args.shard,args.pilot)
    selected=[]
    for r in rows:
        check_record(r)
        p=result_path(args.output,'if',r)
        if p.exists():assert read(p)['input_identity']==r['input_identity'];continue
        selected.append(r)
    if not selected:return
    folder=args.output/'work'/f'if_shard_{args.shard}'
    folder.mkdir(parents=True,exist_ok=True)
    # GroundingClient reads only official_source and model_root from this manifest.
    if not (folder/'manifest.json').exists():write(folder/'manifest.json',dict(official_source=m['official_source'],model_root=m['model_root']))
    judge=Judge(m,folder,args.gpu,b)
    progress=args.output/'progress'/f'if_{args.shard}.json';done=0
    try:
        judge.start(b,folder/'model')
        with ThreadPoolExecutor(max_workers=b) as pool:
            futures={pool.submit(judge.evaluate,r,folder):r for r in selected}
            for f in as_completed(futures):
                r=futures[f];value=f.result();p=result_path(args.output,'if',r)
                # Publish only this exact first observed record.
                if not p.exists():write(p,value)
                done+=1
                write(progress,dict(state='running',done=done,selected=len(selected),concurrency=b,at=now()),replace=True)
        write(progress,dict(state='completed',done=done,selected=len(selected),concurrency=b,at=now()),replace=True)
    finally:judge.close()


def score_cc(args,m):
    import torch
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu) or torch.cuda.device_count()!=1:
        raise RuntimeError('Exactly the assigned physical GPU must be visible')
    old=official();old.verify_official(Path(m['official_source']));sys.path.insert(0,m['official_source'])
    from transformers import AutoImageProcessor,AutoModel
    from detector import consistency_detector as cc
    from detector.utils import _make_json_serializable
    from groundingdino.util.inference import load_model
    models=Path(m['model_root'])
    old.local_loader(AutoImageProcessor,{'facebook/dinov3-vitb16-pretrain-lvd1689m':models/'DINOv3-ViT-B-16'})
    old.local_loader(AutoModel,{'facebook/dinov3-vitb16-pretrain-lvd1689m':models/'DINOv3-ViT-B-16'})
    gd=load_model(str(models/'GroundingDINO-SwinT-OGC/GroundingDINO_SwinT_OGC.local.py'),
        str(models/'GroundingDINO-SwinT-OGC/groundingdino_swint_ogc.pth'),device='cuda')
    dino=cc.load_consistency_model(device='cuda')
    stream=TaskOutput(sys.stdout);original=sys.stdout;sys.stdout=stream
    progress=args.output/'progress'/f'cc_{args.shard}.json';done=0
    try:
        for r in records_for(m,args.shard,args.pilot):
            with lock(args.output,'cc:'+r['key']):
                p=result_path(args.output,'cc',r)
                if p.exists():assert read(p)['input_identity']==r['input_identity'];continue
                check_record(r);stream.bind();a=r['annotation'];start=time.monotonic()
                try:
                    if a['eval_bg_consistency']:
                        with torch.inference_mode():
                            obj,bg=cc.evaluate_consistency(str(actual(r['original']['path'])),str(actual(r['target']['path'])),
                                a['unchanged_objects'],a['all_objects'],grounding_model=gd,dinov3_model=dino)
                        values=dict(object_dinov3_consistency_mean=obj['object_dinov3_consistency_mean'],
                            object_l1_consistency_mean=obj['object_l1_consistency_mean'],
                            background_l1_consistency=bg['bg_l1_consistency'],
                            background_dinov3_consistency=bg.get('bg_dinov3_masked_similarity'))
                        status='passed'
                    else:values={k:None for k in CC_KEYS};obj=bg=None;status='not_applicable'
                    if stream.local.errors:raise RuntimeError(str(stream.local.errors))
                    value=_make_json_serializable(dict(status=status,stage='cc',key=r['key'],
                        input_identity=r['input_identity'],values=values,object_details=obj,bg_details=bg,
                        runtime=runtime_identity(),null_reason={k:('official_gate' if not a['eval_bg_consistency'] else 'no_comparable_region')
                                     for k,v in values.items() if v is None},
                        original=r['original'],target=r['target'],annotation_identity=identity(a),
                        seconds=time.monotonic()-start,completed_at=now()))
                    old.finite(value);write(p,value)
                except BaseException as exc:
                    failure=args.output/'failures/cc'/filename(r)
                    if not failure.exists():write(failure,dict(status='failed',key=r['key'],
                        input_identity=r['input_identity'],error=f'{type(exc).__name__}: {exc}',at=now()))
                    raise
            done+=1;write(progress,dict(state='running',done=done,at=now()),replace=True)
        write(progress,dict(state='completed',done=done,at=now()),replace=True)
    finally:sys.stdout=original


def score(args):
    m=manifest(args.output)
    if not 0<=args.shard<4 or args.gpu!=args.shard%2:raise ValueError('Invalid host/card shard assignment')
    with lock(args.output,f'worker:{args.stage}:{args.shard}'):
        if args.stage=='if':score_if(args,m)
        else:score_cc(args,m)
