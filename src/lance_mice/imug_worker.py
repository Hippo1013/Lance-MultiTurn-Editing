"""Persistent one-GPU IMUG job worker. No implicit reissue or result overwrite."""
from __future__ import annotations
import argparse
import copy
import json
import os
import platform
import time
import traceback
from pathlib import Path
from .imug_data import RUN, SETTINGS, read, write, sha, history_spec, load, validate_record

def run(a):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
    from PIL import Image,PngImagePlugin
    PngImagePlugin.MAX_TEXT_CHUNK=4*1024*1024
    from .backend import OmniBackend,find_history_metadata
    from .images import image_hash
    a.work.mkdir(parents=True,exist_ok=True);inbox=a.work/'inbox';inbox.mkdir(exist_ok=True)
    identity=read(a.root/'runtime_identity.json');fingerprint=identity['fingerprint']
    samples={s.session_id:s for s in load(a.data)}
    backend=None
    write(a.work/'status.json',dict(state='loading',pid=os.getpid(),gpu=a.gpu,time=time.time()),replace=True)
    try:
        tick=time.perf_counter()
        backend=OmniBackend(Path('/home/chs/model/Lance'),SETTINGS,pipeline_class='lance_mice.imug_pipeline.ImugPipeline')
        write(a.work/'model_ready.json',dict(pid=os.getpid(),gpu=a.gpu,load_seconds=time.perf_counter()-tick,fingerprint=fingerprint),replace=True)
        while not (a.work/'STOP').exists():
            pending=[p for p in sorted(inbox.glob('*.json')) if not p.with_suffix('.claim').exists()]
            if not pending:
                write(a.work/'status.json',dict(state='idle',pid=os.getpid(),time=time.time()),replace=True)
                time.sleep(2);continue
            p=pending[0];job=read(p)
            with p.with_suffix('.claim').open('x') as f:f.write(str(os.getpid()))
            if job['run_fingerprint']!=fingerprint:raise ValueError('Job/runtime mismatch')
            dest=Path(job['output_directory']).resolve()
            if not dest.is_relative_to(a.root.resolve()):raise ValueError('Output outside run')
            dest.mkdir(parents=True,exist_ok=False)
            write(a.work/'status.json',dict(state='running',job=str(p),output=str(dest),time=time.time()),replace=True)
            started=time.perf_counter()
            try:
                histories=[];images=[]
                for spec in job['requests']:
                    sample=samples[spec['session_id']];turn=spec['turn'];group=spec['group']
                    paths=[sample.image]+[Path(x) for x in spec['history_images']]
                    if len(paths)!=turn:raise ValueError('Missing real history')
                    ims=[]
                    for path in paths:
                        with Image.open(path) as im:ims.append(im.convert('RGB'))
                    hashes=[image_hash(im) for im in ims]
                    if spec.get('input_hashes') is not None and spec['input_hashes']!=hashes:raise ValueError('Frozen input hash')
                    h=history_spec(sample,group,turn,hashes);histories.append(h);images.extend(ims)
                payload=dict(prompt=histories[0]['instructions'][-1],modalities=['image'],multi_modal_data={'image':images},
                    extra_args={'imug_batch':dict(histories=histories,output_directory=str(dest),run_fingerprint=fingerprint,clear_cache=bool(job.get('clear_cache',False)))})
                params=copy.deepcopy(backend.engine.default_sampling_params_list)
                params[0].num_inference_steps=30;params[0].seed=histories[0]['seed']
                outs=list(backend.engine.generate(payload,sampling_params_list=params,use_tqdm=False))
                if len(outs)!=1:raise ValueError('Transport output count')
                transport=find_history_metadata(outs[0],'imug_batch')
                if transport['sha256']!=sha(dest/'batch.receipt.json'):raise ValueError('Receipt transport mismatch')
                ev=read(dest/'batch.receipt.json')
                for h,r in zip(histories,ev['records'],strict=True):
                    validate_record(r,h);path=dest/f"{r['index']}.png"
                    if sha(path)!=r['file_sha256']:raise ValueError('PNG file hash')
                    with Image.open(path) as im:
                        if image_hash(im)!=r['output_hash']:raise ValueError('PNG RGB hash')
                elapsed=time.perf_counter()-started
                verdict=dict(status='passed',batch_size=len(histories),end_to_end_seconds=elapsed,images_per_hour=len(histories)/elapsed*3600,
                    hostname=platform.node(),physical_gpu=a.gpu,worker_pid=os.getpid(),job=job,
                    receipt_sha256=sha(dest/'batch.receipt.json'),run_fingerprint=fingerprint,
                    peak_allocated_gib=ev['peak_allocated_bytes']/2**30,peak_reserved_gib=ev['peak_reserved_bytes']/2**30,
                    memory_margin_gib=(ev['total_gpu_bytes']-ev['peak_reserved_bytes'])/2**30)
                write(dest/'validation.json',verdict)
                print(json.dumps(dict(job_name=p.name,**verdict)),flush=True)
            except BaseException as e:
                write(dest/'worker_failure.json',dict(error=repr(e),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-started))
                print(traceback.format_exc(),flush=True)
                # An engine crash or unknown CUDA state is not safe to reuse.
                if 'out of memory' not in str(e).lower():raise
                raise
        write(a.work/'status.json',dict(state='stopped',time=time.time()),replace=True)
    except BaseException:
        write(a.work/'status.json',dict(state='failed',time=time.time(),traceback=traceback.format_exc()),replace=True)
        raise
    finally:
        if backend is not None:backend.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--work',type=Path,required=True)
    p.add_argument('--gpu',type=int,choices=[0,1],required=True)
    p.add_argument('--data',type=Path,default=Path('/home/chs/dataset/IMUG-Bench-Multi-Turn-Editing'))
    run(p.parse_args())

if __name__=='__main__':main()
