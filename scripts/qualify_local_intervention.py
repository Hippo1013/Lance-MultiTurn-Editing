#!/usr/bin/env python3
"""Owned-card B1/B12 engineering comparison, never admitted as formal generation."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import numpy as np
from PIL import Image
from lance_mice.global_intervention import read,write,sha,verify_inputs,validate_metadata
from lance_mice.local_intervention import SCOPES,conditions

def run(a):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from analysis.edival_intervention_effects.manage import release,restore
    from lance_mice.backend import OmniBackend,history_payload,find_history_metadata
    from lance_mice.settings import Settings
    project=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal')
    old=project/'outputs/interventions/edival_global_t3_a2_v1'
    plan=read(old/'plan.json');settings=Settings(**{**plan['config']['settings'],'cfg_interval':tuple(plan['config']['settings']['cfg_interval'])})
    root=a.root/f'card_{a.card}';root.mkdir(parents=True,exist_ok=False)
    temporary=Path(subprocess.check_output(['mktemp','-d','/tmp/umm-local-engineering.XXXXXX'],text=True).strip())
    os.environ.setdefault('TMUX_TMPDIR',os.environ.get('TMPDIR','/tmp'))
    os.environ.update(TMPDIR=str(temporary),XDG_CACHE_HOME=str(temporary/'cache'),VLLM_CACHE_ROOT=str(temporary/'vllm'),
        TORCHINDUCTOR_CACHE_DIR=str(temporary/'inductor'),TRITON_CACHE_DIR=str(temporary/'triton'),
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
    host=f'a800_{a.card//2}';gpu=a.card%2;backend=None;released=False;result=dict(status='running',card=a.card,hostname=socket.gethostname())
    runtime=Path(__file__).resolve().parents[1]
    write(root/'source.json',dict(files={str(p.relative_to(runtime)):sha(p) for p in runtime.rglob('*.py') if '__pycache__' not in p.parts}))
    try:
        release(gpu);released=True
        start=time.monotonic()
        backend=OmniBackend(Path('/home/chs/model/Lance'),settings,audit=True,pipeline_class='lance_mice.packed_pipeline.PackedLancePipeline')
        result['load_seconds']=time.monotonic()-start;comparisons=[]
        for scope_index,scope in enumerate(SCOPES):
            if scope_index%4!=a.card:continue
            specs=[(sid,c,spec) for sid in ('0','2') for c,spec in conditions().items() if c.startswith(scope+'_')][:12]
            payloads=[];singles=[];timing=time.monotonic()
            for i,(sid,c,spec) in enumerate(specs):
                entry=plan['sessions'][sid]
                folder=Path(entry['folder']) if host=='a800_0' else old/'inputs/edival'/sid
                verify_inputs(folder,entry)
                images=[Image.open(folder/n).convert('RGB') for n in ('turn_0_input.png','turn_1.png','turn_2.png')]
                payloads.append(history_payload(entry['session_id'],images,entry['instructions'],settings,audit=True,end_session=True,intervention=spec))
                image,meta=backend.edit(entry['session_id'],images,entry['instructions'],end_session=True,intervention=spec)
                out=root/scope/'b1';out.mkdir(parents=True,exist_ok=True);image.save(out/f'{i}.png')
                write(out/f'{i}.json',meta);validate_metadata(meta,entry,spec);singles.append(image)
                write(root/'progress.json',dict(scope=scope,b1_completed=i+1,time=time.time()),replace=True)
            b1_seconds=time.monotonic()-timing
            wave=root/scope/'b12';wave.mkdir();tick=time.monotonic()
            payload=dict(prompt=payloads[0]['prompt'],modalities=['image'],multi_modal_data=dict(image=[im for p in payloads for im in p['multi_modal_data']['image']]),
                extra_args=dict(lance_batch=dict(histories=[p['extra_args']['lance_history'] for p in payloads],output_directory=str(wave))))
            params=copy.deepcopy(backend.engine.default_sampling_params_list);params[0].num_inference_steps=30
            params[0].seed=plan['sessions'][specs[0][0]]['seed']
            outputs=list(backend.engine.generate(payload,sampling_params_list=params,use_tqdm=False));assert len(outputs)==1
            batch=find_history_metadata(outputs[0],name='lance_batch');assert read(wave/'batch.receipt.json')==__import__('json').loads(__import__('json').dumps(batch))
            b12_seconds=time.monotonic()-tick;maes=[]
            for i,((sid,c,spec),record) in enumerate(zip(specs,batch['records'],strict=True)):
                validate_metadata(record['backend'],plan['sessions'][sid],spec)
                with Image.open(wave/f'{i}.png') as im:
                    mae=float(np.abs(np.asarray(im.convert('RGB'),dtype=np.int16)-np.asarray(singles[i],dtype=np.int16)).mean())
                maes.append(mae)
            # Conservative reuse of the largest accepted historical B12 measured MAE (1.083).
            comparisons.append(dict(scope=scope,b1_seconds=b1_seconds,b12_seconds=b12_seconds,mae=maes,
                status='passed' if max(maes)<=1.083 else 'fallback_b1',historical_b12_mae_upper=1.083,
                mask_isolation=batch['native_mask_poison_exact'],cross_request_isolation=batch['native_cross_request_exact']))
            assert batch['native_mask_poison_exact'] and batch['native_cross_request_exact']
        result.update(status='passed' if all(c['status']=='passed' for c in comparisons) else 'fallback_b1',comparisons=comparisons)
    except BaseException as e:
        result.update(status='failed',error=f'{type(e).__name__}: {e}');raise
    finally:
        if backend is not None:backend.close()
        # Engine children must be gone before restoration; preserve a failure rather than overlap burn.
        shutil.rmtree(temporary);result['temporary_removed']=True
        # CUDA contexts belong to this child until it exits; a CPU parent restores burn.
        write(root/'child_result.json',result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--card',type=int,choices=range(4),required=True)
    p.add_argument('--child',action='store_true');a=p.parse_args()
    if a.child:run(a)
    else:
        import sys
        cmd=[sys.executable,'-B',__file__,'--root',str(a.root),'--card',str(a.card),'--child']
        rc=subprocess.call(cmd)
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from analysis.edival_intervention_effects.manage import restore
        root=a.root/f'card_{a.card}'
        result=read(root/'child_result.json')
        try:result['burn']=restore(a.card%2,f'a800_{a.card//2}')
        except Exception as e:result.update(status='failed',burn=dict(status='failed',error=repr(e)))
        write(root/'qualification.json',result)
        raise SystemExit(rc if rc else 0 if result['status'] in ('passed','fallback_b1') else 1)
