#!/usr/bin/env python3
"""GPU engineering controls with fixed synthetic focus, not VLM-selected regions.

Uses untouched baseline histories, identical input/seed/focus across strengths.
These outputs are qualification evidence and never enter the formal groups.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PROJECT/'src'),str(PROJECT/'scripts')]
import quality_focus as experiment
from lance_mice.focus import resolve_focus, require
from lance_mice.backend import OmniBackend
from lance_mice.images import image_hash
from lance_mice.runner import write_json
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dataset',type=Path,default=experiment.baseline.DATASET)
    p.add_argument('--model',type=Path,default=experiment.baseline.ROOT/'model/Lance')
    p.add_argument('--baseline',type=Path,default=experiment.baseline.ROOT/'exp0_attention/Lance-infer-on-EdiVal/outputs/quality_baseline_20261029_v1/hosts/a800_0/gpu0/results')
    p.add_argument('--case',action='append',help='session_id@turn; defaults cover long history, numbering and background')
    p.add_argument('--query-chunk',type=int,choices=(64,256),default=256)
    args=p.parse_args()
    require(not args.output.exists(),'Qualification requires a fresh output directory')
    data=experiment.baseline.load_dataset(args.dataset)
    by_id={s['session_id']:s for s in data['samples']}
    cases=args.case or ['lme/lme-0002@1','lme/lme-0002@10','weave/weave-023@5','i2ebench/i2e-BGReplacement-0032_jpg@1']
    write_json(args.output/'plan.json',dict(cases=cases,source=experiment.source_identity(),
        script_sha256=experiment.baseline.sha(Path(__file__)),dataset_fingerprint=data['fingerprint'],
        focus_origin='synthetic center box plus complete current instruction; engineering only',
        query_chunk=args.query_chunk,conditions=['alpha1-bypass','alpha1-recompute','alpha5','alpha10']))
    start=time.perf_counter()
    backend=OmniBackend(args.model,experiment.SETTINGS,audit=True,pipeline_class='lance_mice.focus_pipeline.FocusQualityPipeline')
    load_seconds=time.perf_counter()-start
    reports=[]
    try:
        for case in cases:
            sid,number=case.rsplit('@',1);t=int(number);item=by_id[sid]
            images=[]
            paths=[args.dataset/item['source_image']]+[args.baseline/sid/f'turn_{i}.png' for i in range(1,t)]
            for path in paths:
                with Image.open(path) as im:images.append(im.convert('RGB'))
            instruction=item['instructions'][:t]
            fixed=resolve_focus(dict(images=[dict(image_id=f'I{t-1}',boxes=[[250,250,750,750]],reason='engineering center box')],
                texts=[dict(instruction_id=f'T{t}',spans=[dict(quote=instruction[-1],occurrence=1)])]),instruction)
            expected=experiment.baseline.read(args.baseline/sid/f'turn_{t}.json')
            require(expected['input_hashes']==[image_hash(im) for im in images],'Baseline fixed history changed')
            with Image.open(args.baseline/sid/f'turn_{t}.png') as im:reference=np.asarray(im.convert('RGB')).astype(np.int16)
            for label,alpha,recompute in [('alpha1-bypass',1.,False),('alpha1-recompute',1.,True),('alpha5',5.,False),('alpha10',10.,False)]:
                before=time.perf_counter()
                image,metadata=backend.edit(sid,images,instruction,end_session=True,
                    intervention=dict(focus=fixed,alpha=alpha,recompute_noop=recompute,query_chunk=args.query_chunk))
                report=dict(case=case,condition=label,seconds=time.perf_counter()-before,metadata=metadata,
                            output_hash=image_hash(image),reference_hash=expected['output_hash'])
                delta=np.abs(np.asarray(image).astype(np.int16)-reference)
                report.update(rgb_mae=float(delta.mean()),rgb_max_error=int(delta.max()))
                directory=args.output/label/sid
                directory.mkdir(parents=True,exist_ok=True)
                image.save(directory/f'turn_{t}.png')
                write_json(directory/f'turn_{t}.json',report)
                if label=='alpha1-bypass':require(report['output_hash']==report['reference_hash'],'Alpha=1 changed baseline RGB')
                reports.append(report)
                print(json.dumps({k:v for k,v in report.items() if k!='metadata'}),flush=True)
    finally:
        backend.close()
    write_json(args.output/'validation.json',dict(status='passed',model_load_seconds=load_seconds,
        outputs=len(reports),rows=[{k:v for k,v in row.items() if k!='metadata'} for row in reports]))


if __name__=='__main__':main()
