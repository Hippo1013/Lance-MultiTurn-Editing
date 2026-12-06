#!/usr/bin/env python3
"""Seal engineering measurements and fixed-history numerical comparisons."""
import argparse
from pathlib import Path
from lance_mice.imug_data import read,write,sha
from imug_compare import compare

def immutable(path,value):
    if path.exists():
        if read(path)!=value:raise ValueError('Evidence changed: '+str(path))
    else:write(path,value)

def summarize(root,host):
    batches=[];comparisons=[]
    for revision in ('r3','r4','r5'):
        for validation in sorted((root/f'engineering/{revision}/batches').glob('*/validation.json')):
            v=read(validation);directory=validation.parent;receipt=read(directory/'batch.receipt.json')
            if v['status']!='passed' or sha(directory/'batch.receipt.json')!=v['receipt_sha256']:raise ValueError('Receipt identity')
            for r in receipt['records']:
                if sha(directory/f"{r['index']}.png")!=r['file_sha256']:raise ValueError('First image changed')
            groups={r['request']['group'] for r in receipt['records']};sizes={tuple(r['size']) for r in receipt['records']}
            if len(groups)!=1 or len(sizes)!=1:raise ValueError('Mixed engineering policy/shape')
            turns=[len(r['request']['instructions']) for r in receipt['records']]
            telemetry=list((directory.parents[1]/'telemetry').glob('gpu*_'+directory.name+'.json'))
            nv=read(telemetry[0]) if len(telemetry)==1 else None
            batches.append(dict(directory=str(directory),group=next(iter(groups)),size=list(next(iter(sizes))),
                physical_gpu=v.get('physical_gpu',0 if next(iter(groups))=='A' else 1),
                turns=turns,run_fingerprint=receipt['run_fingerprint'],receipt_sha256=v['receipt_sha256'],
                **{k:v[k] for k in ('batch_size','images_per_hour','end_to_end_seconds','peak_allocated_gib','peak_reserved_gib','memory_margin_gib')},
                nvml_min_free_gib=None if nv is None else nv['min_free_bytes']/2**30,
                nvml_start_observed=None if nv is None else nv['start_observed'],
                prefill_seconds=receipt['prefill_seconds'],denoise_seconds=receipt['denoise_seconds'],
                decode_write_seconds=receipt['decode_write_seconds'],audit=receipt['audit']))
    r5=root/'engineering/r5'
    references=sorted((r5/'batches').glob('paired_*_B1'))+sorted((r5/'batches').glob('rare_reference_*_B1'))
    for reference in references:
        if not (reference/'validation.json').exists():continue
        ref=read(reference/'batch.receipt.json')['records'][0]['request']
        for b in batches:
            candidate=Path(b['directory'])
            if b['group']!=ref['group'] or len(ref['instructions']) not in b['turns'] or candidate==reference or 'reference_' in candidate.name or candidate.name.startswith('paired_'):continue
            records=read(candidate/'batch.receipt.json')['records']
            if not any(r['request']==ref for r in records):continue
            pairs=compare(reference,candidate)
            output=r5/'comparisons_final'/f'{reference.name}__{candidate.parent.parent.name}_{candidate.name}.json'
            immutable(output,dict(status='measured',pairs=pairs,maximum_mae=max(pairs,key=lambda r:r['mae']),
                candidate_performance={**read(candidate/'validation.json'),'nvml_min_free_gib':b['nvml_min_free_gib']},reference_performance=read(reference/'validation.json')))
            comparisons.append(dict(path=str(output),sha256=sha(output),group=ref['group'],turn=len(ref['instructions']),
                candidate_batch=b['batch_size'],maximum_mae=max(p['mae'] for p in pairs)))
    qualifications={}
    for gpu in (0,1):
        work=r5/'workers'/f'gpu{gpu}'
        qualifications[str(gpu)]={name:read(work/(name+'.json')) if (work/(name+'.json')).exists() else None
            for name in ('qualification_main_receipt','qualification_extra_receipt','short_history_selection','second_round_selection')}
    first_equivalence=[]
    for a in batches:
        if a['group']!='A' or set(a['turns'])!={1}:continue
        name=Path(a['directory']).name
        opposite=name.replace('_A_','_B_')
        matching=[b for b in batches if b['group']=='B' and b['directory']==str(Path(a['directory']).with_name(opposite))]
        if not matching:continue
        ar=read(Path(a['directory'])/'batch.receipt.json')['records'];br=read(Path(matching[0]['directory'])/'batch.receipt.json')['records']
        checked=0
        for x,y in zip(ar,br,strict=True):
            for key in ('session_id','instructions','image_hashes','seed','settings','protocol'):
                if x['request'][key]!=y['request'][key]:raise ValueError('First-turn pairing')
            if x['file_sha256']!=y['file_sha256']:raise ValueError('First-turn A/B equality failed')
            checked+=1
        first_equivalence.append(dict(a=a['directory'],b=matching[0]['directory'],byte_equal=checked))
    complete=all(all(v is not None for v in q.values()) for q in qualifications.values())
    failures=[dict(path=str(p),error=read(p)['error'],png_count=len(list(p.parent.glob('*.png')))) for p in sorted((r5/'batches').glob('*/worker_failure.json'))]
    immutable(r5/'engineering_summary.json',dict(status='qualification_complete' if complete else 'incomplete',
        host=host,batches=batches,comparisons=comparisons,qualifications=qualifications,first_equivalence=first_equivalence,failures=failures,
        boundary='Engineering evidence only; formal batch adoption requires user review'))
    print(dict(status='qualification_complete' if complete else 'incomplete',batches=len(batches),comparisons=len(comparisons)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--host',choices=['a800_0','a800_1'],required=True);a=p.parse_args();summarize(a.root,a.host)
