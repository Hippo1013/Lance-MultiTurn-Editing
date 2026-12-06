#!/usr/bin/env python3
"""Merge two preserved scoring manifests into a new final aggregate, without overwrites."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from lance_mice.edival_multipass import read, write, sha, PROTOCOL


def complete(base,rt):
    a=read(base/'scoring/manifest.json');b=read(base/'peer_host1/scoring_manifest.json')
    plan=read(base/'plan.json')
    if any(m['run_fingerprint']!=plan['fingerprint'] or m['inference_protocol']!=PROTOCOL for m in (a,b)):raise ValueError('Experiment identity mismatch')
    sessions=a['sessions']+b['sessions']
    if len(sessions)!=572 or len({x['index'] for x in sessions})!=572 or {str(x['index']) for x in sessions}!=set(plan['sessions']):raise ValueError('Global session coverage')
    audits=[]
    for k in range(4):
        p=base/f'formal/shard{k}/independent_audit.json';audit=read(p)
        if audit['status']!='passed' or (audit['sessions'],audit['turns'],audit['attention'])!=(143,429,429):raise ValueError('Independent host audit missing')
        audits.append(dict(shard=k,path=str(p),sha256=sha(p)))
    final=base/'final/scoring'
    if final.exists():raise ValueError('Final aggregate already exists')
    combined={**a,'sessions':sorted(sessions,key=lambda x:x['index']),'session_count':572,'turn_count':1716,
        'shards':a['shards']+b['shards'],'source_manifests':dict(host0_sha256=sha(base/'scoring/manifest.json'),host1_sha256=sha(base/'peer_host1/scoring_manifest.json'))}
    write(final/'manifest.json',combined,exclusive=True)
    for stage in ('if','metrics','hps'):
        d=final/'stages'/stage;d.mkdir(parents=True)
        src=base/'scoring/stages'/stage
        if {p.stem for p in src.glob('*.json')}!={str(x['index']) for x in sessions}:raise ValueError('Global score stage coverage')
        for path in src.glob('*.json'):os.link(path,d/path.name)
    sys.path.insert(0,str(rt/'scripts'))
    import edival_multipass_scoring as scorer
    scorer.aggregate(base/'final')
    results={}
    def metrics(output):
        ir=read(output/'results/multipass/image_rate.json');task=read(output/'results/multipass/task_rate.json');rows=[]
        for t in (1,2,3):
            data=task[str(t)];obj=data.get('object_dinov3_consistency',[]);bg=data.get('background_dinov3_consistency',[])
            avg=lambda xs:sum(xs)/len(xs) if xs else None
            cc=(avg(obj)+avg(bg))/2 if obj and bg else None
            cumul=sum(all(x[:t]) for x in ir.values())/len(ir)
            rows.append(dict(turn=t,marginal_if=sum(x[t-1] for x in ir.values())/len(ir),cumulative_if=cumul,
                cc=cc,object_cc=avg(obj),object_count=len(obj),background_cc=avg(bg),background_count=len(bg),
                hps=avg(data['human_preference_score']),plausibility=avg(data.get('plausibility',[])),aesthetics=avg(data.get('aesthetics',[])),O=(cc*cumul)**.5 if cc is not None else None))
        return rows
    results['multipass']=metrics(final)
    old=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal/outputs/sixrun_20261007/experiment/scoring')
    for label in ('bare','chat'):results[label]=metrics(old/f'edival_{label}')
    benchmarks={}
    for label,selection in [('host0',base/'engineering/selection.json'),('host1',base/'peer_host1/selection.json')]:
        sel=read(selection)
        benchmarks[label]=dict(selected_batch=sel['batch_size'],rows=[])
        for r in sel['rows']:
            v={k:x for k,x in r.items() if k not in ('pixel_differences',)}
            if r.get('status')=='passed':
                diffs=r['pixel_differences'];v['mae_mean']=sum(x['mae'] for x in diffs)/len(diffs);v['mae_max']=max(x['mae'] for x in diffs)
                v['p99_max']=max(x['p99'] for x in diffs);v['pixel_max']=max(x['maximum'] for x in diffs)
            benchmarks[label]['rows'].append(v)
    summary=dict(protocol=PROTOCOL,status='passed',sessions=572,turns=1716,attention=1716,
        metrics=results,benchmarks=benchmarks,independent_audits=audits,
        aggregate_validation_sha256=sha(final/'validation.json'),original_manifests=combined['source_manifests'])
    write(base/'final/result_summary.json',summary,exclusive=True)
    write(base/'final/completion.json',dict(state='completed',exit_code=0,sessions=572,turns=1716,attention=1716,
        summary_sha256=sha(base/'final/result_summary.json')),exclusive=True)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('independent_audits',)},ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True);a=p.parse_args();complete(a.base,a.runtime)
