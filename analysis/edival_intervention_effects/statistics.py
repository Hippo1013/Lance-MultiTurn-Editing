"""Session-paired statistics with one shared original-image cluster bootstrap."""
from __future__ import annotations
from collections import Counter,defaultdict
import csv
from pathlib import Path
import numpy as np
from .common import *


def summarize(values,weights=None):
    x=np.asarray(values,dtype=float);valid=np.isfinite(x)
    result=dict(n=int(valid.sum()),mean=float(x[valid].mean()) if valid.any() else None)
    if weights is not None and valid.any():
        numerator=weights[:,valid]@x[valid];denominator=weights[:,valid].sum(axis=1)
        samples=numerator[denominator>0]/denominator[denominator>0]
        result['ci95']=[float(v) for v in np.quantile(samples,[.025,.975])] if len(samples) else None
    else:result['ci95']=None
    return result


def cluster_weights(groups,reps=5000,seed=20261019):
    unique,inverse=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(seed)
    draws=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=reps)
    return draws[:,inverse]


def paired_rows(root,m,partial=False):
    rows=[];status=Counter()
    for r in m['records']:
        x=dict(sid=r['sid'],condition=r['condition'],key=r['key'],group=r['group'],
            task_type=r['annotation']['task_type'],producer=r['producer'],generation_batch=r['generation_batch'],
            shard=r['shard'],baseline_if=r['baseline_if'],baseline_cc=r['baseline_cc'])
        for stage in ('pixels','if','cc'):
            p=result_path(root,stage,r)
            if not p.exists():
                x[stage+'_status']='missing';status[stage+':missing']+=1
                if not partial:raise ValueError(f'Missing {stage}: {r["key"]}')
                continue
            a=read(p);assert a['input_identity']==r['input_identity']
            x[stage+'_status']=a['status'];status[stage+':'+a['status']]+=1
            if stage=='pixels':x['mae']=a['mae']
            elif stage=='if':x['if_score']=a['score']
            else:x['cc']=a['values']
        rows.append(x)
    return rows,dict(status)


def condition_summary(rows,weights):
    mae=np.array([r.get('mae',np.nan) for r in rows],float)
    old=np.array([r['baseline_if'] for r in rows],float)
    new=np.array([r.get('if_score',np.nan) for r in rows],float)
    valid=np.isfinite(new)&np.isfinite(old);d=np.where(valid,(new-old)*100,np.nan)
    transitions={f'{a}{b}':int(np.sum(valid&(old==a)&(new==b))) for a in (0,1) for b in (0,1)}
    repair=np.where(valid&(old==0),new,np.nan)
    damage=np.where(valid&(old==1),1-new,np.nan)
    result=dict(count=len(rows),mae=summarize(mae,weights),if_baseline=summarize(np.where(valid,old,np.nan),weights),
        if_intervention=summarize(np.where(valid,new,np.nan),weights),delta_if_pp=summarize(d,weights),
        transitions=transitions,repair_rate=summarize(repair,weights),damage_rate=summarize(damage,weights),cc={})
    finite=mae[np.isfinite(mae)]
    result['mae'].update(median=float(np.median(finite)) if len(finite) else None,
                         p90=float(np.quantile(finite,.9)) if len(finite) else None)
    result['mae_by_transition']={}
    for a in (0,1):
        for b in (0,1):
            values=mae[valid&(old==a)&(new==b)]
            result['mae_by_transition'][f'{a}{b}']=dict(**summarize(values),
                median=float(np.median(values)) if len(values) else None,
                p90=float(np.quantile(values,.9)) if len(values) else None)
    for k in CC_KEYS:
        a=np.array([r['baseline_cc'][k] if r['baseline_cc'][k] is not None else np.nan for r in rows],float)
        b=np.array([r.get('cc',{}).get(k) if r.get('cc',{}).get(k) is not None else np.nan for r in rows],float)
        av=np.isfinite(a);bv=np.isfinite(b);paired=av&bv
        result['cc'][k]=dict(paired=int(paired.sum()),baseline_only=int((av&~bv).sum()),
            intervention_only=int((bv&~av).sum()),neither=int((~av&~bv).sum()),
            baseline=summarize(np.where(paired,a,np.nan),weights),
            intervention=summarize(np.where(paired,b,np.nan),weights),
            delta=summarize(np.where(paired,b-a,np.nan),weights))
    assert sum(transitions.values())==int(valid.sum())
    if valid.any():assert abs(result['delta_if_pp']['mean']-(transitions['01']-transitions['10'])*100/valid.sum())<1e-10
    return result


def aggregate(args):
    m=manifest(args.output);rows,status=paired_rows(args.output,m)
    baselines=sorted(m['baselines'],key=lambda r:int(r['sid']));sids=[r['sid'] for r in baselines]
    weights=cluster_weights([r['group'] for r in baselines])
    indexed={(r['sid'],r['condition']):r for r in rows}
    conditions={};subgroups={}
    for condition in CONDITIONS:
        ordered=[indexed[(sid,condition)] for sid in sids]
        conditions[condition]=condition_summary(ordered,weights)
        for field in ('task_type','producer','generation_batch'):
            subgroups.setdefault(field,{})[condition]={}
            for value in sorted({r[field] for r in ordered},key=str):
                ids=[i for i,r in enumerate(ordered) if r[field]==value]
                subgroups[field][condition][str(value)]=condition_summary([ordered[i] for i in ids],weights[:,ids])
    common={}
    for metric in ('if',)+CC_KEYS:
        ids=[]
        for i,sid in enumerate(sids):
            rs=[indexed[(sid,c)] for c in CONDITIONS]
            if metric=='if':ok=all(r.get('if_score') in (0,1) and r['baseline_if'] in (0,1) for r in rs)
            else:ok=all(r.get('cc',{}).get(metric) is not None and r['baseline_cc'][metric] is not None for r in rs)
            if ok:ids.append(i)
        common[metric]=dict(n=len(ids),conditions={})
        for c in CONDITIONS:
            rs=[indexed[(sids[i],c)] for i in ids]
            if metric=='if':v=[(r['if_score']-r['baseline_if'])*100 for r in rs]
            else:v=[r['cc'][metric]-r['baseline_cc'][metric] for r in rs]
            common[metric]['conditions'][c]=summarize(v,weights[:,ids])
    cases=[]
    for c in CONDITIONS:
        rs=[r for r in rows if r['condition']==c]
        for a in (0,1):
            for b in (0,1):
                group=[r for r in rs if r['baseline_if']==a and r.get('if_score')==b]
                if group:
                    median=float(np.median([r['mae'] for r in group]))
                    selected=min(group,key=lambda r:(abs(r['mae']-median),int(r['sid'])))
                    cases.append(dict(condition=c,reason=f'IF_{a}{b}_median_mae',key=selected['key']))
        selected=min(rs,key=lambda r:(-r['mae'],int(r['sid'])))
        cases.append(dict(condition=c,reason='maximum_mae',key=selected['key']))
    summary=dict(status='passed',at=now(),manifest_sha256=sha(args.output/'manifest.json'),
        conditions=conditions,status_counts=status,subgroups=subgroups,common_valid=common,
        bootstrap=dict(reps=5000,seed=20261019,groups=len({r['group'] for r in baselines}),
                       shared_resamples=True,unit='original RGB hash; all sessions in sampled group'),cases=cases)
    if len(CONDITIONS)>7:
        from .local import augment
        augment(args.output,m,summary,rows,weights)
    out=args.output/'summary';out.mkdir(parents=True,exist_ok=False)
    write(out/'summary.json',summary);write(out/'paired_rows.json',rows)
    fields=['sid','condition','task_type','producer','generation_batch','mae','baseline_if','if_score']
    with (out/'paired_rows.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields+['baseline_'+k for k in CC_KEYS]+list(CC_KEYS))
        writer.writeheader()
        for r in rows:writer.writerow({**{k:r.get(k) for k in fields},
            **{'baseline_'+k:r['baseline_cc'][k] for k in CC_KEYS},**r['cc']})
    from .report import publish
    publish(args.output,m,summary,rows)
