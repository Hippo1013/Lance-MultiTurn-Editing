#!/usr/bin/env python3
"""Independent local formulas, real original checks and full table reconstruction.

This is self-check by executor 0. It never claims to be executor 1's peer audit.
Numerical formulas below do not call preference/top4/outcome in the main code.
"""
import collections, csv, gzip, math
from common import PROJECT, ROOT, EXT, LOW, SEED, REPS, HEAD_STORAGE_ATOL, SCALAR_ATOL, OBJECTS, read, write, sha, now
import numpy as np

def tables(name):
    path=ROOT/'tables'/name
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as f:return list(csv.DictReader(f))

def independent_ratios(m):
    # Different axis operations; preserve structural missingness and true zeros.
    clean=np.where(np.isnan(m),0,m)
    d=clean.sum(-1)
    layer_total=np.sum(d,axis=2)
    b=np.full((len(m),36,6),np.nan)
    np.divide(clean.sum(2),layer_total[:,:,None],out=b,where=layer_total[:,:,None]>LOW)
    p=np.full(m.shape,np.nan)
    np.divide(m,d[:,:,:,None],out=p,where=(d[:,:,:,None]>LOW)&np.isfinite(m))
    valid=np.isfinite(p)&np.isfinite(b[:,:,None,:])&(b[:,:,None,:]>LOW)
    E=np.full(m.shape,np.nan)
    E[valid]=(p/np.where(b[:,:,None,:]>LOW,b[:,:,None,:],np.nan))[valid]
    return p,b,E,valid

def rank_credit(m):
    out=np.zeros(m.shape)
    for n in range(len(m)):
        for l in range(36):
            for o in range(6):
                v=m[n,l,:,o];eligible=np.flatnonzero(np.isfinite(v)&(v>0))
                if not len(eligible):continue
                sorted_values=sorted((float(v[h]) for h in eligible),reverse=True)
                cutoff=sorted_values[min(4,len(sorted_values))-1]
                above=[h for h in eligible if v[h]>cutoff]
                equal=[h for h in eligible if v[h]==cutoff]
                out[n,l,above,o]=1
                out[n,l,equal,o]=(min(4,len(eligible))-len(above))/len(equal)
    return out

def real_originals(data):
    with gzip.open(EXT/'metadata/source_manifest.jsonl.gz','rt') as f:items=[json.loads(x) for x in f]
    local=[x for x in items if x['host']=='a800_0'];sids=sorted({x['session_id'] for x in local})
    selected={sids[0],sids[len(sids)//2],sids[-1]}
    keymap={(str(s),int(t)):i for i,(s,t) in enumerate(zip(data['session_ids'],data['turn']))}
    checks=[]
    for x in local:
        if x['session_id'] not in selected:continue
        path=x['original_path'];assert sha(path)==x['sha256']
        j=read(x['json_path']);t=x['generation_turn'];i=keymap[x['session_id'],t]
        with np.load(path,allow_pickle=False) as z:
            assert str(z['protocol'])=='target-token-region-stats-v2'
            assert np.array_equal(z['layer_ids'],np.arange(36))
            gs=z['group_stats'].astype(np.float64);mass=gs[...,z['stat_names'].tolist().index('mean')]
            names=z['group_names'].tolist();counts=z['group_token_counts'];rawm=np.full((36,16,6),np.nan)
            scalar_error=0.;head_error=0.;token_error=0.;boundary_checks=0
            for oi,o in enumerate(OBJECTS):
                exists=(o.startswith('T') and int(o[1:])<=t) or (o.startswith('I') and int(o[1:])<t)
                if not exists:
                    assert np.isnan(data['m'][i,:,:,oi]).all() and not data['present'][i,oi];continue
                groups=[o] if o.startswith('T') else [o+'_vit',o+'_vae']
                raw=sum(mass[...,names.index(g)] for g in groups)
                hm=np.array([[sum(float(v) for v in raw[:,l,h])/30 for h in range(16)] for l in range(36)])
                rawm[:,:,oi]=hm
                sc=math.fsum(float(v) for v in raw.ravel())/17280
                scalar_error=max(scalar_error,abs(sc-data['scalar'][i,oi]))
                head_error=max(head_error,float(np.max(np.abs(hm-data['m'][i,:,:,oi]))))
                n=sum(int(counts[names.index(g)]) for g in groups)
                assert n==data['token_counts'][i,oi]
                if o.startswith('T'):
                    select=z['text_token_turns']==int(o[1:]);assert int(select.sum())==n
                    tr=next(y for y in j['backend']['positive_trace'] if y.get('role') in ['current','history'] and y['turn']==int(o[1:]))
                    assert np.array_equal(z['text_token_ids'][select],tr['token_ids'])
                    assert np.array_equal(z['text_token_offsets'][select],tr['offsets'])
                    assert np.array_equal(z['text_key_positions'][select],np.arange(*tr['tokens']))
                    fine=z['text_mean'][...,select].astype(float).sum(-1)
                    token_error=max(token_error,float(np.max(np.abs(fine-raw))))
                    token_error=max(token_error,abs(sc/n-data['scalar'][i,oi]/n))
                else:
                    im=int(o[1:]);assert n==1600
                    for mi,mod in enumerate(['vit','vae']):
                        tr=next(y for y in j['backend']['positive_trace'] if y['kind']==mod and y['image_index']==im)
                        lo,hi=tr['tokens'];start,end=tr['spatial_tokens']
                        assert (start,end)==((lo+1,hi-1) if mod=='vit' else (lo+2,hi))
                        assert tr['marker_key_positions']==([lo,hi-1] if mod=='vit' else [lo,lo+1])
                        positions=np.array(tr['marker_key_positions'])
                        assert not np.any((positions>=start)&(positions<end))
                        assert np.all(z['token_group_ids'][positions]==names.index('context_other'))
                        assert np.all(z['token_group_ids'][start:end]==names.index(o+'_'+mod))
                        assert int(z['region_token_counts'][im,mi].sum())==(576 if mod=='vit' else 1024)
                        channel=mass[...,names.index(o+'_'+mod)]
                        fine=z['region_mean'][...,im,mi,:,:].astype(float).sum((-1,-2))
                        token_error=max(token_error,float(np.max(np.abs(fine-channel))));boundary_checks+=1
            p,b,E,valid=independent_ratios(rawm[None])
            E_error=float(np.nanmax(np.abs(E[0]-data['E'][i])))
            p_error=float(np.nanmax(np.abs(p[0]-data['p'][i])))
            assert np.array_equal(valid[0],data['E_valid'][i])
            assert scalar_error<SCALAR_ATOL and head_error<HEAD_STORAGE_ATOL
            assert token_error<1e-3 and E_error<2e-5 and p_error<1e-6
            checks.append(dict(source_id=x['source_id'],source_sha256=x['sha256'],original_path=path,
                scalar_max_error=scalar_error,head_max_error=head_error,p_max_error=p_error,E_max_error=E_error,
                independently_saved_fine_vs_group_mass_max_error=token_error,image_boundary_checks=boundary_checks))
    assert len(checks)==9
    return checks

def main():
    with np.load(ROOT/'arrays/session_head_inputs.npz',allow_pickle=False) as z:data={k:z[k] for k in z.files}
    assert len(data['turn'])==1716 and len(set(data['session_ids']))==572
    keys=list(zip(data['session_ids'].tolist(),data['turn'].tolist()));assert len(set(keys))==1716
    assert np.all(np.sum(data['present'],axis=1)==data['turn']*2)
    p,b,E,valid=independent_ratios(data['m'])
    ratio_error=float(np.nanmax(np.abs(E-data['E'])))
    assert ratio_error<1e-12 and np.array_equal(valid,data['E_valid'])
    assert np.allclose(p,data['p'],rtol=0,atol=1e-12,equal_nan=True)
    # Mandatory low denominator, true-zero and tie edge cases.
    fake=np.full((1,36,16,6),np.nan);fake[:,:,:,:2]=0
    fake[0,0,:,0]=1;fake[0,0,:,1]=0
    fake[0,1,0,0]=1e-7;fake[0,1,0,1]=1e-7
    _,_,fv=independent_ratios(fake)[1:]
    assert not fv[0,1].any()
    # main independently checked against edge-case oracle
    from common import preference, top4_fraction
    d0,p0,b0,e0,pv0,ev0=preference(fake)
    assert (p0[0,0,:,1]==0).all() and not ev0[0,0,:,1].any()  # b=0 is invalid
    fake[0,0,0,1]=1
    _,_,_,ee,_,ev=preference(fake)
    assert ee[0,0,1,1]==0 and ev[0,0,1,1]
    ties=np.full((1,36,16,6),np.nan);ties[0,0,:,0]=1;ties[0,1,:,0]=0;ties[0,2,:6,0]=[3,2,2,2,2,0]
    tr=top4_fraction(ties)
    assert np.all(tr[0,0,:,0]==.25) and tr[0,1,:,0].sum()==0
    assert tr[0,2,0,0]==1 and np.all(tr[0,2,1:5,0]==.75) and tr[0,2,5,0]==0
    mass_credit=rank_credit(data['m']);E_credit=rank_credit(E)
    with np.load(ROOT/'arrays/stability_inputs.npz') as z:
        assert np.max(np.abs(mass_credit-z['mass_top4_credit']))<1e-7
        assert np.max(np.abs(E_credit-z['E_top4_credit']))<1e-7
    rows=tables('head_summary.csv.gz');assert len(rows)==3*3*6*576
    table_error=0.;coverage=collections.Counter()
    for split in ['all','exploration','confirmation']:
        for t in range(1,4):
            ix=(data['turn']==t)&(True if split=='all' else data['split']==split)
            for oi,o in enumerate(OBJECTS):
                rr=[r for r in rows if r['split']==split and int(r['turn'])==t and r['object']==o]
                assert {(int(r['layer']),int(r['head'])) for r in rr}=={(l,h) for l in range(1,37) for h in range(1,17)}
                coverage[split,t,o]=len(rr)
                for r in rr:
                    l=int(r['layer'])-1;h=int(r['head'])-1
                    mm=data['m'][ix,l,h,oi];ee=E[ix,l,h,oi]
                    good=np.isfinite(mm);egood=np.isfinite(ee)
                    assert int(r['mass_n_valid'])==good.sum() and int(r['E_n_valid'])==egood.sum()
                    if not good.any():assert r['status']=='not_yet_present';continue
                    expected={'mean_mass':mm[good].mean(),
                              'mass_top4_frequency':mass_credit[ix,l,h,oi].sum()/good.sum()}
                    if egood.any():expected.update(mean_E=ee[egood].mean(),E_top4_frequency=E_credit[ix,l,h,oi].sum()/egood.sum(),E_gt1_fraction=(ee[egood]>1).mean())
                    if o.startswith('T'):expected['mean_text_per_token']=(mm[good]/data['token_counts'][ix,oi][good]).mean()
                    for key,value in expected.items():table_error=max(table_error,abs(value-float(r[key])))
    assert table_error<1e-12
    # Selection independently reconstructed from discovery, then exact identities checked.
    frozen=read(ROOT/'metadata/frozen_selection.json');assert sha(ROOT/'metadata/frozen_selection.json')==data['frozen_sha256'].item()
    for t in range(1,4):
        ix=(data['turn']==t)&(data['split']=='exploration')
        for oi,o in enumerate(OBJECTS):
            if not data['present'][ix,oi].any():continue
            for basis,arr in [('absolute_mass',data['m']),('enrichment',E)]:
                a=arr[ix,:,:,oi];v=np.nansum(a,axis=0);n=np.isfinite(a).sum(0)
                ave=np.divide(v,n,out=np.full((36,16),np.nan),where=n>0)
                sorted_heads=sorted([(float(ave[l,h]),l+1,h+1) for l in range(36) for h in range(16) if np.isfinite(ave[l,h])],key=lambda x:(-x[0],x[1],x[2]))[:4]
                chosen=sorted([c for c in frozen['choices'] if c['turn']==t and c['object']==o and c['selection_basis']==basis],key=lambda x:x['selection_rank'])
                assert [(c['layer'],c['head']) for c in chosen]==[(l,h) for _,l,h in sorted_heads]
    # Bootstrap independent implementation uses row weights, rather than grouped sums.
    with np.load(ROOT/'arrays/bootstrap_draws.npz') as z:
        draw=z['draw_indices'];unique=z['clusters'].tolist();weights=z['weights']
    assert np.array_equal(draw,np.random.default_rng(SEED).integers(0,570,size=(REPS,570)))
    assert all(np.array_equal(np.bincount(d,minlength=570),w) for d,w in zip(draw,weights))
    cidx=np.array([unique.index(c) for c in data['cluster']]);rw=weights[:,cidx].astype(float)
    max_ci_error=0.;stats=tables('outcome.csv')
    for r in stats:
        if r['status']=='not_yet_present':continue
        t=int(r['turn']);oi=OBJECTS.index(r['object']);v=data['scalar'][:,oi].copy()
        if r['metric']=='per_token':v=np.divide(v,data['token_counts'][:,oi],out=np.full(v.shape,np.nan),where=data['token_counts'][:,oi]>0)
        bs=[]
        for label,key in [(1,'success'),(0,'failure')]:
            select=(data['turn']==t)&(data['IF']==label)&np.isfinite(v)
            assert select.sum()==int(r['n_'+key])
            assert abs(v[select].mean()-float(r['mean_'+key]))<1e-12
            denom=np.sum(rw[:,select],axis=1)
            num=np.einsum('rs,s->r',rw[:,select],v[select],optimize=False)
            bs.append(num/denom)
        interval=np.percentile((bs[0]-bs[1])*100,[2.5,97.5],method='linear')
        max_ci_error=max(max_ci_error,abs(interval[0]-float(r['ci95_low_pp'])),abs(interval[1]-float(r['ci95_high_pp'])))
    assert max_ci_error<1e-10
    checks=real_originals(data)
    initial=read(ROOT/'evidence/resources_initial.json')
    for item in initial['protected']:assert sha(item['path'])==item['sha256']
    write(ROOT/'validation/independent_selfcheck.json',dict(status='passed',at=now(),implementer='executor_0 independent implementation; not executor_1 peer audit',
          original_checks=checks,original_turns=9,all_ratio_max_error=ratio_error,full_head_table_max_error=table_error,
          independently_recomputed_CI_max_error_pp=max_ci_error,bootstrap_reps=REPS,
          all_head_rows_checked=len(rows),unique_keys=1716,selection_exploration_only_verified=True,freeze_hash=sha(ROOT/'metadata/frozen_selection.json'),
          formula_thresholds={'scalar':SCALAR_ATOL,'raw_vs_FP32_head':HEAD_STORAGE_ATOL,'raw_vs_saved_E':2e-5,'raw_vs_saved_p':1e-6,'fine_vs_group_mass':1e-3,'bootstrap_pp':1e-10},
          edge_checks=['D below threshold','b zero','true-zero valid E','sixteen-way tie fractional .25','boundary tie .75','zero mass never top'],
          initial_protected_unchanged=True,source_sha256=sha(__file__),
          validated_sha256={p:sha(ROOT/p) for p in ['arrays/session_head_inputs.npz','arrays/bootstrap_draws.npz',
              'arrays/stability_inputs.npz','tables/head_summary.csv.gz','tables/outcome.csv',
              'metadata/frozen_selection.json','metadata/candidates.json']}))
    print('SELF-CHECK PASSED',len(checks),'real turns;',len(rows),'head rows;',REPS,'bootstrap reps')

if __name__=='__main__':
    import json
    main()
