#!/usr/bin/env python3
"""Read-only independent engineering acceptance; first validation is create-only."""
import argparse,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from lance_mice.global_intervention import read,sha,validate_metadata
from lance_mice.images import image_hash


def pixels(left,li,right,ri):
    with Image.open(left/f'{li}.png') as im:a=np.asarray(im.convert('RGB'),dtype=np.int16)
    with Image.open(right/f'{ri}.png') as im:b=np.asarray(im.convert('RGB'),dtype=np.int16)
    assert a.shape==b.shape
    d=np.abs(a-b)
    return dict(index=ri,rgb_exact=not bool(d.any()),mae=float(d.mean()),max=int(d.max()))


def check_wave(folder,cases,plan):
    ev=read(folder/'batch.receipt.json');n=ev['batch_size'];assert n==len(cases)==len(ev['records'])
    assert ev['unique_weight_storages']==1051 and ev['unique_weight_bytes']==13707780192
    assert ev['native_mask_poison_exact'] and ev['native_cross_request_exact']
    assert ev['cfg_normalization']=='native _combine_cfg_per_request; independent 1024-token norms'
    shapes=ev['model_forward_shapes'];assert len(shapes)==30 and [s['step'] for s in shapes]==list(range(1,31))
    assert {s['q'][0] for s in shapes}=={n,2*n}
    assert all(s['q'][1:]==[1026,16,128] and s['k'][0]==s['q'][0] and s['k'][2:]==[2,128] for s in shapes)
    cfg=sum(s['q'][0]==2*n for s in shapes);errors=[]
    for i,(case,r) in enumerate(zip(cases,ev['records'],strict=True)):
        assert r['index']==i;meta=r['backend'];entry=plan['sessions'][case['sid']];spec=plan['config']['conditions'][case['condition']]
        assert case['spec']==spec
        errors.append(validate_metadata(meta,entry,spec));audit=meta['cache_identity_audit'];assert len(audit['batch_padding'])==36
        for layer in range(36):
            assert audit['checks'][f'negative_key:layer{layer}']==cfg
            assert len(audit['batch_padding'][str(layer)])==1
        for row in meta['intervention']['rows']:
            assert row['physical_key_padding']==audit['batch_padding'][str(row['layer']-1)][0]
        with Image.open(folder/f'{i}.png') as im:assert image_hash(im.convert('RGB'))==r['output_hash']
    deferred=ev.get('deferred_gpu_checks')
    if deferred:
        branch_checks=36*(30+cfg)*n
        expected={label:branch_checks for label in ('text_index','vae_index','native_query','native_key','target_query')}
        expected['padding_mask']=1080*n+branch_checks
        expected.update({label:360 for label in ('selected_keys_not_padding','finite_value_output','finite_statistics','formula_and_normalization','target_mass_monotonic','negative_branch_unchanged','marker_queries_unchanged')})
        expected.update({label:1 for label in ('native_mask_poison','native_cross_request_0','native_cross_request_rest')})
        assert deferred['counts']==expected and deferred['checks']==sum(expected.values())
        assert deferred['selected_positions']==360 and deferred['bulk_readbacks']==3 and deferred['status']=='passed'
    return dict(wave=folder.name,requests=n,receipt_sha256=sha(folder/'batch.receipt.json'),model_pid=ev['model_pid'],
        q_batch_sizes=sorted({s['q'][0] for s in shapes}),cfg_steps=cfg,formula_error=max(e['formula_error'] for e in errors),
        normalization_error=max(e['normalization_error'] for e in errors),all_position_and_padding_checks_passed=True,
        peak_memory_mib=max(r['backend']['peak_memory_bytes'] for r in ev['records'])/2**20,deferred=deferred)


def compare(left,right):
    a=read(left/'batch.receipt.json');b=read(right/'batch.receipt.json');assert a['batch_size']==b['batch_size']
    rows=[]
    for i,(x,y) in enumerate(zip(a['records'],b['records'],strict=True)):
        assert x['backend']['seed']==y['backend']['seed'] and x['backend']['image_hashes']==y['backend']['image_hashes']
        row=pixels(left,i,right,i);row['all_intervention_evidence_exact']=x['backend']['intervention']==y['backend']['intervention'];rows.append(row)
    return rows


def main(a):
    plan=read(a.formal_root/'plan.json');cases=read(a.candidate/'cases.json')['cases'];refcases=read(a.reference/'cases.json')['cases'];assert cases==refcases and len(cases)==16
    assert read(a.candidate/'cases.json')['plan_sha256']==sha(a.formal_root/'plan.json')
    output=dict(status='completed_engineering_validation',time=time.time(),candidate=str(a.candidate),reference=str(a.reference),formal_plan_sha256=sha(a.formal_root/'plan.json'))
    output['reference_checks']=[check_wave(a.reference/w,cases[o:o+n],plan) for w,o,n in [('profile12',0,12),('b12',0,12),('b4',12,4)]]
    output['candidate_checks']=[check_wave(a.candidate/w,cases[:n],plan) for w,n in [('profile12',12),('b12',12),('b16',16)]]
    output['sync_b12']=compare(a.reference/'b12',a.candidate/'b12')
    output['reference_profile_vs_unprofiled']=compare(a.reference/'profile12',a.reference/'b12')
    output['candidate_profile_vs_unprofiled']=compare(a.candidate/'profile12',a.candidate/'b12')
    output['sync_pixel_gate']='passed' if all(x['rgb_exact'] and x['all_intervention_evidence_exact'] for x in output['sync_b12']) else 'failed'
    output['b16_pixels']=[];ev=read(a.candidate/'b16/batch.receipt.json')
    for i,r in enumerate(ev['records']):
        base=a.reference/('b12' if i<12 else 'b4');j=i if i<12 else i-12;rr=read(base/'batch.receipt.json')['records'][j]
        assert r['backend']['seed']==rr['backend']['seed'] and r['backend']['image_hashes']==rr['backend']['image_hashes']
        row=pixels(base,j,a.candidate/'b16',i);row['reference_batch']=12 if i<12 else 4;output['b16_pixels'].append(row)
    if a.peer_b16:output['peer_b16_pixels']=compare(a.peer_b16,a.candidate/'b16')
    output['reference_timing']=read(a.reference/'result.json');output['candidate_timing']=read(a.candidate/'result.json')
    output['profiles']={name:read(folder/'profile12/first_step_profile.json') for name,folder in [('reference',a.reference),('candidate',a.candidate)]}
    with a.output.open('x') as f:json.dump(output,f,indent=2,allow_nan=False)
    print(json.dumps(dict(status=output['status'],sync_pixel_gate=output['sync_pixel_gate'],b16_mae_max=max(r['mae'] for r in output['b16_pixels']),output=str(a.output))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--formal-root',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--peer-b16',type=Path);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
