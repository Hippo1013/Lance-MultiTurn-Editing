#!/usr/bin/env python3
"""Independent bundle audit. Never imports or executes any bundle source code.

The preparation peer_math.py remains byte-for-byte frozen. This adapter adds
the now supplied fractional tie policy, without changing that earlier rule.
Official identity serialization is a data-binding schema, read from the
archive; no main mathematical calculation functions are used.
"""
from __future__ import annotations
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import csv
import datetime
import gzip
import hashlib
import json
from pathlib import Path
import socket
import time
import warnings
import numpy as np
from peer_math import (LOW, preference, present_objects, finite_mean, fixed_heads,
                       cluster_bootstrap, pair_if, validate_split)

PROJECT=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal')
ROOT=PROJECT/'outputs/attention_analysis/edival_preintervention_20261013_v1_peer_audit'
BUNDLE=ROOT/'main_bundle_inputs'
MAIN=BUNDLE/'analysis'
OBJ=('T1','T2','T3','I0','I1','I2')
VIEW=[0,1,2,9,10,11]
FROZEN_MATH_SHA='7c811a73c9343038ce2ac9dfb49185d66e76c03c2d109e7c203a1afa29d4fb34'
MANIFEST_SHA='8ea87a3458ce5b62251c9ca1295b875516430ea59f03a063cd72c6876790ceb0'
BUNDLE_SHA='1dd0b2a552b78251c7adda631cc40969c35d2616aacf449f769f7ac49f6b4f4b'
FREEZE_SHA='ea6d853c1e57dc77d6ee07428c096fb690580412dd2306e0bec9e4d2f257bb85'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(Path(p).read_text())


def rows(p):
    with gzip.open(p,'rt') as f:return [json.loads(line) for line in f]


def table(p):
    op=gzip.open if str(p).endswith('.gz') else open
    with op(p,'rt') as f:return list(csv.DictReader(f))


def emit(name,value):
    with (ROOT/name).open('x') as f:json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2);f.write('\n')


def require(ok,why):
    if not ok:raise ValueError(why)


def identity(value):
    # Exact declared official manifest/stage schema; default JSON spaces.
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def canonical_preference(m,turn):
    """Use frozen independent formula for canonical whole images, once each.

    Each already combined I is put in one primitive slot, with the other
    slot set to zero. These adapter slots are not actual ViT/VAE estimates.
    Frozen formula's combined image view returns the canonical m,p,b,E.
    Actual image_components are checked separately and never double counted.
    """
    a=np.full((36,16,9),np.nan)
    a[...,:3]=m[...,:3]
    for i in range(turn):a[...,3+2*i]=m[...,3+i];a[...,4+2*i]=0
    result=preference(a,turn)
    return {k:(result[k][...,VIEW] if k in ('mass','p','b','E','valid_p','valid_E','E_gt_1') else result[k]) for k in result}


def fractional_credit(values,k=4):
    """Independent threshold-count algorithm, not sorting with index tiebreak.

    Scores greater than the kth positive value get 1. Scores equal to that
    value share the remaining slots. All zeros/NaNs get 0, with valid trial
    denominators handled separately by the original finite/E mask.
    """
    a=np.moveaxis(np.asarray(values,float),-2,-1)
    eligible=np.isfinite(a)&(a>0)
    cutoff=np.sort(np.where(eligible,a,-np.inf),axis=-1)[...,-k]
    greater=eligible&(a>cutoff[...,None]);equal=eligible&(a==cutoff[...,None])
    ng=greater.sum(axis=-1);ne=equal.sum(axis=-1)
    share=np.zeros(ne.shape,float)
    np.divide(k-ng,ne,out=share,where=ne>0)
    credit=np.where(greater,1.0,np.where(equal,share[...,None],0.0))
    few=eligible.sum(axis=-1)<=k
    credit=np.where(few[...,None],eligible.astype(float),credit)
    crossing=(ne>k-ng)&~few
    require(np.allclose(credit.sum(axis=-1),np.minimum(k,eligible.sum(axis=-1)),atol=1e-14),'top4 credit total')
    return np.moveaxis(credit,-1,-2),crossing, np.moveaxis(eligible,-1,-2)


class Comparisons:
    def __init__(self):self.metrics={};self.violations=[]
    def array(self,key,a,b,tol,labels=None):
        a=np.asarray(a);b=np.asarray(b)
        require(a.shape==b.shape,key+' shape')
        mask=np.isfinite(a);other=np.isfinite(b);nmask=int(np.count_nonzero(mask!=other))
        both=mask&other;errors=np.where(both,np.abs(a.astype(float)-b.astype(float)),0)
        err=float(np.max(errors,initial=0));nbad=int(np.count_nonzero(errors>tol))
        self.metrics[key]={'max_abs':err,'threshold':tol,'finite_mask_differences':nmask,'over_threshold_n':nbad,'compared_finite_n':int(both.sum())}
        if nmask or nbad:
            examples=[list(map(int,x)) for x in np.argwhere((mask!=other)|(errors>tol))[:20]]
            self.violations.append({'metric':key,'coordinates':examples,'finite_mask_n':nmask,'over_threshold_n':nbad})
        return self.metrics[key]
    def cell(self,key,a,b,tol=2e-10):
        if a is None or (isinstance(a,float) and not np.isfinite(a)):
            require(b in ('',None),key+' null mismatch');return
        if isinstance(a,(bool,np.bool_)):
            require(str(bool(a))==str(b),key+' bool mismatch');return
        if isinstance(a,str):require(a==b,key+' string mismatch');return
        err=abs(float(a)-float(b));entry=self.metrics.setdefault(key,{'max_abs':0.0,'threshold':tol,'cells':0,'over_threshold_n':0})
        entry['max_abs']=max(entry['max_abs'],err);entry['cells']+=1
        if err>tol:entry['over_threshold_n']+=1;self.violations.append({'metric':key,'expected':float(a),'actual':float(b),'error':err})


def binding_audit(z):
    source=rows(MAIN/'provenance/v2_source_manifest.jsonl.gz')
    pairing=rows(MAIN/'metadata/pairing.jsonl.gz')
    final=rows(MAIN/'metadata/final_inputs.jsonl.gz')
    inventory={r['path']:r for r in final};require(len(inventory)==len(final)==12028,'final input unique coverage')
    sm={r['source_id']:r for r in source};pm={(r['session_id'],r['turn']):r for r in pairing}
    require(len(source)==len(sm)==len(pairing)==len(pm)==1716,'unique full turn identities')
    require({(r['session_id'],r['generation_turn']) for r in source}==set(pm),'source/pairing unique keys')
    design=read(MAIN/'metadata/design.json');inherited=read(MAIN/'provenance/inherited_design.json')
    splits=validate_split(source,inherited);require(design['split']==splits,'split unchanged')
    require(sha(MAIN/'provenance/v2_source_manifest.jsonl.gz')==read(ROOT/'preparation_receipt.json')['source_binding']['source_manifest_sha256'],'v2 source same frozen manifest')
    require(sha(MAIN/'provenance/inherited_design.json')==design['inherited_design_sha256'],'inherited design SHA')
    require(len(z['session_ids'])==1716 and z['objects'].tolist()==list(OBJ),'array full axes')
    keylist=list(zip(z['session_ids'].tolist(),z['turn'].tolist()))
    require(len(set(keylist))==1716 and keylist==sorted(pm),'array ordering/identity')
    official=read(MAIN/'provenance/official_score_manifest.json');sv=read(MAIN/'provenance/official_score_validation.json')
    score_sha=sha(MAIN/'provenance/official_score_manifest.json');summary=read(MAIN/'provenance/official_score_summary.json')
    migration=read(MAIN/'provenance/storage_migration.json');migration_sha=sha(MAIN/'provenance/storage_migration.json')
    require(official['protocol']==sv['protocol']==summary['protocol']=='edival-official-multipass-v1','official scoring protocol')
    require(sv['manifest_sha256']==score_sha and sv['status']=='passed','official score validation binding')
    sessions={f'edival/{r["index"]}':r for r in official['sessions']};require(len(sessions)==572,'official session identities')
    def mapped(path):
        for old,new in sorted(migration['path_prefix_mapping'].items(),key=lambda x:-len(x[0])):
            if path==old or path.startswith(old+'/'):return new+path[len(old):]
        return path
    def bound(path,h):
        path=mapped(path);require(path in inventory and inventory[path]['sha256']==h,'final source hash binding '+path)
    attn=[];scores=[];counts={1:[0,0],2:[0,0],3:[0,0]};edit={};image_files=0
    for sid,record in sessions.items():
        require(len(record['images'])==4 and len(record['turn_records'])==3 and len(record['turns'])==3,'official session structure')
        pixels=[image['pixel_sha256'] for image in record['images']]
        for image in record['images']:bound(image['path'],image['sha256']);image_files+=1
        bound(record['session_record']['path'],record['session_record']['sha256'])
        sidrows=[pm[(sid,t)] for t in (1,2,3)]
        require(len({r['session_fingerprint'] for r in sidrows})==1,'session fingerprint changed')
        for t in (1,2,3):
            row=pm[(sid,t)];src=sm[row['source_id']];rr=record['turn_records'][t-1]
            require(row['source_id']==f'{sid}/turn_{t}','turn source key')
            require(row['status']=='valid' and row['IF'] in (0,1) and not isinstance(row['IF'],bool) and row['null_reason'] is None,'valid IF/no fabricated missing')
            require(row['generation_protocol']==src['input_protocol']=='lance-history-chat-v1' and row['attention_version']==src['attention_version']=='target-token-region-stats-v2','source version/protocol')
            require(src['branch']=='positive','source branch')
            require(row['run_fingerprint']==official['run_fingerprint'],'official run fingerprint')
            require(row['session_fingerprint']==src['session_fingerprint'],'source fingerprint')
            require(row['output_hash']==src['output_hash']==pixels[t],'generated original RGB identity')
            require(row['history_rgb_hashes']==src['input_hashes']==pixels[:t],'full RGB history chain')
            require(row['history_identity']==identity(pixels[:t]),'history identity serialization')
            require(row['cluster']==pixels[0]==splits[sid]['cluster'] and row['split']==splits[sid]['split'],'original image group/split')
            require(row['producer']==src['host'] and row['attention_source_sha256']==src['sha256'],'producer/source SHA')
            require(row['attention_receipt_sha256']==src['json_sha256'],'manifest observed JSON binding')
            require(row['original_generation_receipt_sha256']==src['receipt_sha256'],'original generation receipt link')
            require(row['original_generation_turn_sha256']==src['source_original_turn_json_sha256']==rr['sha256'],'original turn JSON link')
            require(row['original_generation_attention_sha256']==src['source_original_attention_sha256'],'v1 attention link only')
            require(record['session_record']['sha256']==src['session_json_sha256'],'original session record link')
            require(row['edit_type']==record['turns'][t-1]['task_type'],'official edit type')
            require(row['scoring_protocol']==official['protocol'] and row['scoring_manifest_sha256']==score_sha,'scoring protocol/manifest')
            require(row['scoring_input_identity']==identity(record),'official IF stage input identity')
            require(row['scoring_IF_source_sha256']==sv['stage_sha256'][f'if/{record["index"]}'],'official validated IF stage SHA')
            require(row['scoring_result_sha256']==sv['final_sha256'][f'{record["index"]}_input_raw.json'],'official validated result SHA')
            require(row['migration_sha256']==migration_sha,'storage migration binding')
            for pathfield,hfield in [('derived_path','derived_sha256'),('attention_receipt_path','attention_receipt_sha256'),('scoring_IF_source_path','scoring_IF_source_sha256'),('scoring_result_path','scoring_result_sha256')]:bound(row[pathfield],row[hfield])
            bound(rr['path'],rr['sha256'])
            # a800_1 attention itself is producer-local and was independently
            # hashed in preparation; archive final_inputs need not contain it.
            ai={'session_id':sid,'generation_turn':t,'output_hash':src['output_hash'],'input_hashes':src['input_hashes'],'session_fingerprint':src['session_fingerprint']}
            attn.append(ai);scores.append(dict(ai,status=row['status'],IF=row['IF']))
            counts[t][1-row['IF']]+=1
            k=(t,row['edit_type']);edit.setdefault(k,[0,0]);edit[k][1-row['IF']]+=1
    paired=pair_if(attn,scores);require(len(paired)==1716,'frozen independent IF pairing')
    require(counts=={1:[354,218],2:[307,265],3:[287,285]},'per-turn success/failure')
    require(summary['if_overall']['count']==1716 and abs(summary['if_overall']['mean']-948/1716)<1e-15,'official total IF summary')
    ec=table(MAIN/'tables/edit_type_counts.csv');require(len(ec)==len(edit)==27,'edit table coverage')
    for r in ec:
        a,b=edit[(int(r['turn']),r['edit_type'])];o=summary['per_turn'][r['turn']][r['edit_type']]
        require((int(r['success']),int(r['failure']),int(r['n_valid']))==(a,b,a+b),'edit table counts')
        require(o['count']==a+b and abs(o['mean']-a/(a+b))<1e-15,'official edit-type summary')
    pcsv=table(MAIN/'tables/pairing.csv.gz');require(len(pcsv)==1716,'pair CSV coverage')
    for row in pcsv:
        expected=pm[(row['session_id'],int(row['turn']))]
        for k,v in expected.items():
            if isinstance(v,list):require(json.loads(row[k])==v,'pair CSV list '+k)
            else:require(row[k]==('' if v is None else str(v)),'pair CSV field '+k)
    require(table(MAIN/'tables/pairing_exclusions.csv')==[],'no exclusions fabricated')
    for i,key in enumerate(keylist):
        r=pm[key];require(str(z['source_sha256'][i])==r['attention_source_sha256'] and str(z['derived_sha256'][i])==r['derived_sha256'],'array source/derived row binding')
        require(str(z['cluster'][i])==r['cluster'] and str(z['split'][i])==r['split'] and str(z['producer'][i])==r['producer'],'array group/split/producer')
        require(str(z['output_rgb_sha256'][i])==r['output_hash'] and int(z['IF'][i])==r['IF'],'array output/IF')
        require(z['token_counts'][i].tolist()==r['token_counts'],'actual token count binding')
        require(np.array_equal(z['present'][i],present_objects(key[1])[VIEW]),'canonical structural presence')
    presence=table(MAIN/'tables/object_presence.csv.gz');require(len(presence)==1716*6,'object presence table coverage')
    seen=set()
    for r in presence:
        key=(r['session_id'],int(r['turn']),r['object']);require(key not in seen,'duplicate presence key');seen.add(key)
        row=pm[key[:2]];oi=OBJ.index(key[2]);n=row['token_counts'][oi]
        require(r['status']==('present' if n else 'not_yet_present') and r['token_count']==(str(n) if n else ''),'object absence/token metadata')
    emit('full_pairing_binding_check.json',{'passed':True,'unique_turns':1716,'sessions':572,'valid_IF':1716,'IF_success':948,'IF_failure':768,'per_turn_success_failure':counts,'edit_type_rows':27,
        'final_input_inventory_rows':12028,'image_file_and_RGB_manifest_bindings_checked':image_files,'physical_original_RGB_scope':'2288 physical original PNG rehashes are main executor evidence, not reread by peer. Peer preparation physically checked 879 local recollection output RGBs.',
        'official_stage_result_scope':'All stage/result source hashes cross-bound to official validation and final-input inventory; manifest-derived input identities recalculated. Stage/result payloads are not included, so their byte rehash and raw IF extraction are main executor evidence.',
        'source_JSON_status':'awaiting_json_supplement for 24 local/declared observed JSON SHA mismatches',
        'source_manifest_sha256':sha(MAIN/'provenance/v2_source_manifest.jsonl.gz'),'official_manifest_sha256':score_sha})
    return source,pairing,pm,keylist


def raw_peer_check(z,keylist):
    prep_manifest=read(ROOT/'peer_preparation_manifest.json')
    np_path=ROOT/'local_independent_values.npz'
    expected=next(r['sha256'] for r in prep_manifest['files'] if r['path']==str(np_path))
    require(sha(np_path)==expected,'frozen independent raw values archive SHA')
    journal={r['source_id']:r for r in [json.loads(s) for s in (ROOT/'source_checks.jsonl').read_text().splitlines()]}
    c=Comparisons();details=[];raw_rank_changes={'mass':0,'E':0};stable_policy_changes={'mass':0,'E':0};mask_changes={'p':0,'E':0};denominator_edges=[];absent_b_zero_n=0
    with np.load(np_path,allow_pickle=False) as archive:
        peer={k:archive[k] for k in archive.files}
        indices={str(s):i for i,s in enumerate(peer['session_ids'])};require(len(indices)==293,'peer session coverage')
        require(str(peer['peer_math_sha256'])==FROZEN_MATH_SHA,'peer raw formula binding')
        for ri,(sid,t) in enumerate(keylist):
            if sid not in indices:continue
            i=indices[sid];ti=t-1;present=z['present'][ri];js=journal[f'{sid}/turn_{t}']
            require(str(peer['source_sha256'][i,ti])==str(z['source_sha256'][ri])==js['raw_sha256'],'peer raw source row binding')
            require(js['derived_array_sha256']==str(z['derived_sha256'][ri]),'peer derived binding')
            own={k:peer[k][i,ti][...,VIEW] for k in ('mass','p','E','b','scalar_mass','valid_E')}
            require(np.all(z['b'][ri,:,~present]==0),'absent b must be unused storage zero')
            absent_b_zero_n+=int(np.count_nonzero(~present))*36
            values={'m':(own['mass'],z['m'][ri],6e-8),'scalar':(own['scalar_mass'],z['scalar'][ri],1e-12),
                    'p':(own['p'],z['p'][ri],1e-6),'E':(own['E'],z['E'][ri],2e-5),'b':(own['b'],np.where(present[None,:],z['b'][ri],np.nan),1e-6),'D':(peer['D'][i,ti],z['D'][ri],5e-7),
                    'text_per_token':(peer['primitive_per_token'][i,ti,:3],np.divide(z['scalar'][ri,:3],z['token_counts'][ri,:3],out=np.full(3,np.nan),where=z['token_counts'][ri,:3]>0),1e-12)}
            local={}
            for name,(a,b,tol) in values.items():local[name]=c.array(f'{sid}/turn_{t}/{name}',a,b,tol)
            counts=peer['token_counts'][i,ti];mapped=np.array([*counts[:3],*[1600 if x else 0 for x in present[3:]]]);mapped=np.nan_to_num(mapped,nan=0)
            require(np.array_equal(mapped,z['token_counts'][ri]),'peer token counts')
            for name,a,b in [('p',np.isfinite(own['p']),z['p_valid'][ri]),('E',own['valid_E'],z['E_valid'][ri])]:
                changed=np.argwhere(a!=b);mask_changes[name]+=len(changed)
                for l,h,o in changed.tolist():denominator_edges.append({'session_id':sid,'turn':t,'layer':l+1,'head':h+1,'object':OBJ[o],'kind':name,'raw_valid':bool(a[l,h,o]),'saved_valid':bool(b[l,h,o]),'raw_D':float(peer['D'][i,ti,l,h]),'saved_D':float(z['D'][ri,l,h]),'raw_b':float(own['b'][l,o]),'saved_b':float(z['b'][ri,l,o])})
            for name in ('mass','E'):
                raw_credit,_,_=fractional_credit(own[name]);saved_credit,_,_=fractional_credit(z['m' if name=='mass' else 'E'][ri])
                raw_rank_changes[name]+=int(np.count_nonzero(raw_credit!=saved_credit))
                old=peer[name+'_top4'][i,ti][...,VIEW]
                stable_policy_changes[name]+=int(np.count_nonzero(np.nan_to_num(old,nan=0)!=raw_credit))
            image=np.stack([peer['mass'][i,ti,...,3+2*image:5+2*image] for image in range(3)],axis=-2)
            local['image_components']=c.array(f'{sid}/turn_{t}/image_components',image,z['image_components'][ri],6e-8)
            details.append({'session_id':sid,'turn':t,'source_sha256':str(z['source_sha256'][ri]),'comparisons':local})
    require(len(details)==879,'full peer numerical comparison coverage')
    emit('raw_peer_bundle_comparisons.json',{'turns':879,'details':details,'violations':c.violations,'validmask_changes':mask_changes,'denominator_boundary_details':denominator_edges,
        'raw_vs_saved_fractional_rank_credit_changed_cells':raw_rank_changes,'preparation_stable_tie_vs_bundle_fractional_policy_changed_cells':stable_policy_changes,
        'structural_absent_b_saved_zero_n':absent_b_zero_n,'structural_b_storage_note':'Absent b is saved as 0 in main and NaN in peer; absent mass/p/E and present=False agree. Present b and all actual valid ratio masks are checked without waiving a threshold change.',
        'rank_interpretation':'Raw FP64 and saved FP32 mean ranks may differ at exact ties. The published rank table is audited independently using the declared saved m policy, not forced to agree with the earlier stable-index policy.'})
    max_by={}
    for name,row in c.metrics.items():
        metric=name.rsplit('/',1)[1];v=max_by.setdefault(metric,{'max_abs':0.0,'threshold':row['threshold'],'mask_differences':0,'over_threshold_n':0})
        v['max_abs']=max(v['max_abs'],row['max_abs']);v['mask_differences']+=row['finite_mask_differences'];v['over_threshold_n']+=row['over_threshold_n']
    emit('raw_peer_bundle_comparison_summary.json',{'numeric_within_thresholds':not c.violations,'maximum_errors':max_by,'mask_changes':mask_changes,'raw_rank_changes':raw_rank_changes,'separate_tie_policy_changes':stable_policy_changes})
    return {'maximum_errors':max_by,'mask_changes':mask_changes,'raw_rank_changes':raw_rank_changes,'violations':len(c.violations)}


def recompute_saved(z):
    n=1716;out={'D':np.empty((n,36,16)),'p':np.empty((n,36,16,6)),'b':np.empty((n,36,6)),'E':np.empty((n,36,16,6))}
    for i,t in enumerate(z['turn']):
        r=canonical_preference(z['m'][i],int(t))
        for k in out:out[k][i]=r[k]
    c=Comparisons()
    absent=~z['present'][:,None,:]
    require(np.all(np.where(absent,z['b'],0)==0),'all structural absent b storage zero')
    for k in out:c.array('saved_'+k,out[k],np.where(absent,np.nan,z[k]) if k=='b' else z[k],2e-12)
    require(np.array_equal(np.isfinite(out['p']),z['p_valid']) and np.array_equal(np.isfinite(out['E']),z['E_valid']),'full saved ratio masks')
    stability={}
    with np.load(MAIN/'arrays/stability_inputs.npz',allow_pickle=False) as s:
        for key,value in [('mass',z['m']),('E',out['E'])]:
            credit,ties,eligible=fractional_credit(value)
            stability[key+'_credit']=credit;stability[key+'_ties']=ties
            c.array(key+'_top4_credit_FP32',credit.astype(np.float32),s[key+'_top4_credit'],0)
            expected=eligible if key=='mass' else eligible&(z['m']>0)
            require(np.array_equal(expected,s['mass_eligible' if key=='mass' else 'E_rank_eligible']),'rank eligibility '+key)
    valid=np.isfinite(out['E']);present=z['present'][:,None,None,:]
    invalid=int(np.count_nonzero(present&~valid));zero=int(np.count_nonzero(present&(z['m']==0)))
    require(invalid==672 and zero==88748,'invalid/zero record totals')
    emit('full_saved_formula_check.json',{'metrics':c.metrics,'violations':c.violations,'mask_differences':0,'invalid_present_E_records':invalid,'true_zero_mass_records':zero,
        'mass_boundary_tie_trials':int(stability['mass_ties'].sum()),'E_boundary_tie_trials':int(stability['E_ties'].sum()),
        'D_basis':'Each actual canonical T/I once; combined images never added again as ViT/VAE components.',
        'structural_absent_b_storage_zero_n':int(np.count_nonzero(~z['present']))*36,
        'dictionary_note':'General absent=NaN wording does not describe b intermediate storage: b=0 for not-yet-present objects; present=False and ratio masks remain correct. Clarify this explicitly in supplemental documentation.'})
    require(not c.violations,'full saved formula/credit comparison')
    return out,stability


def selection_check(z,out,keylist):
    frozen=read(MAIN/'metadata/frozen_selection.json');require(sha(MAIN/'metadata/frozen_selection.json')==FREEZE_SHA,'frozen selection SHA')
    explore=z['split']=='exploration';require(int(explore.sum())==861,'exploration turn coverage')
    require(hashlib.sha256(np.ascontiguousarray(z['m'][explore]).tobytes()).hexdigest()==frozen['exploration_m_sha256'],'freeze exploration m byte binding')
    bindings=[{'key':list(keylist[i]),'derived_sha256':str(z['derived_sha256'][i])} for i in np.flatnonzero(explore)]
    require(identity(bindings)==frozen['exploration_input_binding'],'freeze exploration source sequence binding')
    choices=frozen['choices'];require(len(choices)==96,'freeze choice coverage')
    expected=[];c=Comparisons();ties=[]
    for t in (1,2,3):
        idx=explore&(z['turn']==t);mass,mn=finite_mean(z['m'][idx]);e,en=finite_mean(out['E'][idx])
        for basis,mean in [('absolute_mass',mass),('enrichment',e)]:
            selections=fixed_heads(mean,4)
            for oi,obj in enumerate(OBJ):
                if not present_objects(t)[VIEW[oi]]:continue
                selected=selections[oi];require(selected['status']=='ok','four eligible global heads')
                if selected['cutoff_tie']:ties.append({'turn':t,'object':obj,'basis':basis})
                for rank,(l,h) in enumerate(selected['heads'],1):
                    matches=[r for r in choices if (r['turn'],r['object'],r['selection_basis'],r['selection_rank'])==(t,obj,basis,rank)]
                    require(len(matches)==1,'unique frozen candidate key');r=matches[0]
                    require((r['layer'],r['head'])==(l+1,h+1),'frozen global head identity differs')
                    for field,value in [('exploration_selection_score',mean[l,h,oi]),('exploration_mass',mass[l,h,oi]),('exploration_E',e[l,h,oi]),('mass_valid_n',mn[l,h,oi]),('E_valid_n',en[l,h,oi]),('low_mass',mass[l,h,oi]<=LOW)]:c.cell('selection/'+field,value,r[field])
                    require(r['input_version']=='target-token-region-stats-v2','freeze version')
                    expected.append({'turn':t,'object':obj,'basis':basis,'rank':rank,'layer':l+1,'head':h+1})
    fe=read(MAIN/'evidence/freeze_event.json');ce=read(MAIN/'evidence/confirmation_load_started.json');end=read(MAIN/'evidence/computation_finished.json')
    require(fe['sha256']==ce['frozen_sha256']==end['frozen_sha256']==FREEZE_SHA,'freeze event source SHA')
    require(fe['frozen_at']==frozen['frozen_at'] and fe['frozen_at']<ce['at']<end['at'] and fe['confirmation_heads_loaded'] is False and ce['freeze_verified'] is True,'freeze before confirmation event order')
    require(frozen['previous_all_data_seen'] is True,'prior all-data exposure disclosed')
    emit('independent_frozen_selection_check.json',{'passed':not c.violations,'records':96,'identities':expected,'ties_at_selection_cutoff':ties,'metrics':c.metrics,'violations':c.violations,
        'events_match':True,'main_event_order':'freeze before confirmation load; event evidence is archived main execution evidence, not a peer observation of that earlier execution',
        'scientific_label':'stability review; existing full data already seen; no unseen-data independent scientific confirmation'})
    require(not c.violations,'selection numeric discrepancy')
    return choices


def head_tables(z,out,stability,choices):
    computed={};c=Comparisons();seen=set();head=table(MAIN/'tables/head_summary.csv.gz');require(len(head)==31104,'head row coverage')
    for split in ('all','exploration','confirmation'):
        for turn in (1,2,3):
            idx=(z['turn']==turn)&((z['split']==split) if split!='all' else True);total=int(idx.sum())
            require(total=={'all':572,'exploration':287,'confirmation':285}[split],'equal-session split denominator')
            m=z['m'][idx];p=out['p'][idx];e=out['E'][idx]
            mean_m,nm=finite_mean(m);mean_p,np_=finite_mean(p);mean_e,ne=finite_mean(e)
            text=np.full(m.shape,np.nan)
            for oi in range(3):np.divide(m[...,oi],z['token_counts'][idx,oi][:,None,None],out=text[...,oi],where=z['token_counts'][idx,oi][:,None,None]>0)
            mean_text,_=finite_mean(text)
            mc=stability['mass_credit'][idx].sum(axis=0);ec=stability['E_credit'][idx].sum(axis=0)
            greater=((e>1)&np.isfinite(e)).sum(axis=0)
            def divide(x,n):return np.divide(x,n,out=np.full(x.shape,np.nan,dtype=float),where=n>0)
            values={'mean_mass':mean_m,'mean_mass_percent':mean_m*100,'mean_text_per_token':mean_text,'mean_p':mean_p,'mean_E':mean_e,
                'mass_n_valid':nm,'p_n_valid':np_,'E_n_valid':ne,'mass_top4_credit_sum':mc,'mass_top4_frequency':divide(mc,nm),'mass_top4_denominator':nm,
                'E_top4_credit_sum':ec,'E_top4_frequency':divide(ec,ne),'E_top4_denominator':ne,'E_gt1_count':greater,'E_gt1_fraction':divide(greater,ne),'E_gt1_denominator':ne,
                'zero_mass_count':(m==0).sum(axis=0),'low_mass_count':(m<=LOW).sum(axis=0),
                'invalid_E_count':np.isfinite(m).sum(axis=0)-ne}
            for oi,obj in enumerate(OBJ):
                actual=bool(present_objects(turn)[VIEW[oi]])
                for l in range(36):
                    for h in range(16):
                        row={k:float(v[l,h,oi]) for k,v in values.items()}
                        row.update(status='present' if actual else 'not_yet_present',sessions_total=total,low_mean_mass=bool(mean_m[l,h,oi]<=LOW) if actual else None)
                        computed[(split,turn,obj,l+1,h+1)]=row
    for row in head:
        k=(row['split'],int(row['turn']),row['object'],int(row['layer']),int(row['head']));require(k not in seen and k in computed,'unique full head key');seen.add(k)
        for field,value in computed[k].items():c.cell('head/'+field,value,row[field],2e-10)
    require(seen==set(computed),'complete 3*3*6*576 head identities')
    components=table(MAIN/'tables/head_image_components.csv.gz');require(len(components)==6912,'component table row count')
    cpseen=set()
    for t in (1,2,3):
        means,n=finite_mean(z['image_components'][z['turn']==t])
        for row in [r for r in components if int(r['turn'])==t]:
            image=int(row['object'][1]);mi=0 if row['component']=='vit' else 1;l=int(row['layer'])-1;h=int(row['head'])-1
            require(image<t and row['component'] in ('vit','vae'),'present component identity');k=(t,image,mi,l,h);require(k not in cpseen,'component key unique');cpseen.add(k)
            c.cell('components/mean_mass',means[l,h,image,mi],row['mean_mass']);c.cell('components/n_valid',n[l,h,image,mi],row['n_valid'],0)
    candidates=table(MAIN/'tables/candidates.csv');meta=read(MAIN/'metadata/candidates.json')
    require(len(candidates)==len(meta['candidates'])==96 and meta['selection_sha256']==FREEZE_SHA,'candidate table coverage/binding')
    by={(int(r['turn']),r['object'],r['selection_basis'],int(r['selection_rank'])):r for r in candidates};require(len(by)==96,'candidate unique key')
    for choice in choices:
        k=(choice['turn'],choice['object'],choice['selection_basis'],choice['selection_rank']);row=by[k]
        for field,value in choice.items():c.cell('candidate/'+field,value,row[field])
        require(row['frozen_selection_sha256']==FREEZE_SHA,'candidate frozen SHA')
        for split in ('exploration','confirmation','all'):
            expected=computed[(split,choice['turn'],choice['object'],choice['layer'],choice['head'])]
            for field,value in expected.items():
                name=split+'_'+field
                if name in row:c.cell('candidate/'+name,value,row[name])
        js=next(r for r in meta['candidates'] if (r['turn'],r['object'],r['selection_basis'],r['selection_rank'])==k)
        for field,value in js.items():
            if field in row:c.cell('candidate_json/'+field,value,row[field])
    fullinvalid=sum(int(row['invalid_E_count']) for k,row in computed.items() if k[0]=='all' and row['status']=='present')
    require(fullinvalid==672,'head table invalid records total')
    unique=len({(r['turn'],r['object'],r['layer'],r['head']) for r in choices})
    emit('full_head_candidate_table_check.json',{'passed':not c.violations,'head_rows':31104,'present_all_rows':6912,'structural_absence_all_rows':3456,'head_identities_per_turn':576,
        'component_rows':6912,'candidate_records':96,'unique_turn_object_candidate_heads':unique,'invalid_present_E_records':fullinvalid,'candidate_adjustments':0,
        'frequency_denominators':'finite mass n or valid E n, including true zeros; positive finite scores only receive fractional credit','metrics':c.metrics,'violations':c.violations})
    require(not c.violations,'head/candidate table comparison')
    return c.metrics


def bootstrap_outcome(z,keylist):
    # Whole cohort reshape verified lexicographic (session,turn) identities.
    sessions=sorted(set(z['session_ids'].tolist()));require(len(sessions)==572,'bootstrap session axis')
    require(keylist==[(s,t) for s in sessions for t in (1,2,3)],'shared round ordering')
    scalar=z['scalar'].reshape(572,3,6);counts=z['token_counts'].reshape(572,3,6);labels=z['IF'].reshape(572,3)
    per=np.divide(scalar[...,:3],counts[...,:3],out=np.full((572,3,3),np.nan),where=counts[...,:3]>0)
    values=np.concatenate([scalar,per],axis=-1)
    groups=z['cluster'].reshape(572,3);require(np.all(groups==groups[:,0,None]),'bootstrap original group stable across rounds')
    unique,inv=np.unique(groups[:,0],return_inverse=True)
    with np.load(MAIN/'arrays/bootstrap_draws.npz',allow_pickle=False) as saved:
        draws=saved['draw_indices'];require(np.array_equal(unique,saved['clusters']) and len(unique)==570,'independent sorted cluster mapping')
        require(int(saved['seed'])==20261013 and draws.shape==(2000,570),'bootstrap seed/draw shape')
        generated=np.random.default_rng(20261013).integers(0,570,size=(2000,570));require(np.array_equal(draws,generated),'bootstrap independent RNG sequence')
        for i in range(2000):require(np.array_equal(np.bincount(draws[i],minlength=570),saved['weights'][i]),'draw/weight identity')
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='All-NaN slice encountered')
            boot=cluster_bootstrap(values,labels,groups[:,0],seed=20261013,reps=2000,draws=draws)
        # A second hand-expanded replicate check tests duplicate groups rather
        # than agreeing merely because both implementations use bincount.
        expanded=np.concatenate([np.flatnonzero(inv==g) for g in draws[0]])
        for t in range(3):
            for score,name in [(0,'failure'),(1,'success')]:
                idx=expanded[labels[expanded,t]==score]
                expected,_=finite_mean(values[idx,t])
                require(np.allclose(expected,boot['samples'][name][0,t],atol=1e-15,equal_nan=True),'expanded same-draw replicate')
    published=table(MAIN/'tables/outcome.csv');js=read(MAIN/'summaries/outcome.json')['rows'];require(len(published)==len(js)==27,'outcome full structural coverage')
    c=Comparisons();all_rows=[]
    json_by={(r['turn'],r['object'],r['metric']):r for r in js}
    for row in published:
        t=int(row['turn']);oi=OBJ.index(row['object']);metric=row['metric'];vi=oi if metric=='mass' else 6+oi
        require(metric in ('mass','per_token') and (metric!='per_token' or oi<3),'outcome metric schema')
        present=bool(present_objects(t)[VIEW[oi]])
        j=json_by[(t,row['object'],metric)]
        for field,value in j.items():
            if field in row:c.cell('outcome_json/'+field,value,row[field],1e-10)
        if not present:
            require(row['status']=='not_yet_present' and int(row['n_success'])==int(row['n_failure'])==0,'outcome absent not zero-filled')
            require(row['difference_pp']==row['ci95_low_pp']==row['ci95_high_pp']=='','absent CI missing')
            continue
        point=boot['point'];bounds=boot['bounds']['difference'];lo,hi=bounds['percentiles'][:,t-1,vi]*100
        expected={'n_success':point['success_n'][t-1,vi],'n_failure':point['failure_n'][t-1,vi],
            'mean_success':point['success'][t-1,vi],'mean_failure':point['failure'][t-1,vi],'difference':point['difference'][t-1,vi],
            'difference_pp':point['difference'][t-1,vi]*100,'ci95_low_pp':lo,'ci95_high_pp':hi,'bootstrap_reps':2000,'bootstrap_seed':20261013,'bootstrap_valid_reps':bounds['valid_reps'][t-1,vi],
            'mean_token_count_success':float(counts[labels[:,t-1]==1,t-1,oi].mean()),'mean_token_count_failure':float(counts[labels[:,t-1]==0,t-1,oi].mean())}
        for field,value in expected.items():c.cell('outcome/'+field,value,row[field],1e-10)
        all_rows.append({'turn':t,'object':row['object'],'metric':metric,**{k:float(v) for k,v in expected.items()}})
    with (ROOT/'independent_bootstrap_results.npz').open('xb') as f:
        np.savez_compressed(f,groups=unique,session_ids=np.array(sessions),values=values,labels=labels,
            **{k:boot['samples'][k] for k in ('failure','success','difference','failure_n','success_n')})
    repeats={str(g):[sessions[i] for i in np.flatnonzero(inv==gi)] for gi,g in enumerate(unique) if np.count_nonzero(inv==gi)>1}
    emit('independent_outcome_bootstrap_check.json',{'passed':not c.violations,'present_rows_recomputed':18,'structural_absence_rows':9,'bootstrap_reps':2000,'original_groups':570,'sessions':572,
        'shared_draws_all_turns_IF_groups':True,'draws_and_weights_exact_match':True,'expanded_repeat_weight_check':True,'duplicate_original_groups':repeats,
        'units':'difference and CI multiplied by 100 -> percentage points; per-token division precedes cohort mean/bootstrap','rows':all_rows,'metrics':c.metrics,'violations':c.violations})
    require(not c.violations,'outcome/bootstrap numeric discrepancy')
    return c.metrics,all_rows


def reports_check(outcome):
    figures=read(BUNDLE/'reports/figure_manifest.json')
    require(figures['input_sha256']['head_summary']==sha(MAIN/'tables/head_summary.csv.gz') and figures['input_sha256']['outcome']==sha(MAIN/'tables/outcome.csv'),'figure source numerical bindings')
    require(read(MAIN/'summary_facts.json')==read(BUNDLE/'reports/summary_facts.json'),'shared figure/report facts')
    facts=read(MAIN/'summary_facts.json');require(facts['success_by_turn']==[354,307,287] and facts['failure_by_turn']==[218,265,285],'report IF counts')
    require(facts['candidate_rows']==96 and facts['candidate_unique_turn_object_heads']==95 and facts['E_invalid_present_total']==672 and facts['frozen_selection_sha256']==FREEZE_SHA,'report fixed-head numbers')
    for row in facts['turn3_outcome_mass']:
        actual=next(r for r in outcome if r['turn']==3 and r['object']==row['object'] and r['metric']=='mass')
        for k in ('mean_success','mean_failure','difference_pp','ci95_low_pp','ci95_high_pp'):require(abs(actual[k]-row[k])<1e-10,'report turn3 outcome value')
    # Markdown tables are numeric data too: compare every formatted outcome
    # row against independently recomputed values, including signs/units.
    prose=(BUNDLE/'reports/outcome_fragment.md').read_text();labels={'T1':'指令1','T2':'指令2','T3':'指令3','I0':'原图','I1':'历史生成图1','I2':'历史生成图2'}
    for r in outcome:
        line=f"| {labels[r['object']]} | {int(r['n_success'])} | {int(r['n_failure'])} | {r['mean_success']*100:.4f} | {r['mean_failure']*100:.4f} | {r['difference_pp']:+.4f} | [{r['ci95_low_pp']:+.4f}, {r['ci95_high_pp']:+.4f}] |"
        require(line in prose,'formatted outcome prose/table mismatch')
    head=(BUNDLE/'reports/head_fragment.md').read_text();require('不称全新独立确认' in head,'stability boundary wording')
    require('因果' in prose and ('干预' in prose or '干预' in head),'association/causal boundary text')
    emit('report_numerical_binding_check.json',{'passed':True,'formatted_outcome_rows':18,'figure_input_table_hashes_match':True,'report_summary_facts_match':True,
        'limitations':'Attention association is not causality, a history-preservation score, proof of memory heads, or an intervention-cell screening gate. Physical main original PNG reads and original official stage/result reads remain archive executor evidence.'})


def extra_cases():
    a=np.ones((1,16,1));credit,_,_=fractional_credit(a);require(np.array_equal(credit,np.full((1,16,1),.25)),'16-way tie credit')
    a=np.zeros((1,16,1));a[0,:2,0]=2;a[0,2:7,0]=1;credit,_,_=fractional_credit(a)
    require(np.all(credit[0,:2,0]==1) and np.all(credit[0,2:7,0]==.4) and np.all(credit[0,7:,0]==0),'rank4 boundary remaining slots')
    a[:]=0;credit,_,_=fractional_credit(a);require(not credit.any(),'zero creates no preference')
    a[:]=np.nan;credit,_,_=fractional_credit(a);require(not credit.any(),'invalid creates no preference')
    emit('bundle_policy_math_cases.json',{'passed':True,'cases':['16-way positive tie -> .25 per head','two greater plus five tied -> .4 each tied','zero scores no credit but finite denominators retained','invalid scores no credit','frozen original 12-case suite retained'],'new_math_origin':'explicit supplied design; not imported from main functions'})


def main():
    start=time.monotonic();require(socket.gethostname()=='aibox-r7df77faf487-f8c468557-b9c9s','target host')
    require(sha(Path(__file__).parent/'peer_math.py')==FROZEN_MATH_SHA,'frozen formula changed')
    require(sha(MAIN/'artifact_manifest.json')==MANIFEST_SHA,'main manifest identity')
    extra_cases()
    with np.load(MAIN/'arrays/session_head_inputs.npz',allow_pickle=False) as archive:
        z={k:archive[k] for k in archive.files}
    source,pairing,pm,keys=binding_audit(z);print('1716 identities and official source hash bindings checked',flush=True)
    raw=raw_peer_check(z,keys);print('879 independently recomputed raw turns compared',flush=True)
    out,stability=recompute_saved(z);print('1716 saved ratio/mask/fractional rank records recomputed',flush=True)
    choices=selection_check(z,out,keys);print('96 exploration frozen identities reselected independently',flush=True)
    heads=head_tables(z,out,stability,choices);print('31104 head rows and 96 candidate records checked',flush=True)
    bootstrap,outcome=bootstrap_outcome(z,keys);print('2000 common group bootstrap draws and all outcome rows checked',flush=True)
    reports_check(outcome)
    issues=read(ROOT/'source_binding_issues.json');require(len(issues['mismatches'])==24,'known unresolved JSON inventory')
    status='awaiting_json_supplement'
    receipt={'status':status,'numeric_checks_passed':not raw['violations'] and not any(raw['mask_changes'].values()),
        'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-start,
        'main_bundle_sha256':BUNDLE_SHA,'main_artifact_manifest_sha256':MANIFEST_SHA,'frozen_selection_sha256':FREEZE_SHA,
        'final_inputs_sha256':sha(MAIN/'metadata/final_inputs.jsonl.gz'),'frozen_peer_math_sha256':FROZEN_MATH_SHA,'peer_bundle_audit_source_sha256':sha(__file__),
        'coverage':{'unique_turns':1716,'sessions':572,'peer_raw_compared_turns':879,'head_summary_rows':31104,'image_component_rows':6912,'candidate_records':96,'invalid_present_E_records':672,'outcome_rows':27,'present_outcome_rows':18,'bootstrap_reps':2000,'original_groups':570},
        'IF_success_failure':[[354,218],[307,265],[287,285]],'raw_comparison':raw,
        'head_table_max_error':max(v.get('max_abs',0) for v in heads.values()),'bootstrap_max_error_pp':max(bootstrap[k]['max_abs'] for k in ('outcome/ci95_low_pp','outcome/ci95_high_pp')),
        'full_saved_mask_differences':0,'candidate_identity_changes':0,'unresolved_JSON_hashes':24,
        'required_supplement':['24 declared-peer JSON archive files with source-manifest json_sha256 and source_id/path binding, plus supplement size/SHA inventory; compare parsed fields against independently bound local originals, retain both hashes and do not rewrite old source manifest.'],
        'boundary':'Main physical 2288 original PNG and official stage/result file reads are hash-bound archive-executor evidence, not peer physical rereads; existing all-data exposure means stability review only; no causal/history-preservation/memory-head or intervention-screening claim.',
        'dictionary_note':'b intermediate uses 0 for structural absence (123552 layer-object records), unlike raw peer NaN; this is not an actual-object validmask difference. Clarify the generic NPZ absent=NaN wording without rewriting the old manifest.',
        'final_receipt_emitted':False,'GPU_process_changes':False}
    emit('numerical_audit_receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('status','numeric_checks_passed','coverage','head_table_max_error','bootstrap_max_error_pp','unresolved_JSON_hashes')}),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as e:
        name='main_audit_failure_'+datetime.datetime.now(datetime.timezone.utc).strftime('%H%M%S')+'.json'
        emit(name,{'error':repr(e),'peer_source_sha256':sha(__file__),'main_manifest_sha256':MANIFEST_SHA})
        raise
