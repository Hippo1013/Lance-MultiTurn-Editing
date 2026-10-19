#!/usr/bin/env python3
"""Read-only full local v2 audit; no main/historical computation imports."""
from __future__ import annotations
import os
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
import csv
import datetime
import gzip
import hashlib
import json
from pathlib import Path
import socket
import sys
import time
import numpy as np
from PIL import Image
from peer_cases import run_cases
from peer_math import BASE_OBJECTS, OBJECTS, expand_images, present_objects, summarize_steps, topk_membership, validate_split

PROJECT = Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal')
DERIVED = PROJECT/'outputs/attention_analysis/edival_extended_20261010_v1'
RAW = PROJECT/'outputs/attention_recollection/edival_semantic_20261009_v2'
OUTPUT = PROJECT/'outputs/attention_analysis/edival_preintervention_20261013_v1_peer_audit'
HOSTNAME = 'aibox-r7df77faf487-f8c468557-b9c9s'
SHAPE = (30,36,16)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(name, value):
    with (OUTPUT/name).open('x') as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def within(path, root):
    p=Path(path).resolve()
    require(p.is_relative_to(root.resolve()),f'path outside authorized root: {p}')
    return p


def rgb_identity(path):
    # RGB identity convention bound by the accepted experiment, independent
    # implementation without importing generation/image helpers.
    with Image.open(path) as image:
        rgb=image.convert('RGB')
        h=hashlib.sha256()
        h.update(('RGB:'+str(rgb.width)+':'+str(rgb.height)+':').encode('ascii'))
        h.update(rgb.tobytes())
        return h.hexdigest(),[rgb.width,rgb.height]


def layout_checks(z, j, obj):
    """Verify supports and marker exclusion directly from saved key identities.

    Not a copy of a historical layout reconstruction: check each object with
    its own saved membership, counts, trace and fine support channel.
    """
    turn=j['turn'];groups=z['group_names'].tolist();counts=z['group_token_counts']
    labels=z['token_group_ids'];fine=z['fine_key_channel'];trace=j['backend']['positive_trace']
    text_positions=z['text_key_positions'];text_turns=z['text_token_turns']
    require(len(groups)==len(set(groups))==3*turn+3,'group coverage')
    require(np.array_equal(np.bincount(labels,minlength=len(groups)),counts),'membership/token counts')
    require(j['backend']['attention']['groups']==groups,'group names vs observed JSON')
    require(j['backend']['attention']['group_token_counts']==counts.tolist(),'counts vs observed JSON')
    expected_geometry=[r for r in trace if r['kind'] in ('vit','vae')]
    require(json.loads(str(z['image_geometry_json']))==expected_geometry==obj['geometry'],'geometry identity')
    marker_positions=[]
    for t in range(1,turn+1):
        name=f'T{t}';sel=text_turns==t
        require(int(sel.sum())==counts[groups.index(name)]>0,'actual text token count')
        require(np.all(labels[text_positions[sel]]==groups.index(name)),'text membership')
        tr=[r for r in trace if r.get('role') in ('current','history') and r.get('turn')==t]
        require(len(tr)==1,'text trace identity')
        tr=tr[0];tok=obj['tokens'][name]
        require(z['text_token_ids'][sel].tolist()==tok['ids']==tr['token_ids'],'text token ids')
        require(z['text_token_offsets'][sel].tolist()==tok['offsets']==tr['offsets'],'text offsets')
        require(tok['text']==tr['text'] and tok['pieces']==[tok['text'][a:b] for a,b in tok['offsets']],'text body identity')
        lo,hi=tr['tokens']
        require(np.array_equal(text_positions[sel],np.arange(lo,hi)),'text body positions')
    for image in range(turn):
        for modality,mi,token_n in [('vit',0,576),('vae',1,1024)]:
            name=f'I{image}_{modality}';gidx=groups.index(name)
            tr=[r for r in expected_geometry if r['image_index']==image and r['kind']==modality]
            require(len(tr)==1,'image geometry identity')
            tr=tr[0];lo,hi=tr['spatial_tokens'];markers=tr['marker_key_positions']
            require(hi-lo==counts[gidx]==token_n,'spatial token count')
            require(np.all(labels[lo:hi]==gidx),'spatial membership')
            require(np.count_nonzero(labels==gidx)==hi-lo,'spatial membership excludes extras')
            require(np.all(labels[markers]==groups.index('context_other')),'image markers excluded from mass')
            require(np.all(fine[markers]==-1),'image markers excluded from fine support')
            channel=fine[lo:hi]-128*image-64*mi
            require(channel.min()==0 and channel.max()==63,'fine support channel range')
            require(np.array_equal(np.bincount(channel,minlength=64),z['region_token_counts'][image,mi].ravel()),'region count binding')
            require(np.all(z['region_token_counts'][image,mi]==(9 if mi==0 else 16)),'spatial patch counts')
            require(tr['cache_identity_verified'] is True,'cache identity flag')
            marker_positions.extend(markers)
    require(np.array_equal(marker_positions,z['image_marker_key_positions']),'independent marker axes')
    require(z['target_query_count'].item()==1024,'query count')


def difference(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    require(a.shape==b.shape,'comparison shape mismatch')
    require(np.array_equal(np.isfinite(a),np.isfinite(b)),'comparison finite mask mismatch')
    return float(np.max(np.abs(a-b),initial=0))


def support_check(z, base, turn):
    """Nine representative turns: every saved text token/region, every S/L/H.

    Raw grouped means and fine support means are separate saved estimators;
    their known FP16/FP32 extraction differences are recorded, not forced
    into identity. Grouped means define mass under the computation contract.
    """
    text=z['text_mean'].astype(float);regions=z['region_mean'].astype(float)
    require(text.shape[:3]==SHAPE and regions.shape==(*SHAPE,turn,2,8,8),'fine support shape')
    require(np.isfinite(text).all() and (text>=0).all(),'text support nonnegative')
    require(np.isfinite(regions).all() and (regions>=0).all(),'region support nonnegative')
    rows=[]
    for idx,name in enumerate(BASE_OBJECTS):
        if not present_objects(turn)[idx]:
            continue
        if name.startswith('T'):
            fine=text[...,z['text_token_turns']==int(name[1])].sum(axis=-1)
        else:
            fine=regions[...,int(name[1]),0 if name.endswith('vit') else 1,:,:].sum(axis=(-2,-1))
        err=difference(base[...,idx],fine)
        require(err<1e-3,f'fine/group support mismatch {name}')
        # A scalar fsum provides an independent summation algorithm over the
        # complete 30x36x16 group, in addition to numpy axis reductions.
        import math
        fsum_mean=math.fsum(float(v) for v in base[...,idx].ravel())/np.prod(SHAPE)
        numpy_mean=float(base[...,idx].mean())
        rows.append({'object':name,'records':int(np.prod(SHAPE)),
                     'fine_vs_group_max_abs':err,'fine_vs_group_scalar_abs':abs(float(fine.mean())-numpy_mean),
                     'fsum_vs_numpy_scalar_abs':abs(fsum_mean-numpy_mean)})
    return rows


def prepare():
    require(socket.gethostname()==HOSTNAME,'hostname mismatch')
    started=now();tic=time.monotonic()
    require(not (OUTPUT/'preparation_receipt.json').exists(),'completed preparation already exists; do not overwrite')
    cases=run_cases();write_json('math_cases.json',cases);require(cases['passed'],'contract examples failed')
    source=DERIVED/'metadata/source_manifest.jsonl.gz'
    design_path=DERIVED/'metadata/design.json';design=load_json(design_path)
    require(sha(source)==design['source_manifest_sha256'],'source manifest vs design SHA')
    with gzip.open(source,'rt') as f:rows=[json.loads(line) for line in f]
    require(len(rows)==1716 and len({r['source_id'] for r in rows})==1716,'full manifest coverage')
    require({r['attention_version'] for r in rows}=={'target-token-region-stats-v2'},'mixed source version')
    require({r['input_protocol'] for r in rows}=={'lance-history-chat-v1'},'mixed history protocol')
    require({r['branch'] for r in rows}=={'positive'},'branch')
    split=validate_split(rows,design)
    local=[r for r in rows if r['host']=='a800_1']
    ids=sorted({r['session_id'] for r in local},key=lambda s:int(s.split('/')[1]))
    require(len(local)==879 and len(ids)==293,'local manifest coverage')
    require({r['hostname'] for r in local}=={HOSTNAME},'source host binding')
    local=sorted(local,key=lambda r:(ids.index(r['session_id']),r['generation_turn']))
    derived_manifest_path=DERIVED/'a800_1_manifest.json';dm=load_json(derived_manifest_path)
    status=load_json(DERIVED/'a800_1_status.json')
    require(status['manifest_sha256']==sha(derived_manifest_path),'derived manifest/status SHA')
    require(status['stage']=='computed' and status['sessions_done']==293 and status['turns_done']==879,'derived completion')
    require(dm['host']=='a800_1' and dm['task_id']==design['task_id'],'derived manifest host/task')
    entries={r['path']:r for r in dm['files']}
    require(len(entries)==len(dm['files']),'duplicate derived manifest files')
    expected_arrays={f'arrays/{r["session_id"]}/turn_{r["generation_turn"]}.npz' for r in local}
    expected_objects={f'objects/{r["session_id"]}/turn_{r["generation_turn"]}.json' for r in local}
    for folder,expected in [('arrays',expected_arrays),('objects',expected_objects)]:
        actual={str(p.relative_to(DERIVED)) for p in (DERIVED/folder).rglob('*') if p.is_file()}
        listed={p for p in entries if p.startswith(folder+'/')}
        require(actual==listed==expected,f'{folder} full file coverage')
    # Every manifest file (including old paired outputs) gets byte/SHA
    # verification. Their unrelated nonlinear formulas are not recomputed.
    for name,entry in entries.items():
        p=within(DERIVED/name,DERIVED)
        require(p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256'],f'derived hash: {name}')
    completion_path=RAW/'validation/recollection_independent_completion.json'
    completion=load_json(completion_path)
    require(completion['status']=='passed' and completion['sessions']==293 and completion['turns']==879,'existing raw acceptance')
    local_acceptance_path=PROJECT/'outputs/attention_analysis/edival_semantic_20261009_v2/local_acceptance.json'
    local_acceptance=load_json(local_acceptance_path)
    require(local_acceptance['status']=='passed' and local_acceptance['collection_validation_sha256']==sha(completion_path),'local acceptance/completion SHA')
    cr={(r['session_id'],r['turn']):r for r in completion['records']}
    require(len(cr)==879,'raw acceptance record coverage')
    session_receipts={s:load_json(DERIVED/'receipts'/(s.replace('/','__')+'.json')) for s in ids}
    # Representative support audit plan is fixed before reading raw arrays.
    object_meta={r['source_id']:load_json(DERIVED/f'objects/{r["session_id"]}/turn_{r["generation_turn"]}.json') for r in local}
    reps=[]
    for run in ('full_gpu0','full_gpu1'):
        choices=[r['session_id'] for r in local if run in Path(r['original_path']).parts]
        require(bool(choices),f'local source shard {run} empty')
        reps.append(min(choices,key=lambda s:int(s.split('/')[1])))
    longest=max(ids,key=lambda s:sum(len(t['ids']) for t in object_meta[f'{s}/turn_3']['tokens'].values()))
    reps.append(longest)
    if len(set(reps))<3:
        reps.append(next(s for s in ids if s not in reps))
    reps=sorted(set(reps),key=lambda s:int(s.split('/')[1]))
    plan={'at':now(),'representative_sessions':reps,'representative_turns':[1,2,3],
          'selection':'lowest numeric session in each local recollection shard plus longest three-turn text body; fixed before raw reads',
          'formula_scope':'all 879: raw grouped object mass, density, step/head/process/scalar means, p/E, masks, top4; representatives: every fine text token and spatial region',
          'source_manifest_sha256':sha(source),'derived_manifest_sha256':sha(derived_manifest_path),
          'code_sha256':{p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}}
    write_json('pre_raw_plan.json',plan)
    n=len(ids);indices={s:i for i,s in enumerate(ids)}
    stored={
        'session_ids':np.array(ids),'turns':np.arange(1,4),'objects':np.array(OBJECTS),'primitive_objects':np.array(BASE_OBJECTS),
        'groups':np.array([split[s]['cluster'] for s in ids]),'splits':np.array([split[s]['split'] for s in ids]),
        'source_sha256':np.empty((n,3),dtype='U64'),
        'scalar_mass':np.full((n,3,12),np.nan),'primitive_per_token':np.full((n,3,9),np.nan),
        'token_counts':np.full((n,3,9),np.nan),'mass':np.full((n,3,36,16,12),np.nan),
        'p':np.full((n,3,36,16,12),np.nan),'E':np.full((n,3,36,16,12),np.nan),
        'b':np.full((n,3,36,12),np.nan),'D':np.full((n,3,36,16),np.nan),
        'process_mass':np.full((n,3,30,36,12),np.nan),'step_mass':np.full((n,3,30,12),np.nan),
        'valid_E':np.zeros((n,3,36,16,12),bool),
        'mass_top4':np.full((n,3,36,16,12),np.nan),'E_top4':np.full((n,3,36,16,12),np.nan),
        'mass_top4_cutoff_tie':np.zeros((n,3,36,12),bool),'E_top4_cutoff_tie':np.zeros((n,3,36,12),bool),
    }
    maxima={};support_rows=[];json_hash_mismatches=[];missing_ancestors={'declared_peer_json':0,'official_receipt':0}
    seen={s:set() for s in ids};image_identity={};timesteps=None;total_bytes=0
    evidence=(OUTPUT/'source_checks.jsonl').open('x')
    scalars=(OUTPUT/'independent_scalars.csv').open('x',newline='')
    csv_writer=csv.writer(scalars);csv_writer.writerow(['session_id','turn','object','presence','mass','per_token','actual_token_count','source_sha256'])
    try:
        for number,row in enumerate(local,1):
            sid=row['session_id'];t=int(row['generation_turn']);i=indices[sid];ti=t-1
            require(t in (1,2,3) and t not in seen[sid],'turn coverage/duplicate');seen[sid].add(t)
            path=within(row['original_path'],RAW);json_path=path.with_name(f'turn_{t}.json')
            require(path==within(row['resolved_path'],RAW),'source original/resolved path identity')
            require(path.stat().st_size==row['bytes'],'raw byte count')
            raw_sha=sha(path);total_bytes+=path.stat().st_size
            require(raw_sha==row['sha256'],'raw attention SHA')
            json_sha=sha(json_path)
            json_hash_matches=json_sha==row['json_sha256']
            if not json_hash_matches:
                # A source mismatch is never silently accepted. Continue the
                # separately authorized numerical preparation ONLY when the
                # actual file matches the earlier local acceptance below.
                # Overall source acceptance remains false until reconciled.
                json_hash_mismatches.append({'source_id':row['source_id'],'local_path':str(json_path),
                    'actual_local_sha256':json_sha,'declared_peer_sha256':row['json_sha256'],
                    'status':'unresolved_manifest_json_hash_mismatch','local_acceptance_receipt_sha256':cr[(sid,t)]['receipt_sha256']})
            missing_ancestors['declared_peer_json']+=int(not Path(row['json_path']).is_file())
            missing_ancestors['official_receipt']+=int(not Path(row['receipt_path']).is_file())
            j=load_json(json_path);obj=object_meta[row['source_id']]
            require(j['session_id']==sid and j['turn']==t,'observed session/turn identity')
            require(j['input_hashes']==row['input_hashes'] and j['output_hash']==row['output_hash'],'observed RGB identities')
            require(j['session_fingerprint']==row['session_fingerprint'],'observed session fingerprint')
            require(j['original_attention_sha256']==row['source_original_attention_sha256'],'historical attention hash link')
            require(j['original_turn_json_sha256']==row['source_original_turn_json_sha256'],'historical JSON hash link')
            require(j['runtime_manifest_sha256']==completion['runtime_manifest_sha256'] and j['runtime_sources']==completion['runtime_sources'],'accepted runtime link')
            require(j['runtime_sources']['attention.py']==row['source_code_hashes']['src/lance_mice/attention.py'],'attention implementation hash link')
            require(j['recollection_settings']['model_revision']==row['model_revision']==j['source_model_settings']['model_revision'],'model revision identity')
            require(j['backend']['protocol']==row['input_protocol'] and j['backend']['attention']['version']==row['attention_version'],'JSON protocol/version')
            require(j['backend']['image_hashes']==row['input_hashes'] and j['backend']['attention']['sha256']==raw_sha and j['backend']['attention']['branch']=='positive','backend identity')
            require(obj['session_id']==sid and obj['turn']==t and obj['image_hashes']==row['input_hashes'] and obj['source_sha256']==raw_sha,'objects source/identity')
            rgb_hash,rgb_size=rgb_identity(path.with_name(f'turn_{t}.png'))
            require(rgb_hash==row['output_hash'] and rgb_size==[512,512],'physical generated RGB identity')
            image_identity[(sid,t)]=rgb_hash
            require(len(row['input_hashes'])==t and row['input_hashes'][0]==split[sid]['cluster'],'history/group identity')
            for previous in range(1,t):
                require(row['input_hashes'][previous]==image_identity[(sid,previous)],'physical history image identity')
            acceptance=cr[(sid,t)]
            require(acceptance['receipt_sha256']==json_sha and acceptance['attention_sha256']==raw_sha and acceptance['output_rgb_sha256']==rgb_hash,'raw acceptance record hashes')
            receipt=session_receipts[sid];require(receipt['status']=='passed' and receipt['session_id']==sid and receipt['identity_checked'] is True,'derived session receipt')
            matches=[r for r in receipt['records'] if r['source_id']==row['source_id']]
            require(len(matches)==1 and matches[0]['source_sha256']==raw_sha,'derived receipt/source SHA')
            array_name=f'arrays/{sid}/turn_{t}.npz'
            require(matches[0]['output']==array_name and matches[0]['output_sha256']==entries[array_name]['sha256'],'derived receipt/output SHA')
            with np.load(path,allow_pickle=False) as z, np.load(DERIVED/array_name,allow_pickle=False) as derived:
                require(str(z['protocol'])=='target-token-region-stats-v2','raw protocol')
                require(np.array_equal(z['layer_ids'],np.arange(36)) and np.array_equal(z['layer_ids'],derived['layer_ids']),'layer identity')
                steps=z['timesteps'];require(steps.shape==(30,) and np.isfinite(steps).all() and (np.diff(steps)<0).all(),'step axis')
                if timesteps is None:timesteps=steps.copy()
                require(np.array_equal(steps,timesteps) and np.array_equal(steps,derived['timesteps']),'full step identity')
                require(str(derived['source_sha256'])==raw_sha,'derived array source SHA')
                layout_checks(z,j,obj)
                groups=z['group_names'].tolist();stat=z['stat_names'].tolist();stats=z['group_stats']
                require(stats.shape==(*SHAPE,len(groups),5) and set(stat)=={'mean','std','p10','p50','p90'},'raw group/stat axes')
                group_mass=stats[...,stat.index('mean')].astype(float)
                require(np.isfinite(group_mass).all() and (group_mass>=0).all(),'raw mass finite nonnegative')
                conservation=float(np.max(np.abs(group_mass.sum(axis=-1)-1)))
                require(conservation<1e-3,'raw probability conservation')
                maxima['raw_probability_sum_error']=max(maxima.get('raw_probability_sum_error',0),conservation)
                present=present_objects(t)[:9];base=np.full((*SHAPE,9),np.nan);counts=np.full(9,np.nan)
                for oi,name in enumerate(BASE_OBJECTS):
                    if present[oi]:
                        gi=groups.index(name);base[...,oi]=group_mass[...,gi];counts[oi]=z['group_token_counts'][gi]
                result=summarize_steps(base,counts,t)
                full=expand_images(base);full[...,~present_objects(t)]=np.nan
                process=np.mean(full,axis=2);step=np.mean(full,axis=(1,2))
                result['process_mass']=process;result['step_mass']=step
                names=derived['names'].tolist();metrics={}
                # Compare raw record means at all relevant aggregation axes.
                for oi,name in enumerate(BASE_OBJECTS):
                    if not present[oi]:continue
                    for metric,raw in [('mass',base[...,oi]),('density',base[...,oi]/counts[oi])]:
                        ni=names.index(name+':'+metric)
                        axes={'scalar':np.mean(raw),'head':np.mean(raw,axis=0),'process':np.mean(raw,axis=2),'step':np.mean(raw,axis=(1,2))}
                        require(int(derived['n_valid'][ni])==int(np.prod(SHAPE)),'derived valid mass/density count')
                        for field,expected in axes.items():
                            err=difference(expected,derived[field][...,ni]);key=field+'_'+metric+'_max_abs'
                            metrics[key]=max(metrics.get(key,0),err);maxima[key]=max(maxima.get(key,0),err)
                            require(err< (1e-12 if field=='scalar' else 6e-8),f'derived {field}/{metric} mismatch: {sid}/{t}/{name}')
                if sid in reps:
                    fine=support_check(z,base,t)
                    support_rows.append({'source_id':row['source_id'],'source_sha256':raw_sha,'objects':fine,'derived_errors':metrics})
                for key in ('scalar_mass','primitive_per_token','token_counts','mass','p','E','b','D','valid_E','process_mass','step_mass'):
                    stored[key][i,ti]=result[key]
                stored['source_sha256'][i,ti]=raw_sha
                for metric in ('mass','E'):
                    ranked=topk_membership(result[metric]);stored[metric+'_top4'][i,ti]=ranked['membership']
                    stored[metric+'_top4_cutoff_tie'][i,ti]=ranked['cutoff_tie']
                for oi,name in enumerate(OBJECTS):
                    actual=present_objects(t)[oi]
                    scalar=result['scalar_mass'][oi]
                    count=counts[oi] if oi<9 else 1600
                    density=result['primitive_per_token'][oi] if oi<9 else (scalar/count if actual else np.nan)
                    csv_writer.writerow([sid,t,name,'present' if actual else 'not_yet_present',float(scalar) if actual else '',float(density) if actual else '',int(count) if actual else '',raw_sha])
            evidence.write(json.dumps({'source_id':row['source_id'],'version':row['attention_version'],'raw_sha256':raw_sha,'observed_json_sha256':json_sha,
                'derived_array_sha256':entries[array_name]['sha256'],'derived_object_sha256':entries[f'objects/{sid}/turn_{t}.json']['sha256'],
                'output_rgb_sha256':rgb_hash,'manifest_json_sha_match':json_hash_matches,'historical_links_match':True,'layout_identity_passed':True,'formula_axes_passed':True,'errors':metrics})+'\n')
            if number%60==0 or number==len(local):
                evidence.flush();scalars.flush();print(f'checked {number}/879; elapsed {time.monotonic()-tic:.1f}s',flush=True)
    finally:
        evidence.close();scalars.close()
    require(all(turns=={1,2,3} for turns in seen.values()),'complete local turn coverage')
    require(len(support_rows)==len(reps)*3>=9,'representative support coverage')
    stored['timesteps']=timesteps;stored['source_manifest_sha256']=np.array(sha(source))
    stored['derived_manifest_sha256']=np.array(sha(derived_manifest_path))
    stored['peer_math_sha256']=np.array(sha(Path(__file__).parent/'peer_math.py'))
    with (OUTPUT/'local_independent_values.npz').open('xb') as f:
        np.savez_compressed(f,**stored)
    write_json('representative_support_checks.json',{'scope':'all saved fine text tokens and 8x8 ViT/VAE regions across every 30x36x16 record for selected turns','turns':support_rows})
    write_json('source_binding_issues.json',{'status':'needs_reconciliation' if json_hash_mismatches else 'passed',
        'observed_json_manifest_match_n':879-len(json_hash_mismatches),'mismatches':json_hash_mismatches,
        'required_resolution':'Supply the hash-bound declared peer JSONs and explain their exact differences against these locally accepted observed JSONs. Do not silently replace the manifest or waive the hashes.'})
    write_json('verified_split.json',{'source_manifest_sha256':sha(source),'existing_design_sha256':sha(design_path),'full_sessions':572,'original_groups':570,'split':split})
    receipt={
        'stage':'prepared_waiting_main_bundle','local_checks_passed':not json_hash_mismatches,'numeric_checks_passed':True,
        'source_binding_passed':not json_hash_mismatches,'hostname':socket.gethostname(),'started_at':started,'finished_at':now(),'elapsed_seconds':time.monotonic()-tic,
        'coverage':{'full_manifest_sessions':572,'full_manifest_turns':1716,'full_original_groups':570,'local_sessions':293,'local_turns':879,'local_arrays':879,'local_objects':879,'derived_manifest_files_hashed':len(entries),
                    'raw_attention_bytes_hashed':total_bytes,'raw_group_formula_turns':879,'physical_generated_rgb_checked':879,'fine_support_formula_turns':len(support_rows),'fine_support_sessions':reps},
        'math_cases':cases,'max_absolute_errors':maxima,
        'source_binding':{'source_manifest_sha256':sha(source),'existing_design_sha256':sha(design_path),'derived_manifest_sha256':sha(derived_manifest_path),'raw_acceptance_sha256':sha(completion_path),
                          'local_acceptance_sha256':sha(local_acceptance_path),'observed_json_manifest_match_n':879-len(json_hash_mismatches),'unresolved_json_hash_mismatch_n':len(json_hash_mismatches)},
        'missing_local_ancestor_files':missing_ancestors,
        'limitations':[
            'Source peer JSON paths are unavailable here. Local observed JSONs are all rehashed; any manifest mismatches remain explicitly unresolved. Each actual local JSON is bound to the earlier local acceptance, and RGB/fingerprint/history identities are checked separately.',
            'Original first-input image pixels, original v1 attention, original inference session JSON and official scoring receipts are not rehashed here. Stored historical hashes are checked as links, not claimed as physical ancestor verification.',
            'Every local v2 grouped object mass/density reduction is recomputed; fine-support versus grouped estimators are checked only on the preselected representative turns. Other historical nonlinear metrics are not recomputed.',
            'Full cohort IF matching, clustered confidence intervals, full head summaries and frozen fixed-head verification await the main bundle; no IF or candidates are invented.',
            'Existing split is reused; later confirmation is stability review, not unseen-data independent scientific validation. Candidates must not be labelled memory heads or used to exclude intervention cells.'
        ],
        'waiting_bundle_fields':[
            'Resolve source_binding_issues.json: provide hash-bound declared peer JSON files and exact differences for any local/manifest JSON SHA mismatches before overall acceptance.',
            'Final main manifest and its SHA256; artifact byte/SHA inventory, main source/IF/design/code bindings.',
            'All 572x3 source-aligned official IF rows, generated RGB identities, complete input histories/session fingerprints, valid/invalid/missing/pending-review states and scoring provenance.',
            'Original 570 RGB group identities and unchanged exploration/confirmation split.',
            'New bootstrap seed, RNG type, group order and preferably 2000x570 draw indices or replicate values for exact same-draw comparison; percentile/CI definition.',
            'All 572x3 relevant primitive step-mean head masses and token counts, file ordering/source bindings, full 576-head mean mass/p/E, E>1 valid n, mass/E top4 frequencies and tie/zero rules.',
            'Exploration-only frozen global four-head lists per turn/object/metric, their SHA/time/event order and confirmation results; precise combined-image versus modality naming.'
        ],
        'code_sha256':{p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
        'gpu_scope':'CPU-only numpy/PIL; no CUDA/model/score/inference imports; no other process modifications; terminal snapshot recorded separately'
    }
    write_json('preparation_receipt.json',receipt)
    print(json.dumps({'stage':receipt['stage'],'coverage':receipt['coverage'],'max_absolute_errors':maxima},ensure_ascii=False),flush=True)


if __name__=='__main__':
    try:
        prepare()
    except BaseException as exc:
        if not (OUTPUT/'prepare_failure.json').exists():
            write_json('prepare_failure.json',{'at':now(),'error':repr(exc),'code_sha256':sha(__file__)})
        raise
