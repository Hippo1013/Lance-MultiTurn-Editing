#!/usr/bin/env python3
"""Build identity pairing, freeze discovery heads, then analyze all sessions."""
from __future__ import annotations
import argparse, collections, gzip, platform, shutil, subprocess, sys
from common import *

def snapshot(phase, scratch):
    def cmd(args):
        p = subprocess.run(args, text=True, capture_output=True)
        return {'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
    ps = cmd(['ps', '-eo', 'pid,ppid,etimes,comm,args', '--sort=pid'])
    ps['stdout'] = '\n'.join(line for line in ps['stdout'].splitlines()
                              if any(s in line.lower() for s in ['python', 'monitor', 'watch_dog', 'burn', 'pilot']))
    gpu = cmd(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,utilization.gpu', '--format=csv,noheader'])
    gpu_processes = cmd(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory', '--format=csv,noheader'])
    protected = [EXT/'metadata/source_manifest.jsonl.gz', EXT/'metadata/design.json', EXT/'artifact_manifest.json',
                 EXT/'completion.json', SEM/'local_acceptance.json', SCORE/'manifest.json', SCORE/'summary.json',
                 SCORE/'validation.json', SCORE/'completion.json', MIGRATION]
    # Git is unavailable on this instance. Inspect the existing index without
    # installing software or changing any repository state.
    git_state = {'executable_available': bool(shutil.which('git')),
                 'head': (PROJECT/'.git/HEAD').read_text().strip(),
                 'index_sha256': sha(PROJECT/'.git/index'),
                 'top_level_existing': sorted(p.name for p in PROJECT.iterdir())}
    if git_state['executable_available']:
        git_state['status'] = cmd(['git', '-C', str(PROJECT), 'status', '--short'])
    else:
        import struct, zlib
        raw = (PROJECT/'.git/index').read_bytes(); assert raw[:4] == b'DIRC'
        version, count = struct.unpack('>II', raw[4:12]); assert version == 2
        offset = 12; tracked = []
        for _ in range(count):
            start = offset; oid = raw[offset+40:offset+60].hex()
            end = raw.index(b'\0', offset+62); name = raw[offset+62:end].decode()
            offset = start + ((end+1-start+7)//8)*8
            p = PROJECT/name
            actual = hashlib.sha1(b'blob '+str(p.stat().st_size).encode()+b'\0'+p.read_bytes()).hexdigest() if p.is_file() else None
            tracked.append({'path': name, 'index_blob': oid, 'worktree_blob': actual, 'changed': actual != oid})
        git_state['tracked_index_check'] = tracked
        git_state['limitation'] = 'git executable absent; tracked-index comparison and scoped file inventory used, no global untracked traversal'
    scoped = []
    for directory in [PROJECT/'analysis/imgedit_attention_stage0', SOURCE]:
        if directory.is_dir():
            for p in sorted(directory.glob('*')):
                if p.is_file(): scoped.append({'path': str(p), 'sha256': sha(p), 'mtime_ns': p.stat().st_mtime_ns})
    write(ROOT/f'evidence/resources_{phase}.json', dict(at=now(), hostname=platform.node(),
          python=sys.version, numpy=np.__version__, cpu_only=True, scratch=str(scratch),
          env={k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','MPLCONFIGDIR']},
          processes=ps, gpu=gpu, gpu_processes=gpu_processes, git=git_state, scoped_existing_files=scoped,
          protected=[{'path':str(p),'sha256':sha(p)} for p in protected if p.is_file()],
          actions='read-only; no GPU, burn, monitor, pilot, inference or scoring state mutation'))

class Inputs:
    def __init__(self): self.files = {}
    def bind(self, p, expected=None):
        p = Path(p)
        if str(p) not in self.files:
            self.files[str(p)] = {'path':str(p), 'sha256':sha(p), 'bytes':p.stat().st_size}
        v = self.files[str(p)]
        if expected is not None: assert v['sha256'] == expected, ('input SHA mismatch', str(p))
        return v['sha256']
    def j(self, p, expected=None): self.bind(p, expected); return read(p)

def pairing(inputs):
    source_manifest = EXT/'metadata/source_manifest.jsonl.gz'
    inputs.bind(source_manifest); inputs.bind(SEM/'metadata/source_manifest.jsonl.gz')
    assert sha(source_manifest) == sha(SEM/'metadata/source_manifest.jsonl.gz')
    with gzip.open(source_manifest, 'rt') as f: items = [json.loads(x) for x in f]
    items.sort(key=lambda x: (x['session_id'], x['generation_turn']))
    assert len(items) == 1716 and len({(x['session_id'],x['generation_turn']) for x in items}) == 1716
    assert {x['attention_version'] for x in items} == {'target-token-region-stats-v2'}
    assert {x['source_run'] for x in items} == {'edival_semantic_20261009_v2'}
    assert {x['input_protocol'] for x in items} == {'lance-history-chat-v1'}
    assert all(x['sha256_verified'] and x['index_identity_verified'] for x in items)
    old_design = inputs.j(EXT/'metadata/design.json')
    assert old_design['source_manifest_sha256'] == inputs.bind(source_manifest)
    inputs.bind(SEM/'local_acceptance.json', old_design['source_acceptance_sha256'])
    completion = inputs.j(EXT/'completion.json'); assert completion['status']=='passed'
    artifact = inputs.j(EXT/'artifact_manifest.json', completion['scientific_manifest_sha256'])
    accepted = {x['path']:x for x in artifact['files']}
    migration = inputs.j(MIGRATION); assert migration['status']=='passed'
    def resolve(p):
        for old,new in sorted(migration['path_prefix_mapping'].items(),key=lambda x:-len(x[0])):
            if p == old or p.startswith(old+'/'): return Path(new+p[len(old):])
        return Path(p)
    manifest = inputs.j(SCORE/'manifest.json'); manifest_sha = inputs.bind(SCORE/'manifest.json')
    summary = inputs.j(SCORE/'summary.json'); score_validation = inputs.j(SCORE/'validation.json')
    assert manifest['protocol']=='edival-official-multipass-v1' and manifest['mode']=='multipass'
    assert manifest['session_count']==572 and manifest['turn_count']==1716
    assert score_validation['status']=='passed' and score_validation['manifest_sha256']==manifest_sha
    assert inputs.j(SCORE/'completion.json')['state']=='completed'
    inf = resolve(manifest['inference']); run = inputs.j(inf/'run/run.json')
    assert run['fingerprint']==manifest['run_fingerprint']
    assert run['settings']['protocol']=='lance-history-chat-v1'
    inputs.bind(inf/'validation.json',manifest['inference_validation_sha256'])
    inputs.bind(inf/'completion.json',manifest['inference_completion_sha256'])
    sessions = {f'edival/{r["index"]}':r for r in manifest['sessions']}
    assert set(sessions)=={x['session_id'] for x in items}
    from PIL import Image
    joined={}; actual_images=0
    for sid, record in sessions.items():
        assert len(record['images'])==4 and len(record['turn_records'])==3
        actual_rgb=[]
        for image in record['images']:
            p=resolve(image['path']); inputs.bind(p,image['sha256'])
            with Image.open(p) as im:
                im=im.convert('RGB'); assert im.size==(512,512)
                rgb=hashlib.sha256(f'RGB:{im.width}:{im.height}:'.encode()+im.tobytes()).hexdigest()
            assert rgb==image['pixel_sha256']; actual_rgb.append(rgb); actual_images+=1
        spec=inputs.j(resolve(record['session_record']['path']),record['session_record']['sha256'])
        assert spec['session_id']==sid and spec['source_hash']==actual_rgb[0]
        assert spec['instructions']==[x['instruction'] for x in record['turns']]
        stage_path=SCORE/'stages/if'/f'{record["index"]}.json'
        stage=inputs.j(stage_path,score_validation['stage_sha256'][f'if/{record["index"]}'])
        assert stage['stage']=='if' and stage['index']==record['index']
        assert stage['input_identity']==identity(record) and stage['manifest_sha256']==manifest_sha
        result_path=SCORE/'results/multipass'/f'{record["index"]}_input_raw.json'
        result=inputs.j(result_path)
        for t in range(1,4):
            rr=record['turn_records'][t-1]
            original=inputs.j(resolve(rr['path']),rr['sha256'])
            row=result.get(str(t),{}); obs=stage.get('turns',{}).get(str(t),{})
            reasons=[]
            if stage.get('status')!='passed': reasons.append('pending_or_invalid_stage')
            score=row.get('instruction_following')
            if score is None: reasons.append('missing_IF')
            elif isinstance(score,bool) or not isinstance(score,(int,float)) or score not in [0,1]: reasons.append('invalid_IF')
            if obs.get('score')!=score: reasons.append('result_stage_IF_mismatch')
            assert original['turn']==t and original['session_fingerprint']==spec['fingerprint']
            assert original['input_hashes']==actual_rgb[:t] and original['output_hash']==actual_rgb[t]
            assert original['backend']['protocol']==run['settings']['protocol']
            assert original['instruction']==record['turns'][t-1]['instruction']==row.get('instruction')
            assert row['task_type']==record['turns'][t-1]['task_type']
            meta=row['meta']
            assert meta['index']==record['index'] and meta['turn']==t
            # Identity is established by SHA and actual RGB, not these filenames.
            for k,imindex in [('base_image_path',0),('src_image_path',t-1),('target_image_path',t)]:
                assert inputs.bind(resolve(meta[k]))==record['images'][imindex]['sha256']
            joined[sid,t]=(record,spec,original,row,stage,result_path,stage_path,reasons)
    pairs=[]; context={}; objects_status=[]
    for item in items:
        sid=item['session_id'];t=item['generation_turn']
        record,spec,original,row,stage,result_path,stage_path,reasons=joined[sid,t]
        j=inputs.j(item['json_path'],item['json_sha256'])
        receipt=inputs.j(item['receipt_path'],item['receipt_sha256'])
        assert receipt['status']=='passed' and receipt['fingerprint']==manifest['run_fingerprint']
        assert receipt['session_fingerprint']==item['session_fingerprint']==spec['fingerprint']==j['session_fingerprint']
        assert inputs.bind(resolve(record['session_record']['path']))==item['session_json_sha256']
        assert j['original_turn_json_sha256']==item['source_original_turn_json_sha256']==record['turn_records'][t-1]['sha256']
        assert j['original_attention_sha256']==item['source_original_attention_sha256']==receipt['attention'][f'turn_{t}.attention.npz']['sha256']
        assert j['input_hashes']==j['backend']['image_hashes']==item['input_hashes']==original['input_hashes']
        assert j['output_hash']==item['output_hash']==original['output_hash']
        assert j['source_model_settings']==spec['settings']
        assert j['turn']==t and j['session_id']==sid and j['mode']=='observed'
        a=j['backend']['attention']
        assert a['version']==item['attention_version'] and a['sha256']==item['sha256'] and a['branch']=='positive'
        assert j['backend']['cache_identity_audit']['status']=='passed'
        design=old_design['split'][sid]; assert design['cluster']==item['input_hashes'][0]
        geometry=j['backend']['positive_trace'];counts=[];present=[]
        for oi,o in enumerate(OBJECTS):
            exists=(oi<3 and oi+1<=t) or (oi>=3 and oi-3<t)
            n=0
            if exists:
                if o.startswith('T'):
                    tr=next(x for x in geometry if x.get('role') in ['history','current'] and x['turn']==int(o[1:]))
                    n=len(tr['token_ids']);assert n==tr['tokens'][1]-tr['tokens'][0]>0
                    assert n==a['group_token_counts'][a['groups'].index(o)]
                    assert tr['text']==spec['instructions'][int(o[1:])-1]
                else:
                    for mod,token_n in [('vit',576),('vae',1024)]:
                        tr=next(x for x in geometry if x['kind']==mod and x['image_index']==int(o[1:]))
                        assert tr['cache_identity_verified'] and tr['spatial_tokens'][1]-tr['spatial_tokens'][0]==token_n
                        assert a['group_token_counts'][a['groups'].index(o+'_'+mod)]==token_n
                        lo,hi=tr['tokens']; sp=tr['spatial_tokens']
                        assert sp==([lo+1,hi-1] if mod=='vit' else [lo+2,hi])
                        assert tr['marker_key_positions']==([lo,hi-1] if mod=='vit' else [lo,lo+1])
                        n+=token_n
            counts.append(n);present.append(exists)
            objects_status.append(dict(session_id=sid,turn=t,object=o,status='present' if exists else 'not_yet_present',token_count=n if exists else None))
        obj_path=EXT/'objects'/sid/f'turn_{t}.json'
        obj=inputs.j(obj_path,accepted[str(obj_path.relative_to(EXT))]['sha256'])
        assert obj['source_sha256']==item['sha256'] and obj['image_hashes']==item['input_hashes']
        for o in OBJECTS[:t]: assert len(obj['tokens'][o]['ids'])==counts[OBJECTS.index(o)]
        ext_receipt_path=EXT/'receipts'/f'{sid.replace("/","__")}.json'
        ext_receipt=inputs.j(ext_receipt_path,accepted[str(ext_receipt_path.relative_to(EXT))]['sha256'])
        er=next(x for x in ext_receipt['records'] if x['source_id']==item['source_id'])
        assert ext_receipt['status']=='passed' and ext_receipt['identity_checked'] and er['source_sha256']==item['sha256']
        path=EXT/er['output'];assert path==EXT/'arrays'/sid/f'turn_{t}.npz'
        assert er['output_sha256']==accepted[str(path.relative_to(EXT))]['sha256']
        pair=dict(session_id=sid,turn=t,source_id=item['source_id'],producer=item['host'],
          generation_protocol=item['input_protocol'],run_fingerprint=manifest['run_fingerprint'],
          session_fingerprint=item['session_fingerprint'],output_hash=item['output_hash'],
          history_rgb_hashes=item['input_hashes'],history_identity=identity(item['input_hashes']),cluster=design['cluster'],split=design['split'],
          attention_version=item['attention_version'],attention_source_path=item['original_path'],attention_source_sha256=item['sha256'],
          attention_receipt_path=item['json_path'],attention_receipt_sha256=item['json_sha256'],
          original_generation_receipt_sha256=item['receipt_sha256'],original_generation_turn_sha256=j['original_turn_json_sha256'],
          original_generation_attention_sha256=j['original_attention_sha256'],
          derived_path=str(path),derived_sha256=er['output_sha256'],object_metadata_sha256=inputs.bind(obj_path),
          scoring_protocol=manifest['protocol'],scoring_manifest_sha256=manifest_sha,
          scoring_input_identity=stage['input_identity'],scoring_IF_source_path=str(stage_path),scoring_IF_source_sha256=inputs.bind(stage_path),
          scoring_result_path=str(result_path),scoring_result_sha256=inputs.bind(result_path),migration_sha256=inputs.bind(MIGRATION),
          edit_type=row['task_type'],IF=int(row['instruction_following']) if not reasons else None,
          status='valid' if not reasons else 'excluded',null_reason=';'.join(reasons) if reasons else None,
          identity_status='matched_manifest_receipt_actual_RGB',token_counts=counts)
        pairs.append(pair);context[sid,t]=dict(item=item,path=path,sha=er['output_sha256'],counts=counts,present=present,pair=pair)
    table(ROOT/'tables/pairing.csv.gz',pairs);jsonl(ROOT/'metadata/pairing.jsonl.gz',pairs)
    table(ROOT/'tables/pairing_exclusions.csv', [x for x in pairs if x['status']!='valid'], fields=list(pairs[0]))
    table(ROOT/'tables/object_presence.csv.gz',objects_status)
    rate=inputs.j(SCORE/'results/multipass/task_rate.json')
    scores=[x['IF'] for x in pairs if x['IF'] is not None]
    assert len(scores)==summary['if_overall']['count']==1716 and abs(np.mean(scores)-summary['if_overall']['mean'])<1e-15
    assert collections.Counter(scores)==collections.Counter(rate['overall'])
    edits=[]
    for t in range(1,4):
        for typ in sorted({x['edit_type'] for x in pairs}):
            vals=[x['IF'] for x in pairs if x['turn']==t and x['edit_type']==typ and x['IF'] is not None]
            official=summary['per_turn'][str(t)][typ]
            assert len(vals)==official['count'] and abs(np.mean(vals)-official['mean'])<1e-15
            assert collections.Counter(vals)==collections.Counter(rate[str(t)][typ])
            edits.append(dict(turn=t,edit_type=typ,n_valid=len(vals),success=sum(vals),failure=len(vals)-sum(vals)))
    table(ROOT/'tables/edit_type_counts.csv',edits)
    write(ROOT/'validation/pairing.json',dict(status='passed',sessions=572,turns=1716,unique_keys=1716,
          RGB_images_rehashed=actual_images,identity_matched=1716,valid_IF=len(scores),excluded=1716-len(scores),
          IF_success=sum(scores),IF_failure=len(scores)-sum(scores),original_summary_agrees=True,
          image_identity='SHA256(RGB:<width>:<height>: + RGB bytes)',at=now()))
    return items,context,old_design,pairs

def extract_subset(indices, keys, context, inputs, m, components, scalars, counts):
    errors=[]
    for i in indices:
        sid,t=keys[i];c=context[sid,t];inputs.bind(c['path'],c['sha'])
        with np.load(c['path'],allow_pickle=False) as z:
            names=z['names'].tolist(); assert str(z['source_sha256'])==c['item']['sha256']
            head=z['head'].astype(np.float64);scalar=z['scalar'];n=z['n_valid']
            assert head.shape[:2]==(36,16) and z['layer_ids'].tolist()==list(range(36))
            assert z['timesteps'].shape==(30,) and np.all(np.diff(z['timesteps'])<0)
            for oi,o in enumerate(OBJECTS):
                counts[i,oi]=c['counts'][oi]
                if not c['present'][oi]:continue
                col=names.index(o+':mass' if o.startswith('T') else o+'_combined:mass')
                assert n[col]==17280
                m[i,:,:,oi]=head[:,:,col];scalars[i,oi]=scalar[col]
                errors.append(abs(float(head[:,:,col].mean())-float(scalar[col])))
                if o.startswith('T'):
                    assert abs(scalar[names.index(o+':density')]-scalar[col]/counts[i,oi])<SCALAR_ATOL
                else:
                    for mi,mod in enumerate(['vit','vae']):
                        cc=names.index(o+'_'+mod+':mass')
                        components[i,:,:,oi-3,mi]=head[:,:,cc]
                    errors.append(float(np.max(np.abs(components[i,:,:,oi-3].sum(-1)-m[i,:,:,oi]))))
        if (i+1)%150==0: print('derived rows processed',i+1,flush=True)
    assert max(errors)<HEAD_STORAGE_ATOL,max(errors)
    return max(errors)

def freeze(keys, idx, m, context, inputs):
    _,_,_,E,_,_=preference(m[idx])
    choices=[]
    for t in range(1,4):
        take=np.array([keys[i][1]==t for i in idx])
        for oi,o in enumerate(OBJECTS):
            mm=m[idx][take,:,:,oi]; ee=E[take,:,:,oi]
            if not np.isfinite(mm).any():continue
            means={'absolute_mass':mean(mm), 'enrichment':mean(ee)}
            for basis, a in means.items():
                eligible=[(float(a[l,h]),l+1,h+1) for l in range(36) for h in range(16) if np.isfinite(a[l,h])]
                eligible.sort(key=lambda x:(-x[0],x[1],x[2]))
                assert len(eligible)>=4
                for rank,(score,l,h) in enumerate(eligible[:4],1):
                    choices.append(dict(turn=t,object=o,selection_basis=basis,selection_rank=rank,layer=l,head=h,
                      exploration_selection_score=score,exploration_mass=float(mean(mm)[l-1,h-1]),
                      exploration_E=float(mean(ee)[l-1,h-1]),mass_valid_n=int(np.isfinite(mm[:,l-1,h-1]).sum()),
                      E_valid_n=int(np.isfinite(ee[:,l-1,h-1]).sum()),low_mass=bool(mean(mm)[l-1,h-1]<=LOW),
                      input_version='target-token-region-stats-v2',derived_task='edival_extended_20261010_v1'))
    file=ROOT/'metadata/frozen_selection.json'
    content=dict(task_id=TASK,selection_split='exploration',review_split='confirmation',
          selection='for each present turn/object, top 4 of all 576 fixed layer-heads by exploration mean mass and separately mean session E',
          ties='selection score descending then layer ascending then head ascending; exact equal scores',
          low_mass_threshold=LOW,previous_all_data_seen=True,
          interpretation='cross-group stability review, not a new independent confirmation; candidates are testable heads, not memory heads',
          future_control_suggestion='same-layer same-number randomly selected heads; no intervention run in this task',
          exploration_input_binding=identity([{'key':list(keys[i]),'derived_sha256':context[keys[i]]['sha']} for i in idx]),
          exploration_m_sha256=hashlib.sha256(np.ascontiguousarray(m[idx]).tobytes()).hexdigest(),
          choices=choices)
    if file.exists():
        prior=read(file); assert {k:v for k,v in prior.items() if k!='frozen_at'}==content
    else:write(file,dict(content,frozen_at=now()))
    frozen_sha=sha(file)
    write(ROOT/'evidence/freeze_event.json',dict(frozen_at=read(file)['frozen_at'],sha256=frozen_sha,
          confirmation_heads_loaded=False,exploration_turns=len(idx),choices=len(choices)))
    print('selection frozen',frozen_sha,'choices',len(choices),flush=True)
    return frozen_sha

def outcome(data):
    keys=data['session_ids'];turns=data['turn'];clusters=data['cluster'];IF=data['IF'];scalar=data['scalar'];counts=data['token_counts']
    unique=sorted(set(clusters.tolist()));assert len(unique)==570
    index=np.array([unique.index(x) for x in clusters]);rng=np.random.default_rng(SEED)
    draws=rng.integers(0,len(unique),size=(REPS,len(unique)))
    weights=np.stack([np.bincount(x,minlength=len(unique)) for x in draws]).astype(np.int16)
    save(ROOT/'arrays/bootstrap_draws.npz',clusters=np.array(unique),draw_indices=draws,weights=weights,seed=np.array(SEED))
    rows=[]
    for t in range(1,4):
        for oi,o in enumerate(OBJECTS):
            for unit in (['mass','per_token'] if o.startswith('T') else ['mass']):
                v=scalar[:,oi].copy()
                if unit=='per_token':v=np.divide(v,counts[:,oi],out=np.full(v.shape,np.nan),where=counts[:,oi]>0)
                masks=[(turns==t)&(IF==s)&np.isfinite(v) for s in [1,0]]
                n=[int(x.sum()) for x in masks]
                if not np.isfinite(v[turns==t]).any():
                    rows.append(dict(turn=t,object=o,metric=unit,status='not_yet_present',n_success=0,n_failure=0));continue
                assert min(n)>0
                means=[float(v[x].mean()) for x in masks]
                group_sums=[np.bincount(index[x],weights=v[x],minlength=570) for x in masks]
                group_n=[np.bincount(index[x],minlength=570) for x in masks]
                denom=[weights@x for x in group_n]
                good=(denom[0]>0)&(denom[1]>0)
                bm=[np.divide(weights@group_sums[s],denom[s],out=np.full(REPS,np.nan),where=denom[s]>0) for s in [0,1]]
                diff=bm[0]-bm[1];ci=np.quantile(diff[good],[.025,.975],method='linear')
                rows.append(dict(turn=t,object=o,metric=unit,status='present',n_success=n[0],n_failure=n[1],
                  mean_success=means[0],mean_failure=means[1],difference=means[0]-means[1],
                  difference_pp=100*(means[0]-means[1]),ci95_low_pp=100*ci[0],ci95_high_pp=100*ci[1],
                  unit='share of all attention' if unit=='mass' else 'share of all attention per actual body token',
                  bootstrap_reps=REPS,bootstrap_valid_reps=int(good.sum()),bootstrap_seed=SEED,
                  mean_token_count_success=float(counts[masks[0],oi].mean()),mean_token_count_failure=float(counts[masks[1],oi].mean())))
    table(ROOT/'tables/outcome.csv',rows)
    write(ROOT/'summaries/outcome.json',dict(task_id=TASK,rows=rows,bootstrap='same draw of 570 RGB clusters for both IF groups and all turns; equal sessions within group; percentile 95% difference CI'))
    return rows

def head_tables(data):
    m=data['m'];E=data['E'];p=data['p'];counts=data['token_counts'];splits=data['split'];turns=data['turn']
    mass_top=top4_fraction(m);E_top=top4_fraction(E,data['E_valid'])
    # Store rank credit: peer can verify stability independently without trusting table means.
    save(ROOT/'arrays/stability_inputs.npz',mass_top4_credit=mass_top.astype(np.float32),E_top4_credit=E_top.astype(np.float32),
         mass_eligible=np.isfinite(m)&(m>0),E_rank_eligible=data['E_valid']&(m>0)&(E>0))
    rows=[];lookup={}
    for split in ['all','exploration','confirmation']:
        for t in range(1,4):
            ix=(turns==t)&(True if split=='all' else splits==split);N=int(ix.sum())
            for oi,o in enumerate(OBJECTS):
                mm=m[ix,:,:,oi];ee=E[ix,:,:,oi];pp=p[ix,:,:,oi]
                present=np.isfinite(mm);ev=np.isfinite(ee);pv=np.isfinite(pp)
                nn=present.sum(0);ne=ev.sum(0);npv=pv.sum(0)
                mt=mass_top[ix,:,:,oi].sum(0);et=E_top[ix,:,:,oi].sum(0)
                fmass=np.divide(mt,nn,out=np.full(nn.shape,np.nan),where=nn>0)
                fE=np.divide(et,ne,out=np.full(nn.shape,np.nan),where=ne>0)
                frac=np.divide(((ee>1)&ev).sum(0),ne,out=np.full(ne.shape,np.nan),where=ne>0)
                if o.startswith('T'):
                    den=counts[ix,oi,None,None]
                    per=np.divide(mm,den,out=np.full(mm.shape,np.nan),where=den>0);permean=mean(per)
                else:permean=np.full((36,16),np.nan)
                avm=mean(mm);ave=mean(ee);avp=mean(pp)
                for l in range(36):
                    for h in range(16):
                        row=dict(split=split,turn=t,object=o,layer=l+1,head=h+1,status='present' if nn[l,h] else 'not_yet_present',
                          sessions_total=N,mass_n_valid=int(nn[l,h]),p_n_valid=int(npv[l,h]),E_n_valid=int(ne[l,h]),
                          mean_mass=avm[l,h],mean_mass_percent=100*avm[l,h],mean_text_per_token=permean[l,h],mean_p=avp[l,h],mean_E=ave[l,h],
                          mass_top4_credit_sum=mt[l,h],mass_top4_frequency=fmass[l,h],mass_top4_denominator=int(nn[l,h]),
                          E_top4_credit_sum=et[l,h],E_top4_frequency=fE[l,h],E_top4_denominator=int(ne[l,h]),
                          E_gt1_count=int(((ee[:,l,h]>1)&ev[:,l,h]).sum()),E_gt1_fraction=frac[l,h],E_gt1_denominator=int(ne[l,h]),
                          zero_mass_count=int((present[:,l,h]&(mm[:,l,h]==0)).sum()),low_mass_count=int((present[:,l,h]&(mm[:,l,h]<=LOW)).sum()),
                          invalid_E_count=int((present[:,l,h]&~ev[:,l,h]).sum()),
                          low_mean_mass=bool(avm[l,h]<=LOW) if nn[l,h] else None)
                        rows.append(row);lookup[split,t,o,l+1,h+1]=row
    table(ROOT/'tables/head_summary.csv.gz',rows)
    modal=[]
    for t in range(1,4):
        ix=turns==t
        for im in range(t):
            for mi,mod in enumerate(['vit','vae']):
                a=data['image_components'][ix,:,:,im,mi];av=mean(a)
                for l in range(36):
                    for h in range(16):modal.append(dict(turn=t,object=f'I{im}',component=mod,layer=l+1,head=h+1,n_valid=int(np.isfinite(a[:,l,h]).sum()),mean_mass=float(av[l,h])))
    table(ROOT/'tables/head_image_components.csv.gz',modal)
    frozen=read(ROOT/'metadata/frozen_selection.json');candidates=[]
    assert sha(ROOT/'metadata/frozen_selection.json')==data['frozen_sha256'].item()
    for c in frozen['choices']:
        out=dict(c,frozen_selection_sha256=data['frozen_sha256'].item())
        for split in ['exploration','confirmation','all']:
            row=lookup[split,c['turn'],c['object'],c['layer'],c['head']]
            for field in ['mean_mass','mean_text_per_token','mean_E','mass_n_valid','E_n_valid','mass_top4_frequency',
                          'mass_top4_denominator','E_top4_frequency','E_top4_denominator','E_gt1_fraction','E_gt1_denominator','low_mean_mass']:
                v=row[field];out[split+'_'+field]=v.item() if isinstance(v,np.generic) else v
        candidates.append(out)
    write(ROOT/'metadata/candidates.json',dict(task_id=TASK,selection_sha256=data['frozen_sha256'].item(),
         data_version='target-token-region-stats-v2',candidate_use='testable fixed layer-head collection; no memory attribution or intervention-cell screening',candidates=candidates))
    table(ROOT/'tables/candidates.csv',candidates)
    write(ROOT/'validation/head_coverage.json',dict(status='passed',head_identities_per_turn=576,turns=3,
          full_summary_rows=len(rows),all_split_rows=3*6*576,present_all_rows=12*576,
          structural_absence_rows_all=6*576,candidate_rows=len(candidates),
          selection_sha256=data['frozen_sha256'].item(),confirmation_selection_changes=0,
          E_invalid_present_total=int((np.isfinite(m)&~data['E_valid']).sum()),true_zero_mass_total=int((m==0).sum()),
          top4_rule='fractional credit at exact score ties; positive finite scores only; zero/invalid receive no credit'))
    return candidates

def main(scratch):
    ROOT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    if not (ROOT/'evidence/resources_initial.json').exists():snapshot('initial',scratch)
    inputs=Inputs();items,context,old_design,pairs=pairing(inputs)
    keys=sorted(context);N=len(keys)
    ids=np.array([k[0] for k in keys]);turn=np.array([k[1] for k in keys],np.int8)
    split=np.array([old_design['split'][k[0]]['split'] for k in keys]);cluster=np.array([old_design['split'][k[0]]['cluster'] for k in keys])
    m=np.full((N,36,16,6),np.nan);components=np.full((N,36,16,3,2),np.nan);scalar=np.full((N,6),np.nan);counts=np.zeros((N,6),np.int32)
    exp=np.flatnonzero(split=='exploration');conf=np.flatnonzero(split=='confirmation')
    cache=ROOT/'arrays/session_head_inputs.npz'
    if cache.exists():
        # Resume after a publication/serialization failure; never reselect heads.
        event=read(ROOT/'evidence/freeze_event.json');load_event=read(ROOT/'evidence/confirmation_load_started.json')
        assert event['frozen_at']<=load_event['at'] and not event['confirmation_heads_loaded']
        with np.load(cache,allow_pickle=False) as saved:
            assert list(zip(saved['session_ids'].tolist(),saved['turn'].tolist()))==keys
            assert np.array_equal(saved['split'],split) and np.array_equal(saved['cluster'],cluster)
            frozen_sha=str(saved['frozen_sha256'])
            assert sha(ROOT/'metadata/frozen_selection.json')==frozen_sha==event['sha256']
            m=saved['m'];components=saved['image_components'];scalar=saved['scalar'];counts=saved['token_counts']
            cached_source_sha=saved['source_sha256'];cached_derived_sha=saved['derived_sha256']
            for i,k in enumerate(keys):
                assert cached_source_sha[i]==context[k]['item']['sha256'] and cached_derived_sha[i]==context[k]['sha']
                inputs.bind(context[k]['path'],context[k]['sha'])
        err_exp=err_conf=max(float(np.nanmax(np.abs(m.mean((1,2))-scalar))),
              float(np.nanmax(np.abs(components.sum(-1)-m[:,:,:,3:]))))
        assert err_exp<HEAD_STORAGE_ATOL
    else:
        err_exp=extract_subset(exp,keys,context,inputs,m,components,scalar,counts)
        frozen_sha=freeze(keys,exp,m,context,inputs)
        write(ROOT/'evidence/confirmation_load_started.json',dict(at=now(),frozen_sha256=frozen_sha,freeze_verified=sha(ROOT/'metadata/frozen_selection.json')==frozen_sha))
        err_conf=extract_subset(conf,keys,context,inputs,m,components,scalar,counts)
    # Compare every scalar with the pre-existing accepted FP64 session archive.
    archive=EXT/'summaries/session_scalars.npz';inputs.bind(archive)
    max_scalar=0.
    with np.load(archive,allow_pickle=False) as z:
        names=z['metric_names'].tolist();sids=z['session_ids'].tolist()
        archive_values=z['values'];archive_clusters=z['clusters'];archive_splits=z['splits']
        for i,(sid,t) in enumerate(keys):
            row=sids.index(sid)
            assert str(archive_clusters[row])==cluster[i] and str(archive_splits[row])==split[i]
            for oi,o in enumerate(OBJECTS):
                if counts[i,oi]>0:
                    key=f't{t}__'+(o+':mass' if o.startswith('T') else o+'_combined:mass')
                    max_scalar=max(max_scalar,abs(float(archive_values[row,names.index(key)])-scalar[i,oi]))
    assert max_scalar<SCALAR_ATOL
    D,p,b,E,pvalid,Evalid=preference(m)
    data=dict(session_ids=ids,turn=turn,cluster=cluster,split=split,
              producer=np.array([context[k]['item']['host'] for k in keys]),objects=np.array(OBJECTS),
              source_sha256=np.array([context[k]['item']['sha256'] for k in keys]),
              original_source_paths=np.array([context[k]['item']['original_path'] for k in keys]),
              derived_sha256=np.array([context[k]['sha'] for k in keys]),
              output_rgb_sha256=np.array([context[k]['item']['output_hash'] for k in keys]),
              token_counts=counts,present=counts>0,IF=np.array([context[k]['pair']['IF'] if context[k]['pair']['IF'] is not None else -1 for k in keys],np.int8),
              scalar=scalar,m=m,image_components=components,D=D,p=p,b=b,E=E,p_valid=pvalid,E_valid=Evalid,
              frozen_sha256=np.array(frozen_sha),input_version=np.array('target-token-region-stats-v2'))
    save(ROOT/'arrays/session_head_inputs.npz',**data)
    outcomes=outcome(data);candidates=head_tables(data)
    design=dict(task_id=TASK,at=now(),input_version='target-token-region-stats-v2',source_task='edival_semantic_20261009_v2',
          derived_task='edival_extended_20261010_v1',sessions=572,turns=1716,clusters=570,
          inherited_design_sha256=inputs.bind(EXT/'metadata/design.json'),split=old_design['split'],
          exploration_sessions=287,confirmation_sessions=285,exploration_clusters=285,confirmation_clusters=285,
          bootstrap_reps=REPS,bootstrap_seed=SEED,bootstrap_rng='numpy.random.default_rng PCG64; sorted RGB clusters; draws saved',
          outcome_averaging='FP64 mean of 30*36*16 within session-turn, then equal sessions within IF group and turn',
          head_averaging='accepted 30-step mean FP32 heads promoted to FP64; compute per-session D,p,b,E and ranks, then equal sessions',
          objects=OBJECTS,low_denominator_threshold=LOW,low_mean_mass_threshold=LOW,
          p='m / D; D=sum over actual T and whole-image I, excludes target/markers/context',
          b='sum_h m[l,h,o] / sum_h D[l,h]',E='p / b',
          denominator_validity='D>1e-6; sum_h D>1e-6; b>1e-6; finite inputs. E=0 from true zero m is valid if denominators pass',
          rank_ties='fractional rank-4 boundary credit within each session layer; positive finite only',
          selection_ties='descending exploration mean score; ascending layer and head for exact ties',
          selection_sha256=frozen_sha,peer_input_coverage='all 572 sessions and 1716 turns, including all a800_1 293 sessions/879 turns',
          restrictions='CPU only; no new inference/scoring/intervention; first evidence and root documents unchanged',
          storage_tolerance=HEAD_STORAGE_ATOL,scalar_tolerance=SCALAR_ATOL)
    write(ROOT/'metadata/design.json',design)
    write(ROOT/'validation/scalar_reuse.json',dict(status='passed',FP64_scalar_archive_max_error=max_scalar,
          scalar_comparisons=6864,head_scalar_or_component_storage_max_error=max(err_exp,err_conf),head_storage_tolerance=HEAD_STORAGE_ATOL))
    jsonl(ROOT/'metadata/final_inputs.jsonl.gz',sorted(inputs.files.values(),key=lambda x:x['path']))
    write(ROOT/'metadata/input_binding.json',dict(files=len(inputs.files),inputs_manifest_sha256=sha(ROOT/'metadata/final_inputs.jsonl.gz'),
          full_source_manifest_sha256=sha(EXT/'metadata/source_manifest.jsonl.gz'),frozen_selection_sha256=frozen_sha,
          first_generation_attention_used_for_numbers=False,first_generation_protocol='lance-history-chat-v1',
          input_stats='target-token-region-stats-v2',scoring_protocol='edival-official-multipass-v1'))
    facts=dict(task_id=TASK,status='awaiting_peer_audit',sessions=572,turns=1716,clusters=570,
          success_by_turn=[int(((turn==t)&(data['IF']==1)).sum()) for t in [1,2,3]],
          failure_by_turn=[int(((turn==t)&(data['IF']==0)).sum()) for t in [1,2,3]],IF_excluded=int((data['IF']<0).sum()),
          exploration_sessions=287,confirmation_sessions=285,bootstrap_reps=REPS,bootstrap_seed=SEED,
          head_identities=576,candidate_rows=len(candidates),candidate_unique_turn_object_heads=len({(c['turn'],c['object'],c['layer'],c['head']) for c in candidates}),
          frozen_selection_sha256=frozen_sha,turn3_outcome_mass=[x for x in outcomes if x['turn']==3 and x['metric']=='mass'],
          E_invalid_present_total=int((np.isfinite(m)&~Evalid).sum()),low_mass_candidates=sum(c['low_mass'] for c in candidates),
          external_peer_audit='pending; local independent formula implementation is self-check only')
    write(ROOT/'summary_facts.json',facts)
    write(ROOT/'evidence/computation_finished.json',dict(at=now(),status='computed',inputs=len(inputs.files),frozen_sha256=frozen_sha))
    print('COMPUTED',TASK,'IF success by turn',facts['success_by_turn'],'input files',len(inputs.files),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scratch',type=Path,required=True)
    main(parser.parse_args().scratch)
