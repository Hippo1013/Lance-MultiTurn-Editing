"""Validate and derive a complete host-local shard without population conclusions."""
import argparse,collections,gzip,json,os,socket,subprocess,shutil
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from common import *
import pipeline as base
from extended_core import analyze_turn,compact,paired_turns

@contextmanager
def temporary_workspace():
    path=subprocess.check_output(['mktemp','-d','/tmp/imgedit-analysis-XXXXXXXX'],text=True).strip()
    try:yield path
    finally:shutil.rmtree(path)

def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:np.savez_compressed(f,**obj)

def worker(arg):
    items,temp=arg;sid=items[0]['session_id']
    table_file=base.session_worker((items,temp));turns={};identities={};axes=None;checks=[]
    for item in sorted(items,key=lambda x:x['generation_turn']):
        t=item['generation_turn'];p=Path(item['original_path']);j=json.loads(Path(item['json_path']).read_text())
        for im,h in enumerate(j['input_hashes']):
            if im in identities and identities[im]!=h:raise ValueError('Image identity changed')
            identities[im]=h
        with np.load(p,allow_pickle=False) as z:
            base.layout_audit(z,j);result=analyze_turn(z);turns[t]=result
            if axes is not None and not np.array_equal(axes,z['timesteps']):raise ValueError('Unaligned timesteps')
            axes=z['timesteps'].copy();data=compact(*result[:3]);data.update(timesteps=axes,layer_ids=z['layer_ids'].copy(),source_sha256=np.array(item['sha256']))
            save(ROOT/'extended/arrays'/sid/f'turn_{t}.npz',data)
            # Independent scalar checks use direct sums and scalar math.
            names=z['group_names'].tolist();stats=z['stat_names'].tolist();g=z['group_stats'].astype(np.float64)
            for i,name in enumerate(names):
                mean=g[...,i,stats.index('mean')];std=g[...,i,stats.index('std')]
                key=name+':query_R'
                if key in result[0]:
                    expected=np.divide(mean*mean,mean*mean+std*std,out=np.full(mean.shape,np.nan),where=mean>0)
                    np.testing.assert_allclose(result[0][key],expected,rtol=1e-12,atol=1e-12,equal_nan=True)
            for name,support in result[3].items():
                x=support[0,0,0].astype(float);total=float(sum(x))
                if total>0:
                    import math
                    probability=x/total;h=-sum(float(v)*math.log(float(v)) for v in probability if v>0)
                    if len(x)>1:assert abs(result[0][name+':entropy'][0,0,0]-h/math.log(len(x)))<1e-12
                    assert abs(result[0][name+':mass'][0,0,0]-total)<1e-3
                    checks.append({'turn':t,'support':name,'scalar_entropy':'passed','mass':'passed'})
        token_metadata={}
        for name,meta in result[4].items():
            tr=next(x for x in j['backend']['positive_trace'] if x.get('role') in ['current','history'] and x['turn']==int(name[1:]))
            token_metadata[name]=dict(meta,text=tr['text'],pieces=[tr['text'][a:b] for a,b in meta['offsets']])
        atomic_json(ROOT/'extended/objects'/sid/f'turn_{t}.json',dict(session_id=sid,turn=t,image_hashes=j['input_hashes'],tokens=token_metadata,geometry=[x for x in j['backend']['positive_trace'] if x['kind'] in ['vit','vae']],source_sha256=item['sha256']))
    if sorted(turns)!=list(range(1,len(items)+1)):raise ValueError('Noncontiguous turns')
    pairs=paired_turns(turns)
    for name,data in pairs.items():save(ROOT/'extended/paired'/sid/(name+'.npz'),data)
    atomic_json(ROOT/'validation/sessions'/(sid.replace('/','__')+'.json'),dict(status='passed',turns=len(items),paired_objects=len(pairs),checks=checks))
    return table_file

def main(host,workers):
    if socket.gethostname()!=HOSTS[host]:raise ValueError('Wrong host')
    if ROOT.exists():raise FileExistsError(ROOT)
    original=PROJECT/'outputs/sixrun_20261007/imgedit_chat/run';collect=PROJECT/'outputs/attention_recollection'/TASK
    expected={json.loads(p.read_text())['session_id']:p.parent for p in original.glob('*/*/session.json')}
    items=[];seen=set()
    for stage in ['full_gpu0','full_gpu1']:
        c=json.loads((collect/stage/'completion.json').read_text())
        assert c['status']=='passed' and c['all_outputs_exact'] and c['all_real_identity_checks_passed']
        for rec in c['records']:
            sid=rec['session_id'];t=rec['turn'];jp=collect/stage/'run'/sid/'observed'/f'turn_{t}.json';j=json.loads(jp.read_text());p=jp.with_name(f'turn_{t}.attention.npz')
            source=expected[sid]/f'turn_{t}.json';old=json.loads(source.read_text());session=json.loads((expected[sid]/'session.json').read_text())
            assert (sid,t) not in seen;seen.add((sid,t))
            assert sha(source)==j['original_turn_json_sha256'] and j['input_hashes']==old['input_hashes'] and j['output_hash']==old['output_hash']==rec['output_hash']
            assert j['session_fingerprint']==session['fingerprint'] and j['backend']['cache_identity_audit']['status']=='passed'
            assert sha(p)==rec['attention_sha256']==j['backend']['attention']['sha256']
            items.append(dict(session_id=sid,generation_turn=t,source_id=f'{sid}/turn_{t}',host=host,original_path=str(p),json_path=str(jp),bytes=p.stat().st_size,sha256=sha(p),input_hashes=j['input_hashes'],output_hash=j['output_hash'],session_fingerprint=j['session_fingerprint'],input_protocol='lance-history-chat-v1'))
    expected_keys={(sid,t) for sid,p in expected.items() for t in range(1,len(json.loads((p/'session.json').read_text())['instructions'])+1)}
    assert seen==expected_keys
    for d in ['tables','arrays','metadata','validation','extended']:(ROOT/d).mkdir(parents=True,exist_ok=True)
    base.write_gz_jsonl(ROOT/'metadata/source_manifest.jsonl.gz',items)
    atomic_json(ROOT/'metadata/scope.json',dict(task_id=TASK,status='host_shard_only',host=host,sessions=len(expected),turns=len(items),population_complete=False,report_pending=True))
    clusters={x['session_id']:x['input_hashes'][0] for x in items};by=collections.defaultdict(list)
    for x in items:by[x['session_id']].append(x)
    tables={k:[] for k in base.TABLES};audits=[]
    with temporary_workspace() as temp:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending=[pool.submit(worker,(by[sid],temp)) for sid in sorted(by)]
            for done,f in enumerate(as_completed(pending),1):
                with gzip.open(f.result(),'rt') as fp:data=json.load(fp)
                for k in tables:tables[k].extend(data['tables'][k])
                audits.extend(data['audits']);status('deriving_host_shard',sessions_done=done,sessions_total=len(by))
    tables['paired_changes']=base.paired(tables['object_trajectories'])
    # Cross-implementation reproduction of all support concentration scalars.
    scalar_checks=0;max_scalar_difference=0.0
    for item in items:
        sid=item['session_id'];t=item['generation_turn']
        with np.load(ROOT/'extended/arrays'/sid/f'turn_{t}.npz',allow_pickle=False) as z:
            index={str(k):i for i,k in enumerate(z['names'])}
            for row in tables['concentration_turn']:
                if row['session_id']!=sid or row['generation_turn']!=t:continue
                for older,newer in [('normalized_entropy','entropy'),('top10pct_share','top10'),('top1_share','top1'),('n90_fraction','n90')]:
                    value=row[older];actual=float(z['scalar'][index[row['support_id']+':'+newer]])
                    if value is None:assert np.isnan(actual)
                    else:
                        error=abs(actual-value);assert error<1e-12,(sid,t,row['support_id'],older,error)
                        max_scalar_difference=max(max_scalar_difference,error);scalar_checks+=1
    grouped_categories=collections.defaultdict(list)
    for row in tables['category_turn']:grouped_categories[(row['session_id'],row['generation_turn'])].append(row)
    for key,rows in grouped_categories.items():
        assert len(rows)==7 and len({r['category'] for r in rows})==7
        assert abs(sum(r['mass'] for r in rows)-1)<1e-3
    for row in tables['group_turn']:
        assert abs(row['per_token_mass']*row['token_count']-row['mass'])<1e-12
    atomic_json(ROOT/'validation/cross_implementation.json',dict(status='passed',concentration_scalar_checks=scalar_checks,max_absolute_difference=max_scalar_difference,category_vectors=len(grouped_categories)))
    # Population summaries deliberately deferred until the two hosts are joined.
    for name,rows in tables.items():base.write_csv(name,rows)
    assert len(tables['category_turn'])==len(items)*7
    assert len(tables['group_turn'])==sum(3*x['generation_turn']+3 for x in items)
    assert len(tables['concentration_turn'])==sum(3*x['generation_turn'] for x in items)
    atomic_json(ROOT/'validation/input_audit.json',dict(status='passed',records=audits,source_files=len(items),sessions=len(by),clusters=len(set(clusters.values())),table_rows={k:len(v) for k,v in tables.items()}))
    code=Path(__file__).parent
    atomic_json(ROOT/'metadata/code_manifest.json',{p.name:sha(p) for p in code.glob('*') if p.is_file() and (p.suffix=='.py' or p.name=='upstream_code.json')})
    status('host_shard_complete',sessions=len(by),turns=len(items),population_complete=False)
    files=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(ROOT.rglob('*')) if p.is_file()]
    atomic_json(ROOT/'artifact_manifest.json',dict(files=files))
    atomic_json(ROOT/'completion.json',dict(status='passed',scope='host_shard_only',host=host,sessions=len(by),turns=len(items),population_complete=False,report_complete=False,manifest_sha256=sha(ROOT/'artifact_manifest.json'),temporary_directory_removed=True))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--host',required=True,choices=HOSTS);ap.add_argument('--workers',type=int,default=2);a=ap.parse_args()
    try:main(a.host,a.workers)
    except BaseException as e:
        atomic_json(ROOT/'failure.json',dict(status='failed',error=repr(e)));raise
