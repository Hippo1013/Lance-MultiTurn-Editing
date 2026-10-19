"""Merge accepted host shards; preserve session, object, cluster and turn support."""
import csv,gzip,json,re,shutil,sys
from pathlib import Path
from collections import defaultdict,Counter
from run import *
sys.path.insert(0,str(Path(__file__).parent.parent/'imgedit_attention_stage0'))
import pipeline as base
from extended_core import split_clusters

def read_table(p):
 with gzip.open(p,'rt') as f:
  for r in csv.DictReader(f):
   for k,v in r.items():
    if v=='':r[k]=None
    elif v in ['True','False']:r[k]=v=='True'
    elif k not in {'token_piece','instruction_text','object_identity','image_hash','session_id','source_id','source_id_from','source_id_to','object_id','geometry_json','support_id'} and re.fullmatch(r'-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?',v):r[k]=int(v) if re.fullmatch(r'-?\d+',v) else float(v)
   yield r

def main():
 assert not BASE.exists() and not ROOT.exists()
 for d in [BASE/'tables',BASE/'metadata',ROOT/'metadata',ROOT/'tables',ROOT/'summaries']:d.mkdir(parents=True,exist_ok=True)
 shards={'a800_0':PROJECT,'a800_1':FULL/'peer_a800_1'};items=[];tables={k:[] for k in base.TABLES};tables['paired_changes']=[];receipts={}
 for host,prefix in shards.items():
  source=prefix/'outputs/attention_analysis/imgedit_semantic_20261012_v1';c=json.loads((source/'completion.json').read_text());assert c['status']=='passed'
  assert sha(source/'artifact_manifest.json')==c['manifest_sha256']
  for entry in json.loads((source/'artifact_manifest.json').read_text())['files']:assert sha(source/entry['path'])==entry['sha256']
  receipts[host]={'completion_sha256':sha(source/'completion.json'),'source_manifest_sha256':sha(source/'artifact_manifest.json'),'sessions':c['sessions'],'turns':c['turns']}
  with gzip.open(source/'metadata/source_manifest.jsonl.gz','rt') as f:
   for line in f:
    x=json.loads(line);x['producer_path']=x['original_path'];x['producer_json_path']=x['json_path']
    if host=='a800_1':
     for key in ['original_path','json_path']:x[key]=str(prefix/Path(x[key]).relative_to(PROJECT))
    assert sha(x['original_path'])==x['sha256'];items.append(x)
  for name in tables:tables[name].extend(read_table(source/'tables'/(name+'.csv.gz')))
  for directory,target in [('arrays',BASE/'arrays'),('extended/arrays',ROOT/'arrays'),('extended/paired',ROOT/'paired'),('extended/objects',ROOT/'objects')]:
   for p in (source/directory).rglob('*'):
    if p.is_file():
     dest=target/p.relative_to(source/directory);dest.parent.mkdir(parents=True,exist_ok=True)
     assert not dest.exists();shutil.copy2(p,dest)
 sids=sorted({x['session_id'] for x in items});keys={(x['session_id'],x['generation_turn']) for x in items};assert len(sids)==30 and len(items)==len(keys)==88
 expected={}
 archive=PROJECT/'outputs/sixrun_20261007/experiment/inference/imgedit_chat/run'
 for p in archive.glob('*/*/session.json'):
  s=json.loads(p.read_text());expected.update({(s['session_id'],t):s for t in range(1,len(s['instructions'])+1)})
 assert set(expected)==keys
 for x in items:assert x['session_fingerprint']==expected[x['session_id'],x['generation_turn']]['fingerprint']
 clusters={x['session_id']:x['input_hashes'][0] for x in items};turns={s:sorted(x['generation_turn'] for x in items if x['session_id']==s) for s in sids}
 split=split_clusters(items,seed=TASK)
 atomic_json(ROOT/'metadata/design.json',dict(task_id=TASK,sessions=30,turns=88,clusters=len(set(clusters.values())),split=split,turns_by_session=turns,bootstrap_reps=2000,bootstrap_seed=20261010,low_mass_threshold=1e-6,near_zero_change_thresholds={'mass':1e-4,'conditional_share':.01,'entropy':.01,'TV':.01},candidate_selection='exploration original-image clusters only; contiguous 3x4 windows frozen before confirmation atlas',source_receipts=receipts,scope='all ImgEdit first-run results; no scoring or interventions'))
 base.ROOT=BASE
 base.write_gz_jsonl(BASE/'metadata/source_manifest.jsonl.gz',items);base.write_gz_jsonl(ROOT/'metadata/source_manifest.jsonl.gz',items)
 tables['within_type_summary']=base.within_type_summary(tables['within_type_pairs'],clusters)
 tables['composition_summary']=base.composition_summary(tables,clusters)
 tables['trajectory_summary'],tables['paired_summary'],tables['trajectory_matrix']=base.object_summaries(tables['object_trajectories'],tables['paired_changes'],clusters)
 tables['concentration_summary']=base.concentration_summary(tables['concentration_turn'],clusters)
 for name,rows in tables.items():base.write_csv(name,rows)
 assert len(tables['category_turn'])==616 and len(tables['paired_changes'])==456
 for metric in ['mass','per_token_mass','enrichment']:
  rows=[r for r in tables['composition_summary'] if r['table']=='category_turn' and r['metric']==metric]
  if metric=='mass':
   for t in [1,2,3,'overall']:assert abs(sum(r['mean'] for r in rows if r['generation_turn']==t)-1)<1e-3
 # Same three-round cohort and task-type strata are explicit sensitivity tables.
 cohort=[s for s in sids if len(turns[s])==3];sens=[];pair_sens=[]
 for label,selected in [('common_three_turn',cohort)]+[(task,[s for s in sids if s.startswith(task+'/')]) for task in ['content_memory','content_understand','version_backtrace']]:
  subset={k:[r for r in tables[k] if r['session_id'] in selected] for k in base.TABLES}
  for row in base.composition_summary(subset,{s:clusters[s] for s in selected}):sens.append(dict(stratum=label,**row))
  for row in base.within_type_summary(subset['within_type_pairs'],{s:clusters[s] for s in selected}):pair_sens.append(dict(stratum=label,**row))
 base.write_csv('composition_sensitivity',sens)
 base.write_csv('within_type_sensitivity',pair_sens)
 atomic_json(BASE/'metadata/coverage.json',dict(sessions=30,turns=88,clusters=len(set(clusters.values())),turn_counts=dict(Counter(x['generation_turn'] for x in items)),task_counts=dict(Counter(s.split('/')[0] for s in sids)),table_rows={k:len(v) for k,v in tables.items()},source_receipts=receipts))
 files=[dict(path=str(p.relative_to(BASE)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(BASE.rglob('*')) if p.is_file()]
 atomic_json(BASE/'artifact_manifest.json',dict(files=files));h=sha(BASE/'artifact_manifest.json')
 atomic_json(BASE/'completion.json',dict(task_id=TASK,status='passed',input_sessions=30,input_turns=88,artifact_manifest_path='artifact_manifest.json',artifact_manifest_sha256=h,independently_validated_candidate_sha256=h))
 print('Merged 30 sessions / 88 turns;',len(set(clusters.values())),'original-image clusters',flush=True)
if __name__=='__main__':main()
