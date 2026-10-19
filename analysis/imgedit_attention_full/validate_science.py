"""Independent merged-table weights, cluster intervals, pair support and atlas QA."""
import csv,gzip,json,hashlib
from collections import defaultdict
import numpy as np
from run import *
def rows(name):
 with gzip.open(BASE/'tables'/(name+'.csv.gz'),'rt') as f:return list(csv.DictReader(f))
def main():
 design=json.loads((ROOT/'metadata/design.json').read_text());split=design['split'];assert len(split)==30 and len({x['cluster'] for x in split.values()})==10
 assert not ({x['cluster'] for x in split.values() if x['split']=='exploration'} & {x['cluster'] for x in split.values() if x['split']=='confirmation'})
 with gzip.open(ROOT/'metadata/source_manifest.jsonl.gz','rt') as f:items=[json.loads(x) for x in f]
 assert len(items)==88 and {t:sum(x['generation_turn']==t for x in items) for t in [1,2,3]}=={1:30,2:30,3:28}
 for x in items:assert sha(x['original_path'])==x['sha256']
 grouped=defaultdict(list)
 for x in rows('category_turn'):grouped[x['category'],x['generation_turn']].append(x)
 maxerr=0;checks=0
 for r in rows('composition_summary'):
  if r['table']!='category_turn':continue
  metric=r['metric'];selected=[x for k,v in grouped.items() if k[0]==r['category'] and (r['generation_turn']=='overall' or k[1]==r['generation_turn']) for x in v]
  session=defaultdict(list)
  for x in selected:
   if x[metric]!='':session[x['session_id']].append(float(x[metric]))
  v={s:sum(x)/len(x) for s,x in session.items()}
  if not v:
   assert r['mean']=='' and int(r['n_valid'])==0;continue
  expected=sum(v.values())/len(v)
  error=abs(expected-float(r['mean']));assert error<1e-12;maxerr=max(maxerr,error);checks+=1
  assert int(r['n_valid'])==len(v)
 # Three intervals independently reconstruct the keyed source-image draws.
 bootstrap=[]
 comp=rows('composition_summary')
 for cat,t,metric in [('target_image','overall','mass'),('current_instruction','3','mass'),('history_images','overall','per_token_mass')]:
  r=next(x for x in comp if x['table']=='category_turn' and x['category']==cat and x['generation_turn']==t and x['metric']==metric)
  selected=[x for k,v in grouped.items() if k[0]==cat and (t=='overall' or k[1]==t) for x in v];session=defaultdict(list)
  for x in selected:
   if x[metric]!='':session[x['session_id']].append(float(x[metric]))
  values={s:sum(x)/len(x) for s,x in session.items()};cluster=defaultdict(list)
  for sid,v in values.items():cluster[split[sid]['cluster']].append(v)
  ordered=sorted(cluster);sums=np.array([sum(cluster[g]) for g in ordered]);counts=np.array([len(cluster[g]) for g in ordered])
  key=('category_turn',(cat,),metric,int(t) if t!='overall' else t);salt=int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8],'little')
  rng=np.random.default_rng(np.random.SeedSequence([20261008,salt]));draw=rng.integers(0,len(ordered),size=(2000,len(ordered)));ci=np.quantile(sums[draw].sum(1)/counts[draw].sum(1),[.025,.975])
  np.testing.assert_allclose(ci,[float(r['ci_low']),float(r['ci_high'])],atol=1e-12,rtol=0);bootstrap.append(dict(category=cat,turn=t,metric=metric,status='passed'))
 pairs=rows('paired_changes');assert len(pairs)==456
 for row in pairs:
  sid=row['session_id'];assert int(row['turn_from']) in design['turns_by_session'][sid] and int(row['turn_to']) in design['turns_by_session'][sid]
 # Mean process atlas from the compact arrays, independently for category mass.
 names=json.loads((ROOT/'metadata/metric_names.json').read_text());atlas=np.load(ROOT/'summaries/full_atlas.npz');ak=atlas['keys'].tolist();atlas_checks=[]
 for t,n in [(1,30),(2,30),(3,28)]:
  arrays=[]
  for p in (ROOT/'arrays').glob(f'*/*/turn_{t}.npz'):
   with np.load(p) as z:arrays.append(z['process'])
  assert len(arrays)==n
  mean=np.nanmean(np.stack(arrays).astype(float),axis=0);actual=atlas[f'mean_{ak.index(f"t{t}__process")}']
  np.testing.assert_allclose(mean,actual,atol=1e-6,rtol=1e-6,equal_nan=True)
  for key in ['category_current_instruction:mass','category_target_image:mass']:
   index=names[str(t)].index(key);assert np.all(atlas[f'n_{ak.index(f"t{t}__process")}'][...,index]==n)
  atlas_checks.append({'turn':t,'sessions':n,'status':'passed'})
 frozen=json.loads((ROOT/'metadata/frozen_candidates.json').read_text());assert frozen['source_design_sha256']==sha(ROOT/'metadata/design.json')
 assert (ROOT/'metadata/frozen_candidates.json').stat().st_mtime<=(ROOT/'summaries/full_atlas.npz').stat().st_mtime
 atomic_json(FULL/'validation/science.json',dict(status='passed',sessions=30,turns=88,clusters=10,category_mean_checks=checks,max_mean_error=maxerr,independent_bootstrap_checks=bootstrap,paired_rows=len(pairs),atlas_checks=atlas_checks,split_leakage=False,candidate_frozen_before_full_atlas=True))
 print('Independent full-population scientific validation passed')
if __name__=='__main__':main()
