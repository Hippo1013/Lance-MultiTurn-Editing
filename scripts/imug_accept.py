#!/usr/bin/env python3
"""Independent final coverage, RGB-chain, source and viewer-binding acceptance."""
import argparse,json,sqlite3,time,urllib.request,hashlib
from pathlib import Path
from PIL import Image
from lance_mice.imug_data import read,write,sha,load,history_spec,validate_record
from lance_mice.images import image_hash,bucket_size

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--data',type=Path,default=Path('/home/chs/dataset/IMUG-Bench-Multi-Turn-Editing'))
 p.add_argument('--viewer-root',type=Path,required=True)
 p.add_argument('--viewer-base',default='http://127.0.0.1');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 db=sqlite3.connect('file:'+str(a.root/'queue.sqlite3')+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
 rows=db.execute('SELECT * FROM tasks').fetchall();assert len(rows)==630 and all(r['state']=='complete' for r in rows)
 actual={(r['sid'],r['grp'],r['turn']):r for r in rows};expected=set();samples=load(a.data);paths=set();checked=0
 views={g:read(a.viewer_root/f'view_{g}.json')['entries'] for g in 'AB'}
 for g in views:assert len(views[g])==150 and sum(map(len,views[g].values()))==390
 for s in samples:
  with Image.open(s.image) as im:source_hash=image_hash(im);size=list(bucket_size(*im.size,768))
  for group in 'AB':
   history=[source_hash]
   for turn in range(1,len(s.instructions)+1):
    rg='shared' if turn==1 else group;key=(s.session_id,rg,turn);expected.add(key);row=actual[key];r=json.loads(row['record'])
    validate_record(r,history_spec(s,rg,turn,history[:]))
    path=Path(row['image']);assert sha(path)==r['file_sha256']==row['file_sha'];assert r['size']==size
    with Image.open(path) as im:assert image_hash(im)==row['rgb']==r['output_hash'] and list(im.size)==size
    history.append(row['rgb']);paths.add(str(path));v=views[group][s.session_id][str(turn)]
    assert v['phase']=='formal' and v['status']=='complete' and v['file_sha256']==row['file_sha'] and v['image_path']==str(path)
    assert bool(v['shared_first'])==(turn==1);checked+=1
  assert views['A'][s.session_id]['1']['image_path']==views['B'][s.session_id]['1']['image_path']
 assert set(actual)==expected and len(paths)==630 and checked==780
 http_counts={}
 for group,port in [('A',8777),('B',8778)]:
  with urllib.request.urlopen(f'{a.viewer_base}:{port}/api/manifest') as resp:m=json.load(resp)
  assert len(m['sessions'])==150;count=0
  for s in m['sessions']:
   assert len(s['turns']) in (2,5)
   for t in s['turns']:
    v=views[group][s['id']][str(t['turn'])];url=t['result']['image_url']
    with urllib.request.urlopen(f'{a.viewer_base}:{port}'+url) as resp:body=resp.read()
    assert hashlib.sha256(body).hexdigest()==v['file_sha256'];count+=1
  assert count==390;http_counts[group]=count
 jobs=db.execute('SELECT * FROM jobs').fetchall();assert jobs and all(j['state']=='complete' for j in jobs);incidents=[]
 for j in jobs:
  rel='batches/'+j['id'];batch=a.root/rel if j['host']=='a800_0' else a.root/'archive/a800_1'/rel
  assert sha(batch/'batch.receipt.json')==j['receipt_sha']
  memory=read(batch/'gpu_memory.json');assert memory['start_observed']
  if memory['min_free_bytes']<4*2**30:
   recovery=read(batch/'resource_recovery.json')
   assert recovery['memory_sha256']==sha(batch/'gpu_memory.json') and recovery['receipt_sha256']==j['receipt_sha']
   assert recovery['released_gpu_memory_mib']<256 and not (batch/'worker_failure.json').exists()
   incidents.append(dict(job=j['id'],host=j['host'],gpu=j['gpu'],minimum_free_gib=memory['min_free_bytes']/2**30,recovery=str(batch/'resource_recovery.json')))
  if j['host']=='a800_1':
   transfer=read(a.root/'transfers'/f"{j['id']}.json");assert transfer['status']=='passed'
   for f in transfer['files']:assert sha(a.root/'archive/a800_1'/f['path'])==f['sha256']
 write(a.output,dict(status='passed',time=time.time(),sessions=150,independent_generations=630,display_positions=780,
    per_group_turns=390,http_images=http_counts,formal_jobs=len(jobs),shared_first=150,
    run_fingerprint=read(a.root/'runtime_identity.json')['fingerprint'],resource_incidents=incidents,
    resource_status='recovered_allocator_high_water_incidents' if incidents else 'passed_without_incident',scope='engineering integrity only; no edit-quality score'))
 print(json.dumps(dict(status='passed',receipt=str(a.output),positions=checked)))

if __name__=='__main__':main()
