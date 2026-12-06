#!/usr/bin/env python3
"""Stream only completed textual evaluator results; never include image/request data."""
import argparse,hashlib,io,json,tarfile,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('mode',choices=['export','import']);p.add_argument('--run',type=Path,required=True);p.add_argument('--admissions',type=Path);p.add_argument('--source',default='a100');a=p.parse_args()
import sys
if a.mode=='export':
 tasks=json.loads(a.admissions.read_text())['tasks'];records={}
 with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tar:
  for task in tasks:
   folder=a.run/'tasks'/task
   error=folder/'error.json'
   if error.exists():
    name=str(error.relative_to(a.run));data=error.read_bytes();records[name]=hashlib.sha256(data).hexdigest();info=tarfile.TarInfo(name);info.size=len(data);tar.addfile(info,io.BytesIO(data))
   for kind in ['vlm','metrics']:
    marker=folder/(kind+'-completion.json')
    if not marker.exists() and not (kind=='vlm' and any((folder/x).exists() for x in ['repair-valid.json','qa-repair-valid.json'])):continue
    candidates=([marker] if marker.exists() else [])+list((folder/'results').rglob('*.json'))+list((folder/'results').rglob('*.jsonl'))
    for marker_name in ['repair-valid.json','qa-repair-valid.json'] if kind=='vlm' else []:
     repair_marker=folder/marker_name
     if repair_marker.exists():
      repaired=json.loads(repair_marker.read_text());effective=folder/repaired['scores_relative']
      if hashlib.sha256(effective.read_bytes()).hexdigest()!=repaired['scores_sha256']:raise RuntimeError('Repair score identity differs')
      candidates.extend([repair_marker,effective])
    native=folder/'native/lme/judge/results.json'
    if kind=='vlm' and native.exists():candidates.append(native)
    for path in candidates:
     name=str(path.relative_to(a.run))
     if name in records:continue
     data=path.read_bytes();records[name]=hashlib.sha256(data).hexdigest();info=tarfile.TarInfo(name);info.size=len(data);tar.addfile(info,io.BytesIO(data))
  data=json.dumps({'source':a.source,'files':records,'time':time.time()}).encode();info=tarfile.TarInfo('transfer-manifest.json');info.size=len(data);tar.addfile(info,io.BytesIO(data))
else:
 received={};conflicts=[];manifest=None
 with tarfile.open(fileobj=sys.stdin.buffer,mode='r|gz') as tar:
  for item in tar:
   if not item.isfile() or '..' in Path(item.name).parts or Path(item.name).is_absolute():raise RuntimeError('Invalid archive member')
   data=tar.extractfile(item).read()
   if item.name=='transfer-manifest.json':manifest=json.loads(data);continue
   if not item.name.startswith('tasks/') or not item.name.endswith(('.json','.jsonl')) or '/requests/' in item.name:raise RuntimeError('Unexpected non-result asset')
   target=a.run/item.name;digest=hashlib.sha256(data).hexdigest()
   if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
    conflicts.append(item.name);continue
   target.parent.mkdir(parents=True,exist_ok=True)
   if not target.exists():
    temporary=target.with_suffix(target.suffix+'.incoming');temporary.write_bytes(data);temporary.replace(target)
   received[item.name]=digest
 if manifest is None or any(received.get(k)!=v for k,v in manifest['files'].items()):raise RuntimeError('Transfer identity mismatch/conflict: '+str(conflicts))
 out=a.run/('text-results-import-'+a.source+'.json');out.write_text(json.dumps({'source':a.source,'files':received,'conflicts':conflicts,'time':time.time()},indent=2));print('Imported',len(received),'text result files')
