#!/usr/bin/env python3
"""Hash receipts for selective experiment-result transfers; no model/environment copies."""
import argparse,hashlib,json,re,sys,time
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while chunk:=f.read(8*1024*1024):h.update(chunk)
 return h.hexdigest()

def selected(root):
 return sorted(p for p in (root/'results').rglob('turn_*') if p.is_file() and re.fullmatch(r'turn_(?:\d+|0_input)\.(png|json)',p.name))

def main():
 a=argparse.ArgumentParser();a.add_argument('command',choices=['inventory','verify']);a.add_argument('root',type=Path);v=a.parse_args()
 if v.command=='inventory':
  paths=selected(v.root);data={'source_root':str(v.root),'created':time.time(),'files':{str(p.relative_to(v.root)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths}}
  print(json.dumps(data,separators=(',',':')));return
 data=json.load(sys.stdin);errors=[]
 for relative,entry in data['files'].items():
  p=v.root/relative
  if not p.is_file() or p.stat().st_size!=entry['bytes'] or sha(p)!=entry['sha256']:errors.append(relative)
 receipt=dict(data,destination_root=str(v.root),verified=time.time(),status='passed' if not errors else 'failed',errors=errors)
 (v.root/'transfer-receipt.json').write_text(json.dumps(receipt,indent=2))
 print(json.dumps({'status':receipt['status'],'files':len(data['files']),'png':sum(x.endswith('.png') for x in data['files']),'output_png':sum(bool(re.fullmatch(r'turn_\d+\.png',Path(x).name)) for x in data['files']),'source_input_png':sum(x.endswith('turn_0_input.png') for x in data['files']),'errors':errors}))
 raise SystemExit(bool(errors))
if __name__=='__main__':main()
