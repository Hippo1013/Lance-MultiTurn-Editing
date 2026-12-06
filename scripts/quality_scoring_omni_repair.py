#!/usr/bin/env python3
"""Authorized constrained Omni completion, preserving every usable first answer."""
from __future__ import annotations
import argparse,concurrent.futures,gzip,hashlib,json,time
from pathlib import Path
from quality_scoring import Ledger,QA_PROMPT,canonical,image_part,read,sha,text_response,write

VERSION='omni_constrained_r8'
AUTHORIZATION='2026-10-31 user: 那你直接对这些问题做一下修复就好了。'

def evidence(folder):
 paths=[folder/'manifest.json',folder/'manifest-identity.json',folder/'results/omni/scores.json']
 paths+=list((folder/'requests/vlm').rglob('*'))
 return {str(p.relative_to(folder)):sha(p) for p in paths if p.is_file()}

def repair_one(c,task):
 root=Path(c['run']);original=root/'tasks'/task;target=root/'repairs'/VERSION/'tasks'/task
 target.mkdir(parents=True,exist_ok=True)
 identity_file=target/'original-identity.json';before=evidence(original)
 if identity_file.exists():
  if read(identity_file)!=before:raise RuntimeError('Original evidence changed: '+task)
 else:write(identity_file,before)
 s=read(original/'manifest.json')['sessions'][0]
 if s['dataset']!='omni':raise ValueError('Omni only')
 for path,digest in zip(s['images'],s['sha256']):
  if sha(path)!=digest:raise RuntimeError('Image identity changed: '+path)
 bank=root/'qa-bank';bank_id=read(bank/'identity.json')
 originals={}
 for receipt in sorted((original/'requests/vlm').glob('*/receipt.json')):
  p=receipt.parent
  with gzip.open(p/'request.json.gz','rt') as f:payload=json.load(f)
  key=hashlib.sha256(('/v1/chat/completions\n'+canonical(payload)).encode()).hexdigest()
  if read(receipt)['identity']!=key:raise RuntimeError('Request identity differs')
  originals.setdefault(key,[]).append(p)
 ledger=Ledger(target/'requests/vlm',c['endpoint']);rows=[];reuse=[];replacements=[];new=[]
 for turn in range(1,s['turn_count']+1):
  key=hashlib.sha256((s['session_id']+':'+str(turn)).encode()).hexdigest();qfile=bank/(key+'.json')
  if sha(qfile)!=bank_id['files'][qfile.name]:raise RuntimeError('Frozen QA identity differs')
  decisions=[]
  for number,item in enumerate(read(qfile)['qa_pairs'],1):
   payload={'model':'qwen38','messages':[{'role':'user','content':[image_part(s['images'][turn]),{'type':'text','text':QA_PROMPT.format(**item)}]}],'temperature':0,'max_tokens':16}
   identity=hashlib.sha256(('/v1/chat/completions\n'+canonical(payload)).encode()).hexdigest()
   previous=originals.get(identity,[])
   if len(previous)>1:raise RuntimeError('Multiple original answers require explicit selection: '+task)
   answer=None;reference=None
   if previous:
    p=previous[0]
    if not (p/'response.json').exists():raise RuntimeError('Omni ambiguous request requires separate transport authorization: '+str(p))
    raw=text_response(read(p/'response.json'))
    if raw.strip().lower() in ['true','false']:
     answer=raw;reference={'response_path':str(p/'response.json'),'response_sha256':sha(p/'response.json'),'identity':identity}
     reuse.append(reference)
    else:replacements.append({'turn':turn,'qa_number':number,'original_response_path':str(p/'response.json'),'original_response_sha256':sha(p/'response.json'),'reason':'unparseable original answer'})
   if answer is None:
    constrained=dict(payload,structured_outputs={'choice':['True','False']})
    answer=text_response(ledger.call('/v1/chat/completions',constrained))
    if not previous:new.append({'turn':turn,'qa_number':number})
   v=answer.strip().lower()
   if v not in ['true','false']:raise ValueError('Constrained verdict still unparseable: '+answer)
   decisions.append({'qa':item,'raw':answer,'value':v=='true','original_answer':reference})
  rows.append({'turn':turn,'QA':int(all(d['value'] for d in decisions)),'decisions':decisions})
 if evidence(original)!=before:raise RuntimeError('Original files changed during repair')
 result=target/'results/omni/qa.json'
 write(result,{'rows':rows,'implementation':'project-completion-v2-authorized-constrained-unresolved-only','prompt':QA_PROMPT,'authorization':AUTHORIZATION,'qa_bank_identity_sha256':sha(bank/'identity.json')})
 alias=original/'repairs'/VERSION;alias.parent.mkdir(parents=True,exist_ok=True)
 if alias.is_symlink():
  if alias.resolve()!=target.resolve():raise RuntimeError('Repair alias mismatch')
 elif alias.exists():raise RuntimeError('Repair alias already occupied')
 else:alias.symlink_to(target.resolve(),target_is_directory=True)
 marker={'status':'valid','task':task,'version':VERSION,'time':time.time(),'scores_relative':f'repairs/{VERSION}/results/omni/qa.json','scores_sha256':sha(result),'authorization':AUTHORIZATION,'originals_unchanged':True,'reused_original_answers':reuse,'replaced_unparseable_answers':replacements,'new_first_questions':new,'qa_bank_identity_sha256':sha(bank/'identity.json'),'entry':str(Path(__file__).resolve()),'entry_sha256':sha(__file__)}
 write(target/'repair-receipt.json',marker);write(original/'qa-repair-valid.json',marker)
 return {'task':task,'status':'completed','reused':len(reuse),'replaced_unparseable':len(replacements),'new_first_questions':len(new),'qa_rounds':len(rows)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--tasks',nargs='+',required=True);p.add_argument('--concurrency',type=int,default=8);args=p.parse_args();c=read(args.config)
 root=Path(c['run'])/'repairs'/VERSION;write(root/'authorization.json',{'authorization':AUTHORIZATION,'tasks':args.tasks,'time':time.time()})
 results=[]
 def one(task):
  try:return repair_one(c,task)
  except Exception as e:return {'task':task,'status':'error','error':str(e)}
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
  for result in pool.map(one,args.tasks):
   results.append(result);write(root/'repair-progress.json',results);print(json.dumps(result,ensure_ascii=False),flush=True)
 write(root/'repair-summary.json',results)
 if any(x['status']!='completed' for x in results):raise SystemExit(1)
if __name__=='__main__':main()
