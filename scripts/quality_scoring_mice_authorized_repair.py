#!/usr/bin/env python3
"""User-authorized resend of unresolved MICE requests, retaining all prior evidence."""
from __future__ import annotations
import argparse,hashlib,json,os,time
from pathlib import Path
import quality_scoring_mice_repair as base

AUTHORIZATION='2026-10-31 user: 那你直接对这些问题做一下修复就好了; explicitly authorizes replacing unresolved requests while reusing existing valid first answers'
read,write,sha=base.read,base.write,base.sha

def request_files(original):
 return {str(p.relative_to(original)):sha(p) for p in (original/'requests/vlm').rglob('*') if p.is_file()}

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--entry',type=Path,required=True);p.add_argument('--tasks',nargs='+',required=True);p.add_argument('--repair-name',default='mice_authorized_r7');p.add_argument('--detector-index',type=Path);p.add_argument('--concurrency',type=int,default=2);a=p.parse_args()
 if '/' in a.repair_name or a.repair_name in ['.','..']:raise ValueError('Invalid repair version name')
 c=read(a.config);root=Path(c['run']);base.REPAIR_NAME=a.repair_name;repair=root/'repairs'/a.repair_name
 allowed={t['task'] for t in read(root/'manifest.json')['tasks']}
 for task in a.tasks:
  if task not in allowed or '/mice/' not in task:raise ValueError('Task outside MICE manifest: '+task)
  if base.actors(task):raise RuntimeError('Task actor still running: '+task)
 index=a.detector_index or Path(c.get('detector_replay_index',root/'repairs/mice_transport_r5/detector-replay-index.json'))
 if not index.is_file():raise FileNotFoundError('Existing detector replay index required: '+str(index))
 audit=repair/'authorized-scope.json';scope={'authorization':AUTHORIZATION,'time':time.time(),'affected':[{'task':t} for t in a.tasks],'entry':str(a.entry),'entry_sha256':sha(a.entry),'model_reloaded':False}
 if audit.exists():
  if [v['task'] for v in read(audit)['affected']]!=a.tasks:raise RuntimeError('Existing authorization scope differs')
 else:write(audit,scope)

 def existing_detector_index(unused_root):
  dest=repair/'detector-replay-index.json'
  if dest.exists() and sha(dest)!=sha(index):raise RuntimeError('Existing detector replay index changed')
  if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(index.read_bytes())
  write(repair/'detector-index-source.json',{'path':str(index),'sha256':sha(index),'time':time.time(),'entries':len(read(index))})
  return dest
 base.detector_index=existing_detector_index

 def prepare_task(unused_root,task):
  original=root/'tasks'/task;target=repair/'tasks'/task
  if base.actors(task):return {'task':task,'state':'waiting_for_actor','pids':base.actors(task)}
  target.mkdir(parents=True,exist_ok=True)
  for name in ['manifest.json','manifest-identity.json']:
   dest=target/name;source=original/name
   if dest.exists() and dest.read_bytes()!=source.read_bytes():raise RuntimeError('Original manifest identity changed')
   if not dest.exists():dest.write_bytes(source.read_bytes())
  old=base.source_identity(original);identity=target/'original-identity.json'
  if identity.exists() and read(identity)!=old:raise RuntimeError('Original scores/responses changed')
  if not identity.exists():write(identity,old)
  files=request_files(original);file_identity=target/'original-request-files.json'
  if file_identity.exists() and read(file_identity)!=files:raise RuntimeError('Prior request evidence changed')
  if not file_identity.exists():write(file_identity,files)
  ledger=target/'requests/vlm';ledger.mkdir(parents=True,exist_ok=True);unresolved=[]
  for source in sorted((original/'requests/vlm').glob('*')):
   if not source.is_dir():continue
   if not (source/'response.json').exists():
    receipt=read(source/'receipt.json') if (source/'receipt.json').exists() else {}
    unresolved.append({'source':str(source),'identity':receipt.get('identity'),'path':receipt.get('path'),'original_request_sha256':sha(source/'request.json.gz') if (source/'request.json.gz').exists() else None,'reason':'explicitly authorized resend of unresolved previous request','previous_not_sent':(source/'not-sent.json').exists()})
    continue
   dest=ledger/source.name
   if dest.is_symlink():
    if dest.resolve()!=source.resolve():raise RuntimeError('Wrong original answer link')
   elif dest.exists():raise RuntimeError('Original-answer numbering collision')
   else:dest.symlink_to(source.resolve(),target_is_directory=True)
  marker=target/'authorized-unresolved-requests.json'
  if marker.exists() and read(marker)['requests']!=unresolved:raise RuntimeError('Authorized missing-request scope changed')
  if not marker.exists():write(marker,{'authorization':AUTHORIZATION,'requests':unresolved,'time':time.time(),'old_request_directories_excluded_from_new_ledger':True})
  return {'task':task,'state':'prepared','valid_original_responses':len(old['responses']),'authorized_unresolved_requests':len(unresolved)}
 base.prepare_task=prepare_task
 original_finish=base.finish
 def finish(unused_root,task,entry):
  target=repair/'tasks'/task;original=root/'tasks'/task
  if request_files(original)!=read(target/'original-request-files.json'):raise RuntimeError('Prior request bytes changed during authorized recovery')
  result=original_finish(root,task,entry);receipt=read(target/'repair-receipt.json');unknown={v['identity']:v for v in read(target/'authorized-unresolved-requests.json')['requests'] if v['identity']}
  resends=[];firsts=[]
  for call in receipt['new_native_calls']:
   folder=Path(call['path']);record=read(folder/'receipt.json');row=dict(call,identity=record['identity'])
   if record['identity'] in unknown:row['original_unresolved_request']=unknown[record['identity']]['source'];resends.append(row)
   else:firsts.append(row)
  receipt.update(authorization=AUTHORIZATION,authorized_resends=resends,authorized_resend_count=len(resends),new_necessary_first_calls=firsts,new_necessary_first_call_count=len(firsts),all_prior_request_bytes_unchanged=True,authorized_scope=str(audit))
  write(target/'repair-receipt.json',receipt);write(original/'repair-valid.json',receipt)
  result.update(authorized_resends=len(resends),new_necessary_first_calls=len(firsts));return result
 base.finish=finish
 results=base.run(a.config,a.entry,audit,min(2,a.concurrency))
 export=[];totals={'actual_reused_original_responses':0,'authorized_resends':0,'new_necessary_first_calls':0,'valid_tasks':0}
 for task in a.tasks:
  marker=root/'tasks'/task/'repair-valid.json'
  if not marker.exists():continue
  receipt=read(marker)
  if not receipt['scores_relative'].startswith('repairs/'+a.repair_name+'/'):continue
  score=root/'tasks'/task/receipt['scores_relative']
  if sha(score)!=receipt['scores_sha256']:raise RuntimeError('Published score hash differs')
  export.append({'task':task,'scores':read(score),'scores_sha256':sha(score),'receipt':receipt})
  totals['valid_tasks']+=1;totals['actual_reused_original_responses']+=len(receipt['reused_original_responses']);totals['authorized_resends']+=receipt.get('authorized_resend_count',0);totals['new_necessary_first_calls']+=receipt.get('new_necessary_first_call_count',0)
 write(repair/'validated-text-results.json',{'authorization':AUTHORIZATION,'results':export,'totals':totals,'originals_preserved':True,'model_reloaded':False})
 write(repair/'authorized-repair-summary.json',{'time':time.time(),'results':results,'totals':totals,'scope':str(audit)})
 print(json.dumps(totals,ensure_ascii=False))
if __name__=='__main__':main()
