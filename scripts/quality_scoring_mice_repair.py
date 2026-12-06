#!/usr/bin/env python3
"""Repair detector transport failures using real saved detector/VLM responses.

Original score files and response directories are never overwritten. New native
calls, if needed after detector replay restores a previously skipped branch, are
written only in the independent repair task tree.
"""
from __future__ import annotations
import argparse,concurrent.futures,fcntl,gzip,hashlib,json,os,subprocess,sys,time
from pathlib import Path

REPAIR_NAME=os.environ.get('QUALITY_REPAIR_NAME','mice_transport_r5')

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(v):return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'))
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp-'+str(os.getpid()));t.write_text(json.dumps(v,ensure_ascii=False,indent=2));t.replace(p)
def detector_index(root):
 root=Path(root);repair=root/'repairs'/REPAIR_NAME;candidates={};invalid=[]
 for response in (root/'detector').glob('*/grounding-requests/*/response.json'):
  request=response.with_name('request.json')
  try:
   body=read(request);answer=read(response)
   if answer.get('success') is not True or not isinstance(answer.get('detections'),dict):continue
   key=hashlib.sha256(canonical(body).encode()).hexdigest()
   candidates.setdefault(key,[]).append(response)
  except Exception as e:invalid.append({'path':str(response),'error':str(e)})
 index={};identities={};conflicts=[]
 for key,paths in candidates.items():
  paths.sort(key=lambda p:(p.stat().st_mtime_ns,str(p)));first=paths[0];index[key]=str(first.resolve())
  identities[key]={'response':str(first),'response_sha256':sha(first),'request':str(first.with_name('request.json')),'request_sha256':sha(first.with_name('request.json')),'all_successful_responses':[str(p) for p in paths]}
  if len({canonical(read(p)) for p in paths})>1:conflicts.append(key)
 write(repair/'detector-replay-index.json',index)
 write(repair/'detector-replay-index-identity.json',{'time':time.time(),'unique_payloads':len(index),'successful_responses':sum(len(v) for v in candidates.values()),'duplicates_with_different_responses':conflicts,'selection':'earliest saved successful actual response by mtime_ns, path tie break','files':identities,'unreadable_records':invalid})
 return repair/'detector-replay-index.json'
def actors(task,repair_task=None):
 found=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:args=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
  if '--task' in args and args[args.index('--task')+1]==task and '--kind' in args and args[args.index('--kind')+1]=='vlm':found.append(int(p.name))
 return found

def source_identity(original):
 files={str(p.relative_to(original)):sha(p) for p in (original/'requests/vlm').glob('*/response.json')}
 scores=original/'results/mice/scores.json'
 return {'responses':files,'score_sha256':sha(scores) if scores.exists() else None,'manifest_sha256':sha(original/'manifest.json'),'manifest_identity_sha256':sha(original/'manifest-identity.json')}

def prepare_task(root,task):
 original=root/'tasks'/task;repair=root/'repairs'/REPAIR_NAME;target=repair/'tasks'/task
 marker=original/'infrastructure-invalid.json'
 if not marker.exists():write(marker,{'task':task,'reason':'native detector HTTP transport failed; original numerical scores excluded until validated repair','audit':str(root/'mice-detector-timeout-audit.json'),'time':time.time(),'original_scores_and_answers_preserved':True})
 if actors(task):return {'task':task,'state':'waiting_for_original_actor','pids':actors(task)}
 target.mkdir(parents=True,exist_ok=True)
 for name in ['manifest.json','manifest-identity.json']:
  dest=target/name;source=original/name
  if dest.exists() and dest.read_bytes()!=source.read_bytes():raise RuntimeError('Repair input identity changed: '+str(dest))
  if not dest.exists():dest.write_bytes(source.read_bytes())
 old=source_identity(original);identity=target/'original-identity.json'
 if identity.exists() and read(identity)!=old:raise RuntimeError('Original evidence changed after repair preparation: '+task)
 if not identity.exists():write(identity,old)
 requests=target/'requests/vlm';requests.mkdir(parents=True,exist_ok=True)
 ambiguous=[]
 for source in sorted((original/'requests/vlm').glob('*')):
  if not source.is_dir():continue
  if not (source/'response.json').exists() and not (source/'not-sent.json').exists():ambiguous.append(str(source))
  dest=requests/source.name
  if dest.is_symlink():
   if dest.resolve()!=source.resolve():raise RuntimeError('Wrong original response link: '+str(dest))
  elif dest.exists():raise RuntimeError('Repair response number collides with original: '+str(dest))
  else:dest.symlink_to(source.resolve(),target_is_directory=True)
 if ambiguous:
  write(target/'repair-state.json',{'task':task,'state':'pending_ambiguous_original_request','paths':ambiguous,'time':time.time()});return {'task':task,'state':'pending_ambiguous_original_request'}
 return {'task':task,'state':'prepared','linked_original_responses':len(old['responses'])}

def prepare(config,audit=None):
 c=read(config);root=Path(c['run']);repair=root/'repairs'/REPAIR_NAME;index=detector_index(root)
 affected=read(audit or root/'mice-detector-timeout-audit.json')['affected'];taskids=[x['task'] for x in affected]
 rc=dict(c,run=str(repair),detector_replay_index=str(index));write(repair/'config.json',rc)
 states=[]
 for task in taskids:
  try:states.append(prepare_task(root,task))
  except Exception as e:states.append({'task':task,'state':'prepare_error','error':str(e)})
 write(repair/'actor-audit.json',{'time':time.time(),'tasks':{t:actors(t) for t in taskids}})
 write(repair/'repair-plan.json',{'original_run':str(root),'tasks':taskids,'states':states,'time':time.time(),'scope':'native detector transport recovery; saved VLM first answers replayed; originals retained'})
 return states

def verify_original(root,task):
 target=root/'repairs'/REPAIR_NAME/'tasks'/task;expected=read(target/'original-identity.json');actual=source_identity(root/'tasks'/task)
 if expected!=actual:raise RuntimeError('Original score or model responses changed: '+task)
 return expected

def finish(root,task,entry):
 repair=root/'repairs'/REPAIR_NAME;target=repair/'tasks'/task;original=root/'tasks'/task;scores=target/'results/mice/scores.json'
 if not (target/'vlm-completion.json').exists() or not scores.exists():raise RuntimeError('Repair worker has no complete native score')
 old=verify_original(root,task);links=[];new=[]
 for p in sorted((target/'requests/vlm').glob('*')):
  if p.is_symlink():
   if (p/'response.json').exists():links.append({'path':str(p.resolve()/'response.json'),'sha256':sha(p/'response.json')})
  elif p.is_dir():
   new.append({'path':str(p),'response_sha256':sha(p/'response.json') if (p/'response.json').exists() else None,'has_response':(p/'response.json').exists()})
 if any(not x['has_response'] for x in new):raise RuntimeError('New native request lacks a saved response')
 alias=original/'repairs'/REPAIR_NAME;alias.parent.mkdir(parents=True,exist_ok=True)
 if alias.is_symlink():
  if alias.resolve()!=target.resolve():raise RuntimeError('Repair alias changed')
 elif alias.exists():raise RuntimeError('Existing original repair alias is not a symlink')
 else:alias.symlink_to(target.resolve(),target_is_directory=True)
 replay_file=target/'requests/vlm/replay-events.jsonl';events=[json.loads(line) for line in replay_file.read_text().splitlines()] if replay_file.exists() else []
 original_paths={str((original/relative).resolve()):h for relative,h in old['responses'].items()}
 consumed={}
 for event in events:
  path=event['response_path']
  if path in original_paths:
   if event['response_sha256']!=original_paths[path]:raise RuntimeError('Replayed original response hash changed')
   consumed[path]=event['response_sha256']
 receipt={'status':'valid','task':task,'time':time.time(),'scores_relative':f'repairs/{REPAIR_NAME}/results/mice/scores.json','scores_sha256':sha(scores),'original_scores_sha256':old['score_sha256'],'original_manifest_sha256':old['manifest_sha256'],'linked_original_responses':links,'reused_original_responses':[{'path':path,'sha256':digest} for path,digest in sorted(consumed.items())],'replay_event_count':len(events),'new_native_calls':new,'new_native_call_count':len(new),'entry':str(entry),'entry_sha256':sha(entry),'detector_index_sha256':sha(repair/'detector-replay-index.json'),'originals_unchanged':True}
 write(target/'repair-receipt.json',receipt);write(original/'repair-valid.json',receipt);write(target/'repair-state.json',{'state':'completed','time':time.time(),'task':task,'new_native_calls':len(new)})
 return {'task':task,'state':'completed','linked_original_responses':len(links),'reused_original_responses':len(consumed),'new_native_calls':len(new)}

def run(config,entry,audit=None,concurrency=2):
 c=read(config);root=Path(c['run']);repair=root/'repairs'/REPAIR_NAME;prepare(config,audit);plan=read(repair/'repair-plan.json');entry=Path(entry)
 if 'detector_replay_index' not in entry.read_text():raise RuntimeError('Provided worker entry has no r5 detector replay support')
 def one(task):
  target=repair/'tasks'/task;target.mkdir(parents=True,exist_ok=True)
  with (target/'repair.lock').open('a') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:return {'task':task,'state':'already_owned'}
   while actors(task):
    write(target/'repair-state.json',{'state':'waiting_for_original_actor','task':task,'pids':actors(task),'time':time.time()});time.sleep(5)
   state=prepare_task(root,task)
   if state['state']!='prepared':return state
   valid=root/'tasks'/task/'repair-valid.json'
   if valid.exists():
    record=read(valid)
    if record['scores_sha256']==sha(target/'results/mice/scores.json'):return {'task':task,'state':'already_completed'}
   if (target/'vlm-completion.json').exists():
    recorded=read(target/'repair-worker.json');return finish(root,task,Path(recorded['entry']))
   write(target/'repair-state.json',{'state':'running','task':task,'time':time.time()})
   env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost');env['LD_LIBRARY_PATH']='/home/chs/tools/cuda-compat/compat:/home/chs/envs/quality-judge/lib:'+env.get('LD_LIBRARY_PATH','') if str(root).startswith('/home/chs') else env.get('LD_LIBRARY_PATH','');env['PYTHONPATH']=str(Path(c['sources'])/'clip')+':'+env.get('PYTHONPATH','')
   with (target/'worker-r5.log').open('a') as log:
    process=subprocess.Popen([c['worker_python'],'-B','-u',str(entry),'worker','--config',str(repair/'config.json'),'--task',task,'--kind','vlm'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(target/'repair-worker.json',{'pid':process.pid,'entry':str(entry),'time':time.time()});code=process.wait()
   if code:write(target/'repair-state.json',{'state':'worker_error','task':task,'exit_code':code,'time':time.time()});return {'task':task,'state':'worker_error','exit_code':code}
   try:return finish(root,task,entry)
   except Exception as e:write(target/'repair-state.json',{'state':'validation_error','task':task,'error':str(e),'time':time.time()});return {'task':task,'state':'validation_error','error':str(e)}
 results=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=min(2,concurrency)) as pool:
  futures={pool.submit(one,t):t for t in plan['tasks']}
  for future in concurrent.futures.as_completed(futures):
   try:result=future.result()
   except Exception as e:result={'task':futures[future],'state':'helper_error','error':str(e)}
   results.append(result);write(repair/'repair-progress.json',{'time':time.time(),'total':len(plan['tasks']),'results':results})
 write(repair/'repair-summary.json',{'time':time.time(),'total':len(plan['tasks']),'results':results})
 return results

def main():
 a=argparse.ArgumentParser();a.add_argument('command',choices=['prepare','index','run','status']);a.add_argument('--config',type=Path,required=True);a.add_argument('--audit',type=Path);a.add_argument('--entry',type=Path);a.add_argument('--concurrency',type=int,default=2);v=a.parse_args();c=read(v.config);root=Path(c['run']);repair=root/'repairs'/REPAIR_NAME
 if v.command=='index':print(detector_index(root))
 elif v.command=='prepare':print(json.dumps(prepare(v.config,v.audit),ensure_ascii=False))
 elif v.command=='run':
  if not v.entry:raise SystemExit('--entry is required for the frozen r5 worker')
  print(json.dumps(run(v.config,v.entry,v.audit,v.concurrency),ensure_ascii=False))
 else:
  plan=read(repair/'repair-plan.json');print(json.dumps({'tasks':len(plan['tasks']),'states':[read(repair/'tasks'/t/'repair-state.json') if (repair/'tasks'/t/'repair-state.json').exists() else {'task':t,'state':'prepared'} for t in plan['tasks']]},ensure_ascii=False))
if __name__=='__main__':main()
