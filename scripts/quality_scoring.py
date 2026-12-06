#!/usr/bin/env python3
"""Full native evaluation with isolated session workers and durable model transport."""
from __future__ import annotations
import argparse, concurrent.futures, contextlib, gzip, hashlib, json, os, statistics
from pathlib import Path
import subprocess, sys, threading, time, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_REVISION='236dfdf285828023ca3bcd3f37366c58a3469b13'
QA_PROMPT='Given the image, determine whether the provided answer is semantically correct for the question.\nQuestion: {question}\nAnswer: {correct_answer}\nReturn only True or False.'
SOURCES={'compbench':'ca0ec0dea6ce2ced7d42e26afdedd712034e6b56','i2ebench':'55f9a4dbff1b0782bedbd898ac686a529fbb8c8c','lme':'89f1e42083baa0df3c30fda6a9aa1623301751f3','magicbrush':'d2d7f84d71ff23154e3f16f0c8f19392782bd201','mice':'26b55829246e1a67fc3c8d522324fee3d49cd954','mse':'97cd2c5701e694dabcfea320c0cf59893d427fab','omni':'d957aea591d98b7840db6d12a788d624e8b35bc4','weave':'dfc17dd997f754f4860e195a412d414d074eb9ae'}
def read(p): return json.loads(Path(p).read_text())
def read_json_records(p):
 content=Path(p).read_text()
 try:return json.loads(content)
 except json.JSONDecodeError:return [json.loads(line) for line in content.splitlines() if line.strip()]
def get_repair_score(folder):
 folder=Path(folder);marker=folder/'repair-valid.json'
 if not marker.exists():return None
 value=read(marker);path=folder/value['scores_relative']
 return path if path.is_file() and sha(path)==value['scores_sha256'] else None

def get_qa_score(folder):
 folder=Path(folder);marker=folder/'qa-repair-valid.json'
 if marker.exists():
  value=read(marker);path=folder/value['scores_relative']
  if path.is_file() and sha(path)==value['scores_sha256']:return path
  return None
 path=folder/'results/omni/qa.json'
 return path if path.is_file() else None

def completed_kind(folder,kind,dataset):
 folder=Path(folder)
 return (folder/(kind+'-completion.json')).exists() or (kind=='vlm' and (get_repair_score(folder) is not None or (dataset=='omni' and get_qa_score(folder) is not None)))

def infrastructure_valid(folder):
 return not (Path(folder)/'infrastructure-invalid.json').exists() or get_repair_score(folder) is not None

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(v): return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'))
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp-'+str(threading.get_ident()));t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False));t.replace(p)
def post(url,payload):
 req=urllib.request.Request(url,data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=1800) as r:return json.load(r)
def text_response(r):
 if 'choices' in r:return r['choices'][0]['message'].get('content','')
 return '\n'.join(p.get('text','') for item in r.get('output',[]) for p in item.get('content',[]) if p.get('type')=='output_text')
def image_part(p):
 import base64
 return {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(Path(p).read_bytes()).decode()}}

class Ledger:
 """One ordered stream per native routine; saved answers replay at the same call ordinal."""
 def __init__(self,root,endpoint,model='qwen38'):
  self.root=Path(root);self.endpoint=endpoint.rstrip('/');self.model=model;self.index=0;self.lock=threading.Lock();self.used=set();self.blocked=False
 def call(self,path,payload):
  if self.blocked:raise RuntimeError('This task has an unresolved transport request')
  identity=hashlib.sha256((path+'\n'+canonical(payload)).encode()).hexdigest()
  with self.lock:
   existing=sorted(self.root.glob('*/receipt.json'))
   for previous in existing:
    if previous.parent.name in self.used:continue
    receipt=read(previous)
    if receipt['identity']!=identity:continue
    self.used.add(previous.parent.name)
    if (previous.parent/'response.json').exists():
     with (self.root/'replay-events.jsonl').open('a') as event:
      event.write(json.dumps({'response_path':str((previous.parent/'response.json').resolve()),'response_sha256':sha(previous.parent/'response.json'),'identity':identity,'time':time.time()})+'\n')
     return read(previous.parent/'response.json')
    if not (previous.parent/'not-sent.json').exists():
     self.blocked=True;raise RuntimeError('Ambiguous request retained; other tasks may continue')
   self.index=max([int(x.parent.name) for x in existing]+[self.index])+1
   folder=self.root/f'{self.index:05d}';self.used.add(folder.name)
  folder.mkdir(parents=True,exist_ok=True)
  with gzip.open(folder/'request.json.gz','wt') as f:json.dump(payload,f,ensure_ascii=False)
  write(folder/'receipt.json',{'identity':identity,'path':path,'started':time.time()})
  forwarded=json.loads(json.dumps(payload));forwarded['model']=self.model
  for msg in forwarded.get('messages',[]):
   for part in msg.get('content',[]) if isinstance(msg.get('content'),list) else []:
    if part.get('type')=='image_url':
     url=part.get('image_url',{}).get('url','')
     if url.startswith('/') and Path(url).is_file():part['image_url']=image_part(url)['image_url']
  if path.endswith('/responses'):
   for msg in forwarded.get('input',[]):
    for part in msg.get('content',[]):
     if part.get('type')=='input_image':part.setdefault('detail','auto')
  with gzip.open(folder/'backend-request.json.gz','wt') as f:json.dump(forwarded,f,ensure_ascii=False)
  try:response=post(self.endpoint+path,forwarded)
  except urllib.error.URLError as e:
   self.blocked=True
   write(folder/'transport-error.json',{'error':str(e),'time':time.time()})
   if isinstance(e.reason,ConnectionRefusedError):write(folder/'not-sent.json',{'error':str(e),'time':time.time()})
   raise
  write(folder/'response.json',response)
  write(folder/'receipt.json',{'identity':identity,'path':path,'completed':time.time(),'response_sha256':sha(folder/'response.json')})
  return response
 @contextlib.contextmanager
 def proxy(self):
  ledger=self
  class Handler(BaseHTTPRequestHandler):
   def log_message(self,*args):pass
   def do_GET(self):
    self.send_response(200);self.end_headers();self.wfile.write(b'{}')
   def do_POST(self):
    try:
     payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
     body=json.dumps(ledger.call(self.path,payload)).encode();status=200
    except Exception as e:body=json.dumps({'error':{'message':str(e)}}).encode();status=503
    self.send_response(status);self.send_header('Content-Type','application/json');self.end_headers()
    try:self.wfile.write(body)
    except BrokenPipeError:pass
  server=ThreadingHTTPServer(('127.0.0.1',0),Handler);server.daemon_threads=False;server.block_on_close=True;thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
  try:yield f'http://127.0.0.1:{server.server_port}'
  finally:server.shutdown();server.server_close();thread.join()

def prepare(config):
 c=read(config);root=Path(c['run']);data=Path(c['data']);dataset=read(data/'dataset.json');tasks=[];pending=[]
 source_locks={}
 for ds,commit in SOURCES.items():
  gitdir=Path(c['sources'])/ds/'.git'; head=(gitdir/'HEAD').read_text().strip()
  actual=(gitdir/head[5:]).read_text().strip() if head.startswith('ref: ') and (gitdir/head[5:]).exists() else head
  if actual.startswith('ref: '):actual=next(line.split()[0] for line in (gitdir/'packed-refs').read_text().splitlines() if line.endswith(' '+head[5:]))
  if actual!=commit:raise RuntimeError(f'Upstream revision mismatch: {ds}')
  source_locks[ds]={'commit':commit,'files':{str(p.relative_to(Path(c['sources'])/ds)):sha(p) for p in (Path(c['sources'])/ds).rglob('*.py') if '.git' not in p.parts and '__pycache__' not in p.parts}}
 for group,locations in c['groups'].items():
  for sample in dataset['samples']:
   sid=sample['session_id'];n=len(sample['instructions']);directory=None
   for location in locations:
    for pattern in ['results','hosts/a800_0/gpu0/results']:
     candidate=Path(location)/pattern/sid
     if all((candidate/f'turn_{t}.png').is_file() and (candidate/f'turn_{t}.json').is_file() for t in range(1,n+1)):
      directory=candidate;break
    if directory:break
   if directory is None:pending.append({'group':group,'session':sid,'turns':n});continue
   raw=data/sample['raw_annotation'];images=[str(data/sample['source_image'])]+[str(directory/f'turn_{t}.png') for t in range(1,n+1)]
   assets=[dict(x,absolute_path=str(data/x['path'])) for x in sample['annotation']['images']]
   s=dict(dataset=sample['dataset'],id=sample['id'],session_id=sid,turn_count=n,instructions=sample['instructions'],images=images,sha256=[sha(p) for p in images],raw_annotation=str(raw),raw_annotation_sha256=sha(raw),raw=read(raw),annotation=sample['annotation'],assets=assets)
   taskid=group+'/'+sid;dest=root/'tasks'/taskid
   if (dest/'manifest.json').exists():
    old=read(dest/'manifest.json')['sessions'][0]
    if old!=s:raise RuntimeError('Existing task inputs changed: '+taskid)
   else:
    write(dest/'manifest.json',{'version':'quality-native-full-v1','group':group,'sessions':[s],'upstream':{},'model_revision':MODEL_REVISION})
    write(dest/'manifest-identity.json',{'sha256':sha(dest/'manifest.json')})
   manifest=read(dest/'manifest.json');manifest['upstream']={s['dataset']:source_locks[s['dataset']]}
   write(dest/'manifest.json',manifest);write(dest/'manifest-identity.json',{'sha256':sha(dest/'manifest.json')})
   tasks.append({'task':taskid,'group':group,'dataset':s['dataset'],'session':sid,'turns':n})
 write(root/'manifest.json',{'dataset_fingerprint':dataset['fingerprint'],'tasks':tasks,'pending':pending,'source_commits':SOURCES,'model_revision':MODEL_REVISION})
 write(root/'configuration.json',c);return {'tasks':len(tasks),'pending':len(pending),'turns':sum(x['turns'] for x in tasks)}

def setup_native(c,dest):
 import quality_native_pilot as p
 p.RUN=dest;p.SOURCES=Path(c['sources']);p.DATA=Path(c['data'])
 m=p.verify();s=m['sessions'][0]
 # The pilot's small-sample setup is reproduced for each isolated full-session task.
 if s['dataset']=='lme':
  target=dest/'native/lme'/s['raw']['id'];p.link(s['images'][0],target/'source.png')
  for t,image in enumerate(s['images'][1:],1):p.link(image,target/f'turn{t}.png')
 elif s['dataset']=='mse':
  from PIL import Image
  i=s['raw']['record']['index'];target=dest/'native/mse/data'/f'{i}.jpg';target.parent.mkdir(parents=True,exist_ok=True)
  if not target.exists():Image.open(s['images'][0]).save(target)
  for t,image in enumerate(s['images'][1:]):p.link(image,dest/'native/mse/generated'/f'{i}_turn{t}_rep0_seed{i}.png')
 elif s['dataset']=='weave':
  for n,image in enumerate(s['raw']['images']):
   p.link(s['images'][n],dest/'native/weave/generated'/Path(image).name)
   p.link(s['assets'][n]['absolute_path'],dest/'native/weave/references'/image)
 return p,s

def i2e(p,s,ledger):
 import requests
 source=p.SOURCES/'i2ebench/eval_scripts/metrics_utils'
 original_post=requests.post
 def recorded(url,json=None,**kw):
  from types import SimpleNamespace
  return SimpleNamespace(json=lambda:ledger.call('/v1/chat/completions',json))
 requests.post=recorded
 try:
  vl=p.module('native_i2e_vl',source/'qwenvl_utils.py');judge=p.module('native_i2e_judge',source/'qwen_utils.py');rows=[]
  for t,r in enumerate(s['raw'],1):
   record=r['record'];a=vl.qwenvl_run(s['images'][t],record['Evaluation'])
   b,prompt=judge.qwen_run(record['Evaluation'],a,record['Answer'])
   rows.append({'turn':t,'question':record['Evaluation'],'gt':record['Answer'],'VLM_judgement':a,'final_judgement':b,'accuracy':int('yes' in b.lower()),'native_judge_prompt':prompt})
  p.write(p.RUN/'results/i2ebench/scores.json',{'rows':rows})
 finally:requests.post=original_post

def omni_qa(c,p,s,ledger):
 import ast,requests
 bank=Path(c['run'])/'qa-bank';bank.mkdir(exist_ok=True)
 rows=[];source=p.SOURCES/'omni/dataset_construction/QA_generation.py'
 # Generation is serialized by a file lock; three groups share the same first QA generation.
 import fcntl
 for t,r in enumerate(s['raw'],1):
  key=hashlib.sha256((s['session_id']+':'+str(t)).encode()).hexdigest();qfile=bank/(key+'.json')
  with (bank/(key+'.lock')).open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   if not qfile.exists() and c.get('qa_bank_readonly',False):raise RuntimeError('Frozen QA bank not yet synchronized')
   if not qfile.exists():
    genledger=Ledger(bank/key,c['endpoint']);original=requests.post
    from types import SimpleNamespace
    def recorded(url,json=None,**kw):
     answer=genledger.call('/v1/chat/completions',json)
     return SimpleNamespace(json=lambda:answer,raise_for_status=lambda:None)
    requests.post=recorded
    try:
     tree=ast.parse(source.read_text());names=['QA_GENERATION_PROMPT_TEMPLATE_V4','MAX_RETRIES','RETRY_DELAY']
     scope={'os':os,'json':json,'time':time,'requests':requests,'tqdm':__import__('tqdm').tqdm,'API_KEY':'local-native','API_URL':'local','MODEL_ID':'qwen38'}
     native=p.functions(source,scope,names=['call_llm_api'],assignments=names)
     qa=native.call_llm_api(r['modification_text'],key)
     if not isinstance(qa,list) or not 1<=len(qa)<=3 or not all('question' in x and 'correct_answer' in x for x in qa):raise ValueError('Invalid generated QA retained')
     write(qfile,{'instruction':r['modification_text'],'qa_pairs':qa,'source_sha256':sha(source),'ledger':str(bank/key)})
    finally:requests.post=original
   qa=read(qfile)['qa_pairs']
  decisions=[]
  for item in qa:
   payload={'model':'qwen38','messages':[{'role':'user','content':[image_part(s['images'][t]),{'type':'text','text':QA_PROMPT.format(**item)}]}],'temperature':0,'max_tokens':16}
   answer=text_response(ledger.call('/v1/chat/completions',payload));v=answer.strip().lower()
   if v not in ['true','false']:raise ValueError('Unparseable Omni verdict retained: '+answer)
   decisions.append({'qa':item,'raw':answer,'value':v=='true'})
  rows.append({'turn':t,'QA':int(all(x['value'] for x in decisions)),'decisions':decisions})
 p.write(p.RUN/'results/omni/qa.json',{'rows':rows,'implementation':'project-completion-v1','prompt':QA_PROMPT})

def mice(c,p,s,ledger):
 import torch
 from PIL import Image
 from werkzeug.serving import make_server
 sys.modules['kernels']=None
 import transformers.utils.import_utils as imports
 imports._kernels_available=False
 lock=read(c['auxiliary_models'])['models']
 os.environ.update(DINOV3_PATH=lock['dinov3-l16']['path'],VLLM_MODEL_PATH='qwen38',VLLM_URL=p.PROXY+'/v1',GROUNDINGDINO_URL=c['grounding_url'],VLM_TEMPERATURE='0.6',EDIVAL_GA_VLM_URL=p.PROXY+'/v1',EDIVAL_GA_TEMPERATURE='0.6',EDIVAL_IF_NUM_VOTES='1',EDIVAL_GA_NUM_VOTES='1')
 service=p.module('native_mice_reward',p.SOURCES/'mice/rewards/reward_server/edival_reward_server.py')
 import requests
 from types import SimpleNamespace
 original_post=requests.post;detector_errors=[];detector_events=[]
 index=read(c['detector_replay_index']) if c.get('detector_replay_index') else {}
 def detector_post(url,*args,**kwargs):
  if not url.startswith(c['grounding_url'].rstrip('/')+'/detect'):return original_post(url,*args,**kwargs)
  payload=kwargs.get('json');key=hashlib.sha256(canonical(payload).encode()).hexdigest()
  try:
   if key in index:
    value=read(index[key]);response=SimpleNamespace(json=lambda:value,raise_for_status=lambda:None)
    detector_events.append({'identity':key,'replayed_from':index[key]})
   else:
    kwargs['timeout']=300;response=original_post(url,*args,**kwargs);response.raise_for_status();value=response.json();detector_events.append({'identity':key,'network_response':True})
   if not value.get('success'):raise RuntimeError('Detector returned unsuccessful response')
   return response
  except Exception as error:
   detector_errors.append({'identity':key,'error':str(error)});raise
 requests.post=detector_post
 server=make_server('127.0.0.1',0,service.app,threaded=True);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
 try:
  os.environ['EDIVAL_SERVER_URL']=f'http://127.0.0.1:{server.server_port}'
  client=p.module('native_mice_client',p.SOURCES/'mice/flow_grpo/edival_client.py');r=s['raw'];images=[Image.open(x).convert('RGB') for x in s['images']]
  metadata=[{k:r[k][t] for k in ['task_type','formatted_instruction','bg_consistency','unchanged_objects','all_objects']} for t in range(s['turn_count'])]
  out=p.RUN/'results/mice';out.mkdir(parents=True,exist_ok=True)
  if (out/'cc.json').exists():ccdata=read(out/'cc.json');cc,extra=ccdata['scores'],ccdata['details']
  else:
   cc,extra=client.edival_cc_score_client()([images[0]]*s['turn_count'],images[1:],metadata)
   if detector_errors:raise RuntimeError('Detector transport failure; native fallback is not a score')
   p.write(out/'cc.json',{'scores':cc,'details':extra})
  rows=[]
  for t in range(s['turn_count']):
   ifscore,ifextra=client.edival_if_score_client()([images[t]],[images[t+1]],[r['instruction'][t]],[metadata[t]])
   if detector_errors:raise RuntimeError('Detector transport failure; native fallback is not a score')
   ga,gaextra=client.edival_cu_score_client()([images[:t+2]],[r['instruction'][:t+1]],[r['formatted_instruction'][:t+1]])
   if any(str(v).startswith('fallback:') for values in [ifextra,gaextra] for value in values.values() for v in value):raise RuntimeError('Native MICE transport fallback retained as error')
   rows.append({'turn':t+1,'IF':ifscore[0],'CC':cc[t],'GA_CU':ga[0],'IF_details':ifextra,'GA_details':gaextra})
   p.write(out/'scores.json',{'rows':rows,'native_cc_details':extra})
 finally:
  p.write(p.RUN/'detector-transport.json',{'events':detector_events,'errors':detector_errors,'timeout':300})
  server.shutdown();thread.join();service.executor.shutdown(wait=True);requests.post=original_post

def worker(config,task,kind):
 c=read(config);dest=Path(c['run'])/'tasks'/task;p,s=setup_native(c,dest);ds=s['dataset']
 done=dest/(kind+'-completion.json')
 if completed_kind(dest,kind,ds):return
 lock=read(c['auxiliary_models']);write(dest/'auxiliary-models.json',lock)
 ledger=Ledger(dest/'requests'/kind,c['endpoint'])
 with ledger.proxy() as endpoint:
  p.PROXY=endpoint;p.UPSTREAM=c['endpoint'];os.environ.update(OPENAI_API_KEY='local-native',OPENAI_BASE_URL=endpoint+'/v1',NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1')
  if kind=='metrics':
   import quality_scoring_metrics as metrics
   metrics.MODEL_ROOT=Path(c['metric_models']);sys.argv=['quality_native_metrics','--dataset',ds];metrics.main()
  elif ds in ['lme','mse','weave']:
   # Infrastructure restart replays the saved native call stream before any new call.
   started=dest/'results'/ds/'started.json'
   if started.exists() and not (started.parent/'completion.json').exists():started.unlink()
   p.score(ds)
  elif ds=='i2ebench':i2e(p,s,ledger)
  elif ds=='omni':omni_qa(c,p,s,ledger)
  elif ds=='mice':mice(c,p,s,ledger)
 write(done,{'status':'completed','time':time.time(),'task':task,'kind':kind})

def kinds(task):
 ds=task['dataset']
 if ds in ['compbench','magicbrush']:return ['metrics']
 if ds=='omni':return ['vlm','metrics']
 if ds=='i2ebench':return ['metrics'] if 'StyleAlteration' in task['session'] else ['vlm']
 return ['vlm']

def status(c):
 root=Path(c['run']);m=read(root/'manifest.json');counts={};failed=[]
 for task in m['tasks']:
  completed=all(completed_kind(root/'tasks'/task['task'],k,task['dataset']) for k in kinds(task)) and infrastructure_valid(root/'tasks'/task['task'])
  key=task['group']+'/'+task['dataset'];row=counts.setdefault(key,{'completed_sessions':0,'expected_sessions':0,'completed_turns':0,'expected_turns':0})
  row['expected_sessions']+=1;row['expected_turns']+=task['turns']
  if completed:row['completed_sessions']+=1;row['completed_turns']+=task['turns']
  if not completed and ((root/'tasks'/task['task']/'error.json').exists() or not infrastructure_valid(root/'tasks'/task['task'])):failed.append(task['task'])
 return {'counts':counts,'pending_inputs':m['pending'],'failed':failed,'time':time.time()}

def run(config,kind,concurrency,shard,shards):
 c=read(config);root=Path(c['run']);m=read(root/'manifest.json')
 todo=[t for t in m['tasks'] if kind in kinds(t) and int(hashlib.sha256(t['session'].encode()).hexdigest(),16)%shards==shard and not completed_kind(root/'tasks'/t['task'],kind,t['dataset'])]
 if kind=='metrics':
  if c.get('admissions'):
   allowed=set(read(c['admissions'])['tasks']);todo=[t for t in m['tasks'] if t['task'] in allowed and kind in kinds(t) and not completed_kind(root/'tasks'/t['task'],kind,t['dataset'])]
  batches=[todo[i::concurrency] for i in range(concurrency)]
  def metric_batch(pair):
   number,items=pair
   if not items:return
   task_file=root/f'metrics-batch-{shard}-{number}.json';write(task_file,items)
   env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',CUDA_VISIBLE_DEVICES=c.get('metric_gpu_uuid',''),QUALITY_METRIC_MODELS=c['metric_models'],QUALITY_METRIC_DEVICE='cuda:0' if c.get('metric_gpu_uuid') else 'cpu')
   env['QUALITY_MAGICBRUSH_METADATA']=c.get('magicbrush_metadata','')
   env['PYTHONPATH']=str(Path(c['sources'])/'clip')+os.pathsep+env.get('PYTHONPATH','')
   with (root/f'metrics-batch-{shard}-{number}.log').open('a') as log:
    result=subprocess.run([c['metrics_python'],'-B','-u',str(Path(__file__).with_name('quality_scoring_metric_worker.py')),str(config),str(task_file)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   write(root/f'metrics-batch-{shard}-{number}-exit.json',{'exit_code':result.returncode,'time':time.time()})
  with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:list(pool.map(metric_batch,enumerate(batches)))
  write(root/f'queue-{kind}-{shard}-completion.json',status(c));return
 def one(t):
  folder=root/'tasks'/t['task'];write(folder/(kind+'-started.json'),{'time':time.time(),'task':t['task']});py=c.get('metrics_python',sys.executable) if kind=='metrics' else c.get('worker_python',sys.executable)
  env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
  if kind=='metrics' and c.get('metric_gpu_uuid'):
   env.update(CUDA_VISIBLE_DEVICES=c['metric_gpu_uuid'],QUALITY_METRIC_DEVICE='cuda:0',QUALITY_METRIC_MODELS=c['metric_models'])
  env['PYTHONPATH']=str(Path(c['sources'])/'clip')+os.pathsep+env.get('PYTHONPATH','')
  with (folder/(kind+'-worker.log')).open('a') as log:
   result=subprocess.run([py,'-B','-u',__file__,'worker','--config',str(config),'--task',t['task'],'--kind',kind],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
  if result.returncode:write(folder/'error.json',{'exit_code':result.returncode,'kind':kind,'time':time.time()})
  elif (folder/'error.json').exists(): (folder/'error.json').unlink()
  write(root/f'status-{kind}-{shard}.json',status(c))
 mice_tasks=[t for t in todo if t['dataset']=='mice'];other=[t for t in todo if t['dataset']!='mice']
 # Bounded submission lets ownership change without leaving a hidden queue of old tasks.
 with concurrent.futures.ThreadPoolExecutor(max_workers=max(24,concurrency)) as pool:
  active={};attempted=set()
  while True:
   admission=read(c['admissions']) if c.get('admissions') else None
   allowed=set(admission['tasks']) if admission else {t['task'] for t in todo}
   candidates=[t for t in read(root/'manifest.json')['tasks'] if t['task'] in allowed and kind in kinds(t) and t['task'] not in attempted and not completed_kind(root/'tasks'/t['task'],kind,t['dataset'])]
   candidates.sort(key=lambda t:(t['dataset']!='mice',t['group']!='baseline',t['task']))
   desired=int(admission.get('concurrency',concurrency)) if admission else concurrency
   mice_active=sum(t['dataset']=='mice' for t in active.values())
   for task in candidates:
    if len(active)>=desired:break
    if task['dataset']=='mice' and mice_active>=int(admission.get('mice_concurrency',2) if admission else 2):continue
    future=pool.submit(one,task);active[future]=task;attempted.add(task['task'])
    if task['dataset']=='mice':mice_active+=1
   write(root/f'admission-state-{kind}.json',{'version':admission['version'] if admission else 0,'active':[t['task'] for t in active.values()],'time':time.time()})
   if not active:break
   completed,_=concurrent.futures.wait(active,timeout=5,return_when=concurrent.futures.FIRST_COMPLETED)
   for future in completed:future.result();active.pop(future)
 write(root/f'queue-{kind}-{shard}-completion.json',status(c))

def benchmark(c):
 while True:
  try:
   with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(c['endpoint']+'/health',timeout=3):break
  except Exception:time.sleep(5)
 root=Path(c['run']);bank=Path(c['benchmark_bank']);records=[]
 for folder in sorted((bank/'requests').iterdir()):
  if not (folder/'response.json').exists():continue
  with gzip.open(folder/'request.json.gz','rt') as f:payload=json.load(f)
  receipt=read(folder/'receipt.json');records.append((receipt['endpoint'],payload))
 if not records:raise RuntimeError('No frozen benchmark requests')
 records=(records*48)[:48];write(root/'benchmark-bank.json',{'source':str(bank),'requests':[{ 'path':p,'sha256':hashlib.sha256(canonical(v).encode()).hexdigest()} for p,v in records]})
 results=[];levels=[8,12,16,24]
 while levels:
  n=levels.pop(0);out=root/'benchmark'/str(n);errors=[]
  resets={}
  for path in ['/reset_prefix_cache','/reset_mm_cache','/reset_encoder_cache']:
   try:
    request=urllib.request.Request(c['endpoint']+path,data=b'',method='POST')
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request,timeout=10) as response:resets[path]=response.status
   except Exception as e:resets[path]=str(e)
  write(out/'cache-resets.json',resets);start=time.monotonic()
  def one(i):
   path,payload=records[i];ts=time.monotonic()
   try:r=Ledger(out/str(i),c['endpoint']).call(path,payload);return {'latency':time.monotonic()-ts,'tokens':r.get('usage',{}).get('completion_tokens',r.get('usage',{}).get('output_tokens',0))}
   except Exception as e:return {'error':str(e),'latency':time.monotonic()-ts}
  with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:rows=list(pool.map(one,range(48)))
  elapsed=time.monotonic()-start;failed=[r for r in rows if 'error' in r]
  record={'concurrency':n,'seconds':elapsed,'completed':48-len(failed),'requests_per_minute':(48-len(failed))*60/elapsed,'tokens_per_second':sum(r.get('tokens',0) for r in rows)/elapsed,'failures':failed,'latencies':rows}
  write(out/'summary.json',record);results.append(record)
  if failed:
   if n==8:levels=[4,2,1]
   else:break
  elif n<8:break
 good=[x for x in results if not x['failures']]
 if not good:raise RuntimeError('No stable concurrency')
 best=max(x['requests_per_minute'] for x in good);selected=min(x['concurrency'] for x in good if x['requests_per_minute']>=best*.95)
 write(root/'benchmark.json',{'results':results,'selected_concurrency':selected});return selected

def aggregate(c,validate=False):
 root=Path(c['run']);report=status(c);scores={}
 for task in read(root/'manifest.json')['tasks']:
  folder=root/'tasks'/task['task'];values={}
  for p in (folder/'results'/task['dataset']).glob('*.json*'):
   if p.suffix=='.json':values[p.name]=read(p)
   elif p.suffix=='.jsonl':values[p.name]=read_json_records(p)
  repair=get_repair_score(folder)
  if repair is not None:values['scores.json']=read(repair);values['repair-valid.json']=read(folder/'repair-valid.json')
  if task['dataset']=='omni':
   qa=get_qa_score(folder)
   if qa is not None:values['qa.json']=read(qa)
  scores[task['task']]=values
 from quality_scoring_summary import summarize
 summarize(c)
 write(root/'results-index.json',scores);write(root/'validation.json' if validate else root/'aggregate-status.json',dict(report,status='passed' if not report['pending_inputs'] and not report['failed'] and all(x['completed_sessions']==x['expected_sessions'] for x in report['counts'].values()) else 'incomplete'))
 return report

def main():
 a=argparse.ArgumentParser();a.add_argument('command',choices=['prepare','benchmark','run','worker','status','aggregate','validate']);a.add_argument('--config',type=Path,required=True);a.add_argument('--kind',choices=['vlm','metrics'],default='vlm');a.add_argument('--concurrency',type=int,default=8);a.add_argument('--shard',type=int,default=0);a.add_argument('--shards',type=int,default=1);a.add_argument('--task');a.add_argument('--resume',action='store_true');args=a.parse_args();c=read(args.config)
 if args.command=='prepare':print(prepare(args.config))
 elif args.command=='worker':worker(args.config,args.task,args.kind)
 elif args.command=='benchmark':print(benchmark(c))
 elif args.command=='run':run(args.config,args.kind,args.concurrency,args.shard,args.shards)
 elif args.command=='status':print(json.dumps(status(c),ensure_ascii=False,indent=2))
 else:print(json.dumps(aggregate(c,args.command=='validate'),ensure_ascii=False))
if __name__=='__main__':main()
