#!/usr/bin/env python3
"""Flash diagnostic judge pilot; explicitly not an official benchmark evaluator."""
import argparse,base64,collections,hashlib,http.server,json,mimetypes,pathlib,re,statistics,time,urllib.parse,urllib.request
ROOT=pathlib.Path('/home/chs')
BASE=ROOT/'outputs/quality_baseline_20261029_v1/hosts/a800_0/gpu0/results'
RUN=ROOT/'outputs/quality_judge_pilot_20261029_v1'
VERSION='quality-judge-diagnostic-v1'
MODELS={'qwen38':'Qwen3.8-Flash-Next-FP8'}
PROMPT='''You evaluate a multi-turn image editing trajectory. Images and instructions are in chronological order. The LAST image is the candidate output to assess. Judge visible evidence; never assume earlier edits succeeded. Earlier instructions can be superseded by later instructions. Image #1 is the initial source, and Image #(t+1) is the output of turn t. Do not penalize an explicitly requested style or background change as corruption.
Return ONLY one JSON object. Use integer scores from 0 to 10 (0 complete failure, 5 partial success with substantial errors, 10 fully correct).
Keys: instruction_following (current edit fulfillment), preservation (content that the current edit should leave unchanged, compared with the preceding actual image), visual_quality (unintended artifacts, deformation, incoherence, not aesthetic style preference), history_consistency (still-applicable accumulated instructions and explicit references), reasons (object with one concise Chinese explanation for each score), uncertain (boolean), evidence (a concise Chinese description of visible successes and failures).
This is a shared diagnostic rubric, not any dataset's official benchmark metric. Do not average the four dimensions.''' 
DIMS=['instruction_following','preservation','visual_quality','history_consistency']
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def prepare():
 if (RUN/'manifest.json').exists():raise FileExistsError('Frozen pilot already exists')
 data=read(ROOT/'dataset/优质评测样本/dataset.json');items=[];selected=[]
 for ds in sorted(data['counts']):
  pool=[s for s in data['samples'] if s['dataset']==ds]
  longest=min(pool,key=lambda s:(-len(s['instructions']),s['session_id']))
  other=min((s for s in pool if s!=longest),key=lambda s:hashlib.sha256(s['session_id'].encode()).hexdigest())
  for s in [longest,other]:
   selected.append(s['session_id']);folder=BASE/s['session_id'];imgs=[folder/'turn_0_input.png'];hashes=[sha(imgs[0])]
   for t,ins in enumerate(s['instructions'],1):
    p=folder/f'turn_{t}.png';meta=read(folder/f'turn_{t}.json');assert meta['instruction']==ins
    imgs.append(p);hashes.append(sha(p))
    items.append({'id':s['session_id']+f'/turn_{t}','dataset':ds,'session_id':s['session_id'],'turn':t,'instruction':ins,'instructions':s['instructions'][:t],'images':[str(x) for x in imgs],'sha256':list(hashes),'category':s['annotation'].get('category'),'protocol':VERSION})
 m={'version':VERSION,'scope':'诊断评分试验；非官方八数据集分数','selection':'Each dataset: longest session (ID tie break), then smallest SHA256(session_id) from remaining sessions; frozen before judging','selected_sessions':selected,'session_count':len(selected),'turn_count':len(items),'prompt':PROMPT,'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),'sampling':{'temperature':0,'seed':42,'max_tokens':2048,'enable_thinking':False},'source_dataset_sha256':sha(ROOT/'dataset/优质评测样本/dataset.json'),'items':items}
 write(RUN/'manifest.json',m);print(json.dumps({'sessions':len(selected),'turns':len(items)}))
def parsed(content):
 s=content.strip();s=re.sub(r'^```(?:json)?\s*|\s*```$','',s)
 x=json.loads(s)
 if any(type(x.get(k)) is not int or not 0<=x[k]<=10 for k in DIMS):raise ValueError('Invalid score type/range')
 if not isinstance(x.get('reasons'),dict) or any(not isinstance(x['reasons'].get(k),str) or not x['reasons'][k] for k in DIMS):raise ValueError('Missing reasons')
 if type(x.get('uncertain')) is not bool or not isinstance(x.get('evidence'),str):raise ValueError('Missing uncertainty/evidence')
 return x
def score(model,endpoint):
 if model not in MODELS:raise ValueError('Inactive judge model: '+model)
 m=read(RUN/'manifest.json');out=RUN/model;out.mkdir(exist_ok=True)
 for item in m['items']:
  path=out/(item['id'].replace('/','__')+'.json')
  if path.exists():
   old=read(path);assert old['input_sha256']==item['sha256'] and old['prompt_sha256']==m['prompt_sha256']
   if old['status']=='transport_error':raise RuntimeError('Prior ambiguous transport failure requires review: '+str(path))
   continue
  content=[{'type':'text','text':PROMPT}]
  for j,p in enumerate(item['images']):
   p=pathlib.Path(p);assert sha(p)==item['sha256'][j]
   if j:content.append({'type':'text','text':f'Instruction {j}: '+item['instructions'][j-1]})
   content.extend([{'type':'text','text':f'Image #{j+1}'+(' (candidate output)' if j==item['turn'] else '')},{'type':'image_url','image_url':{'url':'data:'+mimetypes.guess_type(p.name)[0]+';base64,'+base64.b64encode(p.read_bytes()).decode()}}])
  body={'model':model,'messages':[{'role':'user','content':content}],**{k:v for k,v in m['sampling'].items() if k!='enable_thinking'},'chat_template_kwargs':{'enable_thinking':False}}
  # Persist the full text/config and image hashes; no duplicate base64 data on disk.
  request={'item_id':item['id'],'model':model,'input_sha256':item['sha256'],'prompt_sha256':m['prompt_sha256'],'request_sha256':hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest(),'settings':m['sampling'],'images':item['images'],'instructions':item['instructions']}
  write(out/(path.stem+'.request.json'),request);started=time.time();result=dict(request,status='requesting',started_unix=started)
  # A request marker prevents an ambiguous interruption from silently resampling.
  marker=out/(path.stem+'.inflight.json')
  if marker.exists():raise RuntimeError('Unresolved prior request; inspect first-answer evidence: '+str(marker))
  write(marker,result)
  try:
   req=urllib.request.Request(endpoint+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
   op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
   with op.open(req,timeout=1800) as r:raw=json.load(r)
   result.update(raw=raw,seconds=time.time()-started,status='answered');choice=raw['choices'][0];result['finish_reason']=choice.get('finish_reason')
   write(path,result)  # raw first answer is durable before parsing
   try:
    if result['finish_reason']!='stop':raise ValueError('Non-stop finish reason')
    result['scores']=parsed(choice['message'].get('content') or '');result['status']='valid'
   except Exception as e:result['status']='pending_review';result['parse_error']=str(e)
  except Exception as e:
   result.update(status='transport_error',error=repr(e),seconds=time.time()-started);write(path,result);raise
  write(path,result);marker.unlink();print(json.dumps({'id':item['id'],'model':model,'status':result['status'],'seconds':result['seconds']},ensure_ascii=False),flush=True)
 write(out/'completion.json',{'state':'completed','model':model,'turns':len(m['items']),'completed_unix':time.time()})
def snapshot():
 m=read(RUN/'manifest.json') if (RUN/'manifest.json').exists() else {'items':[],'scope':'准备中，尚无评分结果'}
 records={};summaries={};downloads={}
 for alias,name in MODELS.items():
  rows={}
  for p in (RUN/alias).glob('*.json'):
   if p.name.endswith(('.request.json','.inflight.json')) or p.name=='completion.json':continue
   x=read(p);rows[x['item_id']]=x
  records[alias]=rows;valid=[r for r in rows.values() if r['status']=='valid']
  summaries[alias]={'answered':len(rows),'valid':len(valid),'pending':sum(x['status']=='pending_review' for x in rows.values()),'means':{d:round(statistics.mean(x['scores'][d] for x in valid),3) if valid else None for d in DIMS},'seconds':sum(x.get('seconds',0) for x in rows.values())}
  man=ROOT/'download_jobs'/f'{name}.manifest.json';expected=sum(f.get('size',0) for f in read(man)['files']) if man.exists() else 0
  modeldir=ROOT/'models'/name;actual=sum(p.stat().st_size for p in modeldir.rglob('*') if p.is_file()) if modeldir.exists() else 0
  downloads[alias]={'bytes':actual,'expected':expected,'verified':(modeldir/'download-receipt.json').exists()}
 m.update(records=records,summaries=summaries,downloads=downloads,dimensions=DIMS,active_models=list(MODELS))
 if (RUN/'model-scope.json').exists():m['model_scope']=read(RUN/'model-scope.json')
 if (RUN/'stage.json').exists():m['stage']=read(RUN/'stage.json')
 return m
def serve(port,web):
 class Handler(http.server.BaseHTTPRequestHandler):
  def do_GET(self):
   try:
    u=urllib.parse.urlparse(self.path)
    if u.path=='/api/data':b=json.dumps(snapshot(),ensure_ascii=False).encode();ct='application/json'
    elif u.path=='/image':
     q=urllib.parse.parse_qs(u.query);idx=int(q['item'][0]);j=int(q['image'][0]);m=read(RUN/'manifest.json');p=pathlib.Path(m['items'][idx]['images'][j]).resolve();assert p.is_relative_to(BASE.resolve());b=p.read_bytes();ct=mimetypes.guess_type(p.name)[0]
    elif u.path=='/':b=web.read_bytes();ct='text/html; charset=utf-8'
    else:self.send_error(404);return
    self.send_response(200);self.send_header('Content-Type',ct);self.send_header('Content-Length',len(b));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(b)
   except Exception as e:self.send_error(400,str(e))
  def log_message(self,*a):pass
 http.server.ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()
def main():
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True);sub.add_parser('prepare');s=sub.add_parser('score');s.add_argument('--model',required=True,choices=list(MODELS));s.add_argument('--endpoint',default='http://127.0.0.1:38381');s=sub.add_parser('serve');s.add_argument('--port',type=int,default=8838);s.add_argument('--web',type=pathlib.Path,default=ROOT/'Lance-MultiTurn-Editing/web/quality-judge-pilot.html');sub.add_parser('summary');a=p.parse_args()
 if a.cmd=='prepare':prepare()
 elif a.cmd=='score':score(a.model,a.endpoint)
 elif a.cmd=='serve':serve(a.port,a.web)
 else:
  x=snapshot();write(RUN/'summary.json',{k:v for k,v in x.items() if k not in ['items','records']});print(json.dumps(x['summaries'],ensure_ascii=False))
if __name__=='__main__':main()
