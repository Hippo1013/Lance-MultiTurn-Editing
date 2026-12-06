"""Native dataset aggregation and explicitly paired session comparisons."""
import ast,collections,importlib.util,json,math,statistics,sys
from pathlib import Path
from types import ModuleType,SimpleNamespace
from quality_scoring import read,write,SOURCES,get_repair_score,get_qa_score,infrastructure_valid

def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def row_summary(ds,rows):
 if not rows:return {}
 keys=set.intersection(*[{k for k,v in r.items() if isinstance(v,(float,int)) and not isinstance(v,bool) and k!='turn' and not k.startswith('_')} for r in rows])
 result={k:statistics.mean(r[k] for r in rows) for k in keys}
 if ds=='omni':
  for key,weight in [('BG_LPIPS','_BG_Weight'),('BG_CLIP_I','_BG_Weight'),('FG_LPIPS','_FG_Weight')]:
   if key not in result or not all(weight in r for r in rows):continue
   denominator=sum(r[weight] for r in rows)
   if denominator:result[key]=sum(r[key]*r[weight] for r in rows)/denominator
  if all(k in result for k in ['LPIPS','FG_LPIPS','BG_LPIPS','CLIP_I','FG_CLIP_I','BG_CLIP_I','QA','SSIM']):
   result['Overall']=(1-(result['LPIPS']+result['FG_LPIPS']+result['BG_LPIPS'])/3+(result['CLIP_I']+result['FG_CLIP_I']+result['BG_CLIP_I'])/3+result['QA']+result['SSIM'])/4
 return result

def summarize(c):
 root=Path(c['run']);source=Path(c['sources']);manifest=read(root/'manifest.json');collected=collections.defaultdict(list);vectors={}
 for task in manifest['tasks']:
  folder=root/'tasks'/task['task'];ds=task['dataset'];group=task['group'];p=folder/'results'/ds/'scores.json'
  if not infrastructure_valid(folder):continue
  repair=get_repair_score(folder)
  if repair is not None:p=repair
  if not p.exists():continue
  score=read(p);rows=score.get('rows',[]);vector={}
  if ds=='omni':
   collected[(group,ds,'fidelity')].extend(rows)
   qa=get_qa_score(folder)
   if qa is not None:
    qa_rows=read(qa)['rows'];collected[(group,ds,'qa')].extend(qa_rows)
    mapping={r['turn']:r['QA'] for r in qa_rows};vector=row_summary(ds,[dict(r,QA=mapping[r['turn']]) for r in rows])
   else:vector=row_summary(ds,rows)
   vectors[task['task']]=vector
   continue
  if ds=='i2ebench':
   native=read(folder/'manifest.json')['sessions'][0];category=native['raw'][0]['location']['file'].split('/')[1]
   collected[(group,ds,category)].extend(rows);vector={category+'/'+k:v for k,v in row_summary(ds,rows).items()}
  elif ds=='lme':
   native=read(folder/'native/lme/judge/results.json');collected[(group,ds,'native')].append(native)
   for metric,values in native['report'].items():
    if isinstance(values,dict):vector.update({metric+'/'+str(k):v for k,v in values.items() if isinstance(v,(int,float))})
  elif ds=='mse':
   res=score['native_results'][0][1];collected[(group,ds,'native')].append((read(folder/'manifest.json')['sessions'][0]['raw']['record'],res))
   for t in range(1,6):
    r=res.get(f'turn{t}',{});pf=r.get('prompt_following',0);cons=r.get('consistency',0)
    vector.update({f'turn{t}/success_rate':r.get('all',0),f'turn{t}/prompt_following':pf,f'turn{t}/consistency':cons,f'turn{t}/overall':math.sqrt(pf*cons)})
  elif ds=='weave':pass
  else:collected[(group,ds,'rows')].extend(rows)
  if not vector:vector=row_summary(ds,rows)
  vectors[task['task']]=vector
 # WEAVE writes metrics.jsonl rather than scores.json.
 for task in manifest['tasks']:
  if task['dataset']!='weave':continue
  p=root/'tasks'/task['task']/'results/weave/metrics.jsonl'
  if not p.exists():continue
  rows=[json.loads(x) for x in p.read_text().splitlines()];collected[(task['group'],'weave','native')].extend(rows)
  values=collections.defaultdict(list)
  for row in rows:
   for key,value in row.items():
    if key.startswith('turn ') and isinstance(value,dict):
     for category,v in value.items():
      if isinstance(v,dict) and isinstance(v.get('score'),(int,float)):values[category].append(v['score']/10)
  vectors[task['task']]={k:statistics.mean(v) for k,v in values.items()}
 summaries={}
 for (group,ds,kind),rows in collected.items():
  target=root/'summary'/group/ds;target.mkdir(parents=True,exist_ok=True)
  if ds=='lme':
   native=module('summary_lme_judge',source/'lme/mtopsd/judge.py');pass1={k:v for row in rows for k,v in row['pass1'].items()};pass2={k:{int(t):v for t,v in values.items()} for row in rows for k,values in row['pass2'].items()}
   result=native.lme_report(pass1,pass2,10,len(rows))
  elif ds=='mse':
   tree=ast.parse((source/'mse/evaluation/compute_score.py').read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
   def assigned(n,name):return isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)
   start=next(i for i,n in enumerate(main.body) if assigned(n,'n_turn'));end=next(i for i in range(start,len(main.body)) if assigned(main.body[i],'res_str'));rs=next(i for i,n in enumerate(main.body) if assigned(n,'rows'))
   body=ast.Module(body=main.body[start:end]+main.body[rs:rs+2],type_ignores=[]);ast.fix_missing_locations(body);scope={'all_prompts':[r for r,v in rows],'all_res':[v for r,v in rows],'math':math};exec(compile(body,str(source/'mse/evaluation/compute_score.py'),'exec'),scope)
   result={'columns':['turn','success_rate','prompt_following','consistency','overall'],'rows':scope['rows'],'valid_turns':scope['valid_turns'],'denominator_sessions':len(rows)}
  elif ds=='weave':
   config=ModuleType('config');config.WEAVE_DOMAIN={'Science':['optics','geography','astronomy','chemistry','physics','biology'],'Creation':['edit','recall','fusion','story'],'Logic':['spatial','mathematics'],'Game':['chess_game','visual_jigsaw','minecraft','maze']};sys.modules['config']=config
   p=target/'metrics.jsonl';p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));native=module('summary_weave',source/'weave/eval/summarize.py');native.analyze_data(SimpleNamespace(metrics_file=str(p)));result={'native_result_file':str(target/'result.jsonl')}
  else:result={'metrics':row_summary(ds,rows),'evaluated_rows':len(rows)}
  summaries[group+'/'+ds+'/'+kind]=result;write(target/(kind+'.json'),result)
 # A missing boolean verdict never drops its valid fidelity measurements.
 for group in ['baseline','alpha5','alpha10']:
  fidelity=summaries.get(group+'/omni/fidelity');qa=summaries.get(group+'/omni/qa')
  if fidelity:
   expected=sum(t['turns'] for t in manifest['tasks'] if t['group']==group and t['dataset']=='omni')
   observed=qa['evaluated_rows'] if qa else 0
   result={'fidelity':fidelity,'qa':qa,'expected_qa_rounds':expected,'observed_qa_rounds':observed,'status':'complete' if observed==expected else 'incomplete',
    'qa_implementation':'project QA completion; original valid first answers reused, authorized True/False choice constraint for unresolved questions only',
    'background_clip_note':'Official implementation discards the alpha mask before CLIP preprocessing; native algorithm retained.'}
   if observed==expected and fidelity['evaluated_rows']==expected:
    m=fidelity['metrics'];result['Overall']=(1-(m['LPIPS']+m['FG_LPIPS']+m['BG_LPIPS'])/3+(m['CLIP_I']+m['FG_CLIP_I']+m['BG_CLIP_I'])/3+qa['metrics']['QA']+m['SSIM'])/4
   summaries[group+'/omni/coverage']=result
 paired={}
 for group in ['alpha5','alpha10']:
  per_metric=collections.defaultdict(list);details=[]
  for task in manifest['tasks']:
   if task['group']!=group:continue
   baseline=vectors.get('baseline/'+task['session']);condition=vectors.get(task['task'])
   if baseline is None or condition is None:continue
   diff={k:condition[k]-baseline[k] for k in condition.keys()&baseline.keys()};details.append({'session':task['session'],'differences':diff})
   for k,v in diff.items():per_metric[task['dataset']+'/'+k].append(v)
  paired[group]={'metrics':{k:{'mean_difference':statistics.mean(v),'paired_sessions':len(v)} for k,v in per_metric.items()},'sessions':details}
 write(root/'native-summary.json',summaries);write(root/'paired-comparisons.json',paired);return summaries
