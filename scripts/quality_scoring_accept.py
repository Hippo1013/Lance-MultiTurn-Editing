#!/usr/bin/env python3
"""Read-only effective score and native denominator acceptance after aggregation."""
import argparse,collections,json,math,time
from pathlib import Path
from quality_scoring import get_qa_score,get_repair_score,read,read_json_records,sha,status,write

def accept(c):
 root=Path(c['run']);manifest=read(root/'manifest.json');report=status(c);failures=[];coverage=collections.defaultdict(lambda:collections.Counter())
 if len(manifest['tasks'])!=639 or manifest['pending']:failures.append('Manifest coverage is not 639 complete inputs')
 for task in manifest['tasks']:
  folder=root/'tasks'/task['task'];ds=task['dataset'];row=coverage[task['group']+'/'+ds];row['sessions']+=1;row['input_turns']+=task['turns']
  try:
   if sha(folder/'manifest.json')!=read(folder/'manifest-identity.json')['sha256']:raise ValueError('manifest identity differs')
   if ds=='weave':
    records=read_json_records(folder/'results/weave/metrics.jsonl');records=[records] if isinstance(records,dict) else records
    turns=[v for record in records for k,v in record.items() if k.startswith('turn ')]
    if len(turns)!=task['turns']:raise ValueError('WEAVE round count differs')
    for values in turns:
     if set(values)!=set(['key_point','visual_consistency','image_quality']):raise ValueError('WEAVE dimensions differ')
     for v in values.values():assert isinstance(v['score'],(int,float)) and math.isfinite(v['score'])
    row['scored_rows']+=len(turns)
   else:
    path=get_repair_score(folder) or folder/'results'/ds/'scores.json';score=read(path)
    if ds=='lme':
     native=read(folder/'native/lme/judge/results.json')
     for key in ['success_rate','collapse_rate']:
      if set(native['report'][key])!={f'turn{i}' for i in range(1,11)}:raise ValueError('LME report round coverage differs')
     row['scored_rows']+=task['turns']
    elif ds=='mse':
     values=score['native_results'];assert len(values)==1
     rounds=values[0][1];rounds={k:v for k,v in rounds.items() if k.startswith('turn')}
     n=len(rounds)
     if set(rounds)!={f'turn{i}' for i in range(1,n+1)}:raise ValueError('MSE has nonprefix results')
     if n<task['turns'] and rounds[f'turn{n}']['all']!=0:raise ValueError('MSE stop is not a native failure')
     row['scored_rows']+=n;row['native_skipped_suffix_turns']+=task['turns']-n
    else:
     rows=score['rows'];expected=1 if ds=='magicbrush' else task['turns']
     if len(rows)!=expected:raise ValueError('Metric row coverage differs')
     for values in rows:
      for key,v in values.items():
       if isinstance(v,(int,float)) and not math.isfinite(v):raise ValueError('Nonfinite score')
     row['scored_rows']+=len(rows)
     if ds=='magicbrush':row['native_last_turn_only_earlier_turns']+=task['turns']-1
     if ds=='omni':
      qa=read(get_qa_score(folder))['rows']
      if {r['turn'] for r in qa}!=set(range(1,task['turns']+1)) or len(qa)!=task['turns']:raise ValueError('Omni QA round coverage differs')
      for item in qa:
       assert item['QA']==int(all(d['value'] for d in item['decisions']))
       assert item['decisions'] and all(d['raw'].strip().lower() in ['true','false'] and d['value']==(d['raw'].strip().lower()=='true') for d in item['decisions'])
      row['qa_rows']+=len(qa)
  except Exception as e:failures.append({'task':task['task'],'error':type(e).__name__+': '+str(e)})
 if report['failed'] or any(x['completed_sessions']!=x['expected_sessions'] for x in report['counts'].values()):failures.append({'incomplete_tasks':report['failed']})
 for group in ['baseline','alpha5','alpha10']:
  if sum(v['input_turns'] for k,v in coverage.items() if k.startswith(group+'/'))!=874:failures.append(group+' input turn count differs')
 outputs=['manifest.json','native-summary.json','paired-comparisons.json','results-index.json','validation.json']
 result={'status':'passed' if not failures else 'failed','time':time.time(),'effective_sessions':sum(x['completed_sessions'] for x in report['counts'].values()),'expected_sessions':639,'coverage':dict(coverage),'failures':failures,'output_sha256':{name:sha(root/name) for name in outputs},'qa_bank_identity_sha256':sha(root/'qa-bank/identity.json'),'acceptance_entry_sha256':sha(__file__),'raw_answers_and_generated_images_remain_on_owning_servers':True}
 write(root/'completion-acceptance.json',result);return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args();result=accept(read(a.config));print(json.dumps(result,ensure_ascii=False,indent=2));raise SystemExit(0 if result['status']=='passed' else 1)
