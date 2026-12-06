#!/usr/bin/env python3
"""Drain the owned VLM controller naturally, then resume its task admissions at 24."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path

def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2));t.replace(p)
def owned_controllers(config):
 found=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:args=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
  if any(x.endswith('/quality_scoring.py') for x in args) and 'run' in args and '--kind' in args and args[args.index('--kind')+1]=='vlm' and '--config' in args and Path(args[args.index('--config')+1]).resolve()==config.resolve():found.append(int(p.name))
 return found

def main():
 a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);a.add_argument('--runtime',type=Path,required=True);a.add_argument('--target',type=int,default=24);args=a.parse_args();c=read(args.config);root=Path(c['run']);admissions=Path(c['admissions']);event=root/'concurrency-transition-r2.json'
 if event.exists():raise RuntimeError('Existing transition must be resumed explicitly, not overwritten')
 original=read(admissions);old=owned_controllers(args.config)
 if len(old)!=1:raise RuntimeError(f'Expected exactly one owned VLM controller, found {old}')
 state={'state':'draining','time':time.time(),'old_controller_pids':old,'original_admissions':original,'target':args.target,'runtime':str(args.runtime),'model_service_retained':True,'signals_sent':[]};write(event,state)
 write(admissions,dict(original,version=original['version']+1,tasks=[],concurrency=0,policy='natural VLM drain for concurrency increase; active tasks continue'))
 while set(old)&set(owned_controllers(args.config)):
  status=root/'admission-state-vlm.json'
  if status.exists():write(root/'concurrency-drain-progress.json',{'time':time.time(),'active':read(status).get('active',[])})
  time.sleep(5)
 if owned_controllers(args.config):raise RuntimeError('Another controller appeared during drain; no duplicate launched')
 restored=dict(original,version=original['version']+2,concurrency=args.target);write(admissions,restored)
 state.update(state='running_r2',resumed=time.time());write(event,state)
 env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
 env['LD_LIBRARY_PATH']='/home/chs/tools/cuda-compat/compat:/home/chs/envs/quality-judge/lib:'+env.get('LD_LIBRARY_PATH','')
 env['PYTHONPATH']=str(Path(c['sources'])/'clip')+':'+env.get('PYTHONPATH','')
 command=[c['worker_python'],'-B','-u',str(args.runtime/'scripts/quality_scoring.py'),'run','--config',str(args.config),'--kind','vlm','--concurrency',str(args.target),'--resume']
 with (root/'formal-vlm-r2.log').open('a') as log:
  process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT);state['new_controller_pid']=process.pid;state['command']=command;write(event,state);code=process.wait()
 state.update(state='r2_queue_exited',exit_code=code,completed=time.time());write(event,state)
 raise SystemExit(code)
if __name__=='__main__':main()
