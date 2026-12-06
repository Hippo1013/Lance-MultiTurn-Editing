#!/usr/bin/env python3
"""Disjoint VLM handoff: retain old in-flight sessions while filling spare concurrency."""
import argparse,json,os,signal,subprocess,time
from pathlib import Path

def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2));tmp.replace(p)
def argv(pid):
 try:return [x.decode() for x in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if x]
 except (FileNotFoundError,PermissionError,ProcessLookupError):return []
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True);a=p.parse_args();c=read(a.config);root=Path(c['run']);previous=root/'concurrency-transition-r2.json';old=read(previous)
 if old['state']!='draining' or old.get('new_controller_pid'):raise RuntimeError('Old transition already launched; do not duplicate')
 old_pids=old['old_controller_pids'];active=read(root/'admission-state-vlm.json')['active']
 # Only stop the CPU waiting helper; no inference controller, worker, or model is signalled.
 stopped=[]
 for proc in Path('/proc').iterdir():
  if proc.name.isdigit() and any(x.endswith('/quality_scoring_a100_lifecycle.py') for x in argv(proc.name)):
   os.kill(int(proc.name),signal.SIGTERM);stopped.append(int(proc.name))
 old.update(state='superseded_by_disjoint_overlap',superseded=time.time(),waiting_helper_pids_terminated=stopped);write(previous,old)
 tasks=read(root/'metric-admissions.json')['tasks'];remaining=[x for x in tasks if x not in set(active)]
 admissions=root/'admissions-vlm-r2.json';write(admissions,{'version':1,'tasks':remaining,'concurrency':12,'policy':'disjoint overlap while previous controller drains','excluded_old_active':active})
 config=root/'config-vlm-r2.json';c['admissions']=str(admissions);write(config,c)
 state={'state':'overlap_12_plus_old','time':time.time(),'old_controller_pids':old_pids,'excluded_old_active':active,'new_admissions':str(admissions),'new_config':str(config),'runtime':str(a.runtime),'signals_to_inference_processes':[],'stopped_waiting_helper_pids':stopped};event=root/'vlm-overlap-transition.json';write(event,state)
 env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost');env['LD_LIBRARY_PATH']='/home/chs/tools/cuda-compat/compat:/home/chs/envs/quality-judge/lib:'+env.get('LD_LIBRARY_PATH','');env['PYTHONPATH']=str(Path(c['sources'])/'clip')+':'+env.get('PYTHONPATH','')
 command=[c['worker_python'],'-B','-u',str(a.runtime/'scripts/quality_scoring.py'),'run','--config',str(config),'--kind','vlm','--concurrency','24','--resume']
 with (root/'formal-vlm-r2.log').open('a') as log:
  process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT);state['new_controller_pid']=process.pid;write(event,state);write(root/'active-config.json',{'config':str(config),'admissions':str(admissions),'controller_pid':process.pid,'runtime':str(a.runtime),'kind':'vlm','transition':str(event)})
  while any(any(x.endswith('/quality_scoring.py') for x in argv(pid)) for pid in old_pids):
   if process.poll() is not None:raise RuntimeError('New controller exited before old handoff finished')
   time.sleep(5)
  final=read(admissions);final.update(version=final['version']+1,tasks=tasks,concurrency=24,policy='full 24 after natural completion of old in-flight sessions');write(admissions,final);state.update(state='running_24',old_drained=time.time());write(event,state)
  code=process.wait();state.update(state='queue_exited',exit_code=code,completed=time.time());write(event,state)
 raise SystemExit(code)
if __name__=='__main__':main()
