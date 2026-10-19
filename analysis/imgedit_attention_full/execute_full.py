"""Sequential continuation after GPU collection; final prose remains reviewed separately."""
import os,subprocess,time
from pathlib import Path
from run import *
def main():
 collect=PROJECT/'outputs/attention_recollection/imgedit_semantic_20261012_v1';py='/home/chs/conda/envs/lance/bin/python';here=Path(__file__).parent;stage0=here.parent/'imgedit_attention_stage0';font='/home/chs/tools/fonts/NotoSansCJKsc-Regular.otf';report=PROJECT/'outputs/attention_reports'/TASK
 state=FULL/'execution_status.json';env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 atomic_json(state,dict(status='waiting_for_collection',at=now()))
 while True:
  for i in [0,1]:
   if (collect/f'full_gpu{i}/failure.json').exists():raise RuntimeError('Collection failed')
  paths=[collect/f'dispatch/full_gpu{i}.json' for i in [0,1]]
  if all(p.exists() and json.loads(p.read_text())['status']=='passed' for p in paths):break
  time.sleep(10)
 commands=[('accept_recollection',[str(stage0/'accept_recollection.py'),'--host','a800_0']),('derive_shard',[str(stage0/'derive.py'),'--host','a800_0','--workers','2']),('merge_base',['merge_base.py']),('aggregate',['aggregate.py']),('review_windows',['review_windows.py','--host','a800_0']),('finish_review',['finish_review.py']),('validate_science',['validate_science.py']),('plot_base',['plot_base.py','--input',str(BASE),'--output',str(report/'base'),'--font',font]),('plot_semantic',['plot_semantic.py','--input',str(BASE),'--output',str(report/'base'),'--font',font]),('plot_extended',['plot_extended.py','--font',font]),('plot_objects',['plot_objects.py']),('plot_allocation',['plot_allocation.py'])]
 start=os.environ.get('IMGEDIT_START_STAGE')
 if start:commands=commands[[n for n,a in commands].index(start):]
 for name,args in commands:
  atomic_json(state,dict(status='running',stage=name,at=now()));print('START',name,flush=True)
  subprocess.run([('/home/chs/conda/envs/edival-attention-figures/bin/python' if name.startswith('plot_') else py),'-B']+args,cwd=here,env=env,check=True)
  print('PASS',name,flush=True)
 atomic_json(state,dict(status='statistics_and_figures_ready',at=now(),report_review_pending=True))
if __name__=='__main__':
 try:main()
 except BaseException as e:atomic_json(FULL/'execution_failure.json',dict(status='failed',error=repr(e),at=now()));raise
