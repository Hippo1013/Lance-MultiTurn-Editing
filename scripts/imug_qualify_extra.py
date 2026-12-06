#!/usr/bin/env python3
"""Complete rare bucket, opposite-GPU policy, and actual tail qualifications."""
import argparse,concurrent.futures,time,traceback
from pathlib import Path
from lance_mice.imug_data import read,write,sha

def run(a,gpu):
 root=a.root;work=root/'workers'/f'gpu{gpu}';group='A' if gpu==0 else 'B';opposite='B' if group=='A' else 'A'
 while not (work/'qualification_main_receipt.json').exists():
  if (work/'qualification_failure.json').exists():raise RuntimeError('Main qualification failed')
  time.sleep(3)
 fingerprint=read(root/'runtime_identity.json')['fingerprint'];outputs=[]
 def execute(name,requests):
  dest=root/'batches'/name;job=dict(run_fingerprint=fingerprint,output_directory=str(dest),requests=requests,clear_cache=True)
  p=work/'inbox'/(name+'.json')
  if p.exists():
   if read(p)!=job:raise ValueError('Extra job identity changed')
  else:write(p,job)
  write(work/'qualification_extra_status.json',dict(phase=name,time=time.time()),replace=True)
  while not (dest/'validation.json').exists():
   if (dest/'worker_failure.json').exists() or read(work/'status.json')['state']=='failed':raise RuntimeError('Extra worker failure: '+str(dest))
   time.sleep(3)
  v=read(dest/'validation.json')
  if v['status']!='passed' or sha(dest/'batch.receipt.json')!=v['receipt_sha256']:raise ValueError('Extra receipt')
  outputs.append(str(dest));return dest
 # Lower genuine tail sizes, using fixed fifth-turn inputs. No padding or clones.
 own=list((root/'batches').glob(f'chain_{group}_t5_B*/validation.json'))
 requests=read(own[0])['job']['requests']
 size=8 if len(requests)>=16 else 5
 execute(f'tail_{group}_t5_B{size}',requests[:size])
 # Host 1 has fewer main-bucket five-turn sessions and handles the rare buckets.
 if a.host=='a800_1':
  samples=read(root.parents[1]/'preflight/r1/preflight.json')['samples']
  for shape in ([1024,576],[768,768],[1152,496],[576,1024]):
   rows=[s for s in samples if s['target_size']==shape];key='x'.join(map(str,shape));history={s['session_id']:[] for s in rows}
   for t in range(1,max(s['turns'] for s in rows)+1):
    active=[s for s in rows if s['turns']>=t]
    req=[dict(session_id=s['session_id'],group=group,turn=t,history_images=history[s['session_id']][:]) for s in active]
    dest=execute(f'rare_{group}_{key}_t{t}_B{len(req)}',req)
    for r in read(dest/'batch.receipt.json')['records']:history[r['request']['session_id']].append(str(dest/f"{r['index']}.png"))
   s=max(rows,key=lambda s:s['turns']);t=s['turns']
   execute(f'rare_reference_{group}_{key}_t{t}_B1',[dict(session_id=s['session_id'],group=group,turn=t,history_images=history[s['session_id']][:t-1])])
 # Defer only this dependent job; the independent rare buckets run first.
 other_work=root/'workers'/f'gpu{1-gpu}'
 while not (other_work/'qualification_main_receipt.json').exists():
  if (other_work/'qualification_failure.json').exists():raise RuntimeError('Opposite main qualification failed')
  time.sleep(3)
 other=list((root/'batches').glob(f'chain_{opposite}_t5_B*/validation.json'))
 if len(other)!=1:raise ValueError('Opposite history ambiguity')
 requests=read(other[0])['job']['requests']
 execute(f'cross_gpu{gpu}_{opposite}_t5_B{len(requests)}',requests)
 write(work/'qualification_extra_receipt.json',dict(status='passed',batches=outputs),replace=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--host',choices=['a800_0','a800_1'],required=True);a=p.parse_args()
 def guarded(gpu):
  try:run(a,gpu)
  except BaseException:write(a.root/'workers'/f'gpu{gpu}'/'qualification_extra_failure.json',dict(traceback=traceback.format_exc()),replace=True);print(traceback.format_exc(),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(guarded,[0,1]))
