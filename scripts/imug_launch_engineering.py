#!/usr/bin/env python3
"""Source-only new engineering revision; preserve all preceding attempts."""
import argparse,subprocess,time,shlex
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--revision',required=True);p.add_argument('--initial-batch',type=int,default=16);p.add_argument('--no-initial-jobs',action='store_true');a=p.parse_args()
if not a.revision.isalnum():raise ValueError('Revision')
repo=Path(__file__).resolve().parents[1]
base='/home/chs/exp0_attention/Lance-infer-on-EdiVal';run='imug_lance_cfg_ab_20261021_v1'
code='''from pathlib import Path
from lance_mice.imug_data import read,write,sha
from lance_mice.protocol import digest
base=Path(BASE);run=RUN;rev=REV;batch_size=BATCHSIZE;empty=EMPTY
runtime=base/'runtime'/run/rev;root=base/'outputs'/run/'engineering'/rev
root.mkdir(parents=True,exist_ok=False)
identity=read(base/'outputs'/run/'preflight/r1/runtime_identity.json');identity.pop('fingerprint')
identity['source']={str(p.relative_to(runtime)):sha(p) for p in runtime.rglob('*') if p.suffix in ('.py','.json','.sh')}
identity['fingerprint']=digest(identity);write(root/'runtime_identity.json',identity)
write(root/'identity_provenance.json',{'weights_environment_verification':str(base/'outputs'/run/'preflight/r1/runtime_identity.json'),'changes':'source only; no environment or weight changes'})
for gpu in (0,1):
 (root/'workers'/f'gpu{gpu}'/'inbox').mkdir(parents=True)
 if empty:continue
 job=read(base/'outputs'/run/'engineering/r1/workers'/f'gpu{gpu}'/'inbox/0001_initial_B16.json')
 job['run_fingerprint']=identity['fingerprint'];job['output_directory']=job['output_directory'].replace('/engineering/r1/',f'/engineering/{rev}/').replace('_B16',f'_B{batch_size}')
 rows=read(base/'outputs'/run/'preflight/r1/preflight.json')['samples']
 shape=next(s['target_size'] for s in rows if s['session_id']==job['requests'][0]['session_id'])
 rows=sorted([s for s in rows if s['target_size']==shape],key=lambda s:(-s['turns'],s['session_id']))[:batch_size]
 if len(rows)!=batch_size:raise ValueError('Not enough genuine requests')
 group='A' if gpu==0 else 'B'
 job['requests']=[dict(session_id=s['session_id'],group=group,turn=1,history_images=[]) for s in rows]
 job['clear_cache']=True
 write(root/'workers'/f'gpu{gpu}'/f'inbox/0001_initial_B{batch_size}.json',job)
print(identity['fingerprint'])
'''.replace('BASE',repr(base)).replace('RUN',repr(run)).replace('REV',repr(a.revision)).replace('BATCHSIZE',str(a.initial_batch)).replace('EMPTY',repr(a.no_initial_jobs))
for host in ('a800_0','a800_1'):
 subprocess.run(['python3',str(repo/'scripts/deploy_imug.py'),'--host',host,'--revision',a.revision],check=True)
 runtime=f'{base}/runtime/{run}/{a.revision}'
 subprocess.run(['ssh',host,f'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={runtime}/src /home/chs/conda/envs/lance/bin/python -B -'],input=code.encode(),check=True)
 # These are the already-authorized burn panes, never the experiment workers.
 subprocess.run(['ssh',host,'tmux send-keys -t 0:0.0 C-c; tmux send-keys -t 1:0.0 C-c'],check=True)
time.sleep(6)
for host in ('a800_0','a800_1'):
 runtime=f'{base}/runtime/{run}/{a.revision}';root=f'{base}/outputs/{run}/engineering/{a.revision}'
 for gpu in (0,1):
  used=int(subprocess.check_output(['ssh',host,f'nvidia-smi -i {gpu} --query-gpu=memory.used --format=csv,noheader,nounits']).strip())
  if used>=256:raise RuntimeError(f'{host} GPU{gpu} still occupied: {used}')
  cmd=f'bash {runtime}/scripts/imug_gpu_worker.sh {runtime} {root} {gpu} {host} > {root}/workers/gpu{gpu}/worker.log 2>&1'
  subprocess.run(['ssh',host,'tmux','new-session','-d','-s',f'imug-{a.revision}-gpu{gpu}',shlex.quote(cmd)],check=True)
