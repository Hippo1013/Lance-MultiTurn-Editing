import concurrent.futures as cf
import json,os,pathlib,secrets,shlex,subprocess,time
P='/home/chs/exp0_attention/Lance-infer-on-EdiVal'
R=P+'/runtime/edival_local_t3_a2_v1_r7'
G=P+'/outputs/interventions/edival_local_t3_a2_v1_b12'
E=P+'/outputs/intervention_effects/edival_local_t3_a2_v1_effects_v1'
Q=P+'/outputs/intervention_engineering/edival_local_t3_a2_v1/attempt_r2'
PY='/home/chs/conda/envs/lance/bin/python'
CPU='/home/chs/conda/envs/edival-attention-figures/bin/python'
URL='http://172.17.217.107:18881'
state=pathlib.Path('/tmp/umm-local-intervention.ZdRrAg/workflow_state.json')
ENV=f'export PYTHONPATH={R}/src:{R} PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; export NO_PROXY=172.17.217.107,172.17.61.60,127.0.0.1,localhost no_proxy=172.17.217.107,172.17.61.60,127.0.0.1,localhost; '
tokens={}
def remote(host,body,timeout=240):
 p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',f'a800_{host}','bash -s'],input='set -eu\n'+body,text=True,capture_output=True,timeout=timeout)
 if p.returncode:raise RuntimeError(f'host{host}: {p.stderr[-3500:]} {p.stdout[-1500:]}')
 return p.stdout.strip()
def py(host,code,exe=PY,timeout=240):return remote(host,ENV+exe+' -B - <<\'CODE\'\n'+code+'\nCODE',timeout)
def put(host,path,value,mode=None):
 code=f'import pathlib,json,os\np=pathlib.Path({path!r});p.parent.mkdir(parents=True,exist_ok=True)\n'
 code+='data='+repr(json.dumps(value,ensure_ascii=False))+'\n'
 code+="with p.open('x') as f:f.write(data+'\\n')\n"
 if mode:code+=f'os.chmod(p,{mode})\n'
 py(host,code)
def get(host,path):
 return json.loads(py(host,f'import pathlib,json\np=pathlib.Path({path!r})\nprint(p.read_text() if p.exists() else "null")'))
def status(stage,**kw):
 v=dict(stage=stage,time=time.time(),**kw);state.write_text(json.dumps(v));print(json.dumps(v),flush=True)
 if stage!='engineering':
  try:py(0,f'from pathlib import Path\nfrom lance_mice.global_intervention import write\nwrite(Path({G!r})/"workflow/controller_state.json",{v!r},replace=True)')
  except Exception:pass

def detached(host,command,log,pid):
 # Refuse a duplicate launch. A lost SSH acknowledgement is resolved by reading this record.
 body=ENV+f'mkdir -p {shlex.quote(str(pathlib.PurePosixPath(log).parent))}\nset -C\nnohup {command} > {shlex.quote(log)} 2>&1 < /dev/null &\necho $! > {shlex.quote(pid)}\n'
 remote(host,body)
def wait_records(paths,status_key='status',success=('passed',),pause=20):
 last_print=0
 while True:
  with cf.ThreadPoolExecutor(4) as pool:values=list(pool.map(lambda hp:get(*hp),paths))
  if any(v and v.get(status_key) in ('failed','incompatible') for v in values):raise RuntimeError('phase failed: '+json.dumps(values)[-7000:])
  if all(v and v.get(status_key) in success for v in values):return values
  if time.time()-last_print>300:
   print(json.dumps(dict(event='waiting',completed=sum(v is not None for v in values),total=len(values),time=time.time())),flush=True);last_print=time.time()
  time.sleep(pause)

def generation(phase):
 status(phase+'_generation')
 for h in range(2):
  cmd=f'{PY} -B {R}/scripts/run_local_lifecycle.py generation --root {G} --host a800_{h} --phase {phase} --url {URL} --token-file {tokens[h]}'
  detached(h,cmd,f'{G}/workflow/{phase}_{h}.launch.log',f'{G}/workflow/{phase}_{h}.pid')
 return wait_records([(h,f'{G}/workflow/{phase}_a800_{h}.json') for h in range(2)])

def scoring_jobs(kind,pilot=False):
 name=kind+('_pilot' if pilot else '')
 status(name)
 for card in range(4):
  h=card//2;gpu=card%2
  cmd=f'{PY} -B {R}/scripts/analyze_local_intervention_effects.py job --kind {kind} --output {E} --shard {card} --gpu {gpu}'
  if pilot:cmd+=' --pilot'
  detached(h,cmd,f'{E}/launch_{name}_{card}.log',f'{E}/launch_{name}_{card}.pid')
 jobs=[(c//2,f'{E}/jobs/{kind}_{c}'+('_pilot' if pilot else '')+'/state.json') for c in range(4)]
 return wait_records(jobs,'state',('completed',))

def main():
 status('engineering')
 results=wait_records([(i//2,f'{Q}/card_{i}/qualification.json') for i in range(4)],success=('passed','fallback_b1'))
 cards=[]
 for i,result in enumerate(results):
  assert result['temporary_removed']
  if result['burn']['status']!='loaded':
   recovery=get(i//2,f'{Q}/card_{i}/postprocess_burn.json')
   if recovery is None:
    recovery=json.loads(py(i//2,f'from analysis.edival_intervention_effects.manage import restore\nimport json\nprint(json.dumps(restore({i%2},\"a800_{i//2}\")))'))
    put(i//2,f'{Q}/card_{i}/postprocess_burn.json',recovery)
   result=dict(result,original_burn=result['burn'],burn=recovery)
  assert result['burn']['status']=='loaded'
  result['source_files']=get(i//2,f'{Q}/card_{i}/source.json')['files']
  result['source_path']=f'{Q}/card_{i}/qualification.json';cards.append(result)
 batch=12
 acceptance=dict(status='user_accepted',user_statement='没事，batch=12那个mae可以接受',accepted_at='2026-10-20 Asia/Shanghai',scope='Measured six-scope B12 pixel differences, maximum MAE '+str(max(max(x['mae']) for card in cards for x in card['comparisons']))+'; no relaxation of identities, masks, RoPE, CFG, formula or first-evidence rules')
 for h in range(2):put(h,R+'/engineering_qualification.json',dict(cards=cards,batch_size=batch,user_acceptance=acceptance))
 # Runtime source and qualification are now frozen; no further edits permitted.
 with cf.ThreadPoolExecutor(2) as pool:
  list(pool.map(lambda h:remote(h,ENV+f'cd {R}\ntask_tmp=$(mktemp -d /tmp/umm-local-tests.XXXXXX)\ntrap \'rm -rf "$task_tmp"\' EXIT\n{PY} -B -m unittest discover -s tests > "$task_tmp/tests.log" 2>&1\ntail -n 5 "$task_tmp/tests.log"'),range(2)))
 print(remote(0,ENV+f'{PY} -B {R}/scripts/run_local_intervention.py prepare --root {G} --batch-size {batch}',timeout=1200),flush=True)
 status('prepared',batch_size=batch)
 secret=secrets.token_hex(32)
 for h in range(2):
  tmp=remote(h,'mktemp -d /tmp/umm-local-control.XXXXXX');tokens[h]=tmp+'/access.token'
  py(h,f'import pathlib,os\np=pathlib.Path({tokens[h]!r});p.write_text({secret!r});os.chmod(p,0o600)')
 put(0,G+'/workflow/control_paths.json',dict(tokens=tokens))
 cmd=f'{PY} -B {R}/scripts/supervise_global_intervention.py serve --root {G} --token-file {tokens[0]} --bind 172.17.217.107 --port 18881'
 detached(0,cmd,G+'/workflow/coordinator.log',G+'/workflow/coordinator.pid')
 time.sleep(2)
 # Link verified existing host1 native mirrors, then use authenticated manifest/input readback.
 py(1,f'''from pathlib import Path
import os
from lance_mice.global_intervention import read,sha
old=Path({P!r})/'outputs/interventions/edival_global_t3_a2_v1'
new=Path({G!r})/'inputs/edival'
plan=read(old/'plan.json')
for sid,entry in plan['sessions'].items():
 for name,h in entry['files'].items():
  src=old/'inputs/edival'/sid/name;dst=new/sid/name
  assert sha(src)==h
  dst.parent.mkdir(parents=True,exist_ok=True)
  if not dst.exists():os.link(src,dst)
''',timeout=900)
 print(remote(1,ENV+f'{PY} -B {R}/scripts/run_local_intervention.py mirror --root {G} --url {URL} --token-file {tokens[1]}',timeout=1200),flush=True)
 remote(1,ENV+f"{PY} -B - <<'CODE'\nfrom pathlib import Path\nfrom lance_mice.global_intervention import read,write\np=Path({G!r})\nwrite(p/'scheduler/batch_pixel_error_user_acceptance_20261019.json',read(Path({R!r})/'engineering_qualification.json')['user_acceptance'])\nCODE")
 generation('pilot')
 print(remote(0,ENV+f'{PY} -B {R}/scripts/run_local_lifecycle.py pilot_check --root {G}',timeout=1200),flush=True)
 # Host1 uses the gate only indirectly through coordinator reservations.
 generation('full')
 status('generation_validation')
 print(remote(0,ENV+f'{PY} -B {R}/scripts/run_local_lifecycle.py generation_final --root {G}',timeout=7200),flush=True)
 status('effects_prepare')
 print(remote(0,ENV+f'{PY} -B {R}/scripts/analyze_local_intervention_effects.py prepare --output {E} --intervention {G}',timeout=2400)[-1500:],flush=True)
 oldpolicy=get(0,P+'/outputs/intervention_effects/edival_global_t3_a2_v1_effects_v1/acceptance_policy.json')
 mh=py(0,f'from lance_mice.global_intervention import sha\nprint(sha({E+"/manifest.json"!r}))')
 oldpolicy['manifest_sha256']=mh
 put(0,E+'/acceptance_policy.json',oldpolicy)
 cmd=f'{PY} -B {R}/scripts/analyze_local_intervention_effects.py transfer serve --output {E} --token-file {tokens[0]} --port 18882'
 detached(0,cmd,E+'/transport_0.log',E+'/transport_0.pid')
 time.sleep(2)
 print(remote(1,ENV+f'{PY} -B {R}/scripts/analyze_local_intervention_effects.py transfer mirror --output {E} --url http://172.17.217.107:18882 --token-file {tokens[1]}',timeout=3600),flush=True)
 put(1,E+'/acceptance_policy.json',oldpolicy)
 status('pixels')
 print(remote(0,ENV+f'{PY} -B {R}/scripts/analyze_local_intervention_effects.py pixels --output {E}',timeout=1800)[-1000:],flush=True)
 scoring_jobs('benchmark')
 scoring_jobs('score',True)
 # Pilot scoring must have exactly 378 passed IF and explicit CC states across four shards.
 counts=[]
 for h in range(2):
  counts.append(json.loads(py(h,f'''import json
from pathlib import Path
r=Path({E!r});s=range({h*2},{h*2+2})
m=json.loads((r/'manifest.json').read_text());p=set(m['pilot_sessions'])
rows=[x for x in m['records'] if x['sid'] in p and x['shard'] in s]
for x in rows:
 for stage in ('if','cc'):
  d=json.loads((r/'stages'/stage/(x['sid']+'__'+x['condition']+'.json')).read_text())
  assert d['input_identity']==x['input_identity']
  assert d['status'] in (('passed','not_applicable') if stage=='cc' else ('passed',))
print(json.dumps(dict(status='passed',pilot_records=len(rows))))''')))
 assert sum(x['pilot_records'] for x in counts)==378
 scoring_jobs('score')
 status('effects_merge')
 print(remote(1,ENV+f'{PY} -B {R}/scripts/analyze_local_intervention_effects.py transfer export --output {E}',timeout=1200),flush=True)
 cmd=f'{PY} -B {R}/scripts/analyze_local_intervention_effects.py transfer serve --output {E} --token-file {tokens[1]} --port 18883'
 detached(1,cmd,E+'/transport_1.log',E+'/transport_1.pid');time.sleep(2)
 print(remote(0,ENV+f'{PY} -B {R}/scripts/analyze_local_intervention_effects.py transfer merge --output {E} --url http://172.17.61.60:18883 --token-file {tokens[0]}',timeout=3600),flush=True)
 status('aggregate')
 print(remote(0,ENV+f'{CPU} -B {R}/scripts/analyze_local_intervention_effects.py aggregate --output {E}',timeout=7200)[-1000:],flush=True)
 status('independent_validation')
 print(remote(0,ENV+f'{CPU} -B {R}/scripts/analyze_local_intervention_effects.py validate --output {E}',timeout=7200)[-1000:],flush=True)
 resources=[]
 for h in range(2):resources.append(json.loads(remote(h,ENV+f'{PY} -B {R}/scripts/run_local_lifecycle.py resources --root {G} --host a800_{h}')))
 # Stop only owned servers using pid files plus exact command identity, then remove temporary credentials.
 for h in range(2):
  owned=[G+'/workflow/coordinator.pid',E+'/transport_0.pid'] if h==0 else [E+'/transport_1.pid']
  py(h,f'''import pathlib,os,signal,shutil
for file in {owned!r}:
 p=pathlib.Path(file)
 if p.exists():
  pid=int(p.read_text());proc=pathlib.Path('/proc')/str(pid)
  if proc.exists():
   cmd=(proc/'cmdline').read_bytes().decode().replace('\\0',' ')
   assert {R!r} in cmd and (' serve ' in cmd or 'transfer serve' in cmd),cmd
   os.kill(pid,signal.SIGTERM)
shutil.rmtree(pathlib.Path({tokens[h]!r}).parent)
''')
 py(0,f'''from pathlib import Path
import time
from lance_mice.global_intervention import read,write,sha
r=Path({E!r});v=read(r/'validation.json');assert v['records']==24024
write(r/'final_receipt.json',dict(status='passed',scope='all_24024_effects',count=24024,
 validation_sha256=sha(r/'validation.json'),summary_sha256=sha(r/'summary/summary.json'),
 manifest_sha256=sha(r/'manifest.json'),resources={resources!r},
 transport_cleanup='owned servers stopped and temporary token directories removed',time=time.time(),
 conclusions_scope='Fixed native history; turn3 IF and official original-to-turn3 CC; numerical path not separately controlled'))
''')
 status('complete',effects_final=E+'/final_receipt.json')

if __name__ == '__main__':
 raise SystemExit('Existing production: use resume_local_intervention_workflow.py; never rerun main.')
