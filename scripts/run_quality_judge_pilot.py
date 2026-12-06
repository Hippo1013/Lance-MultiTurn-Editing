#!/usr/bin/env python3
"""Wait for verified inputs, then run the Flash judge pilot on eight GPUs."""
import gzip,hashlib,json,os,pathlib,signal,subprocess,sys,tempfile,time,urllib.request,shutil
ROOT=pathlib.Path('/home/chs');RUN=ROOT/'outputs/quality_judge_pilot_20261029_v1';CODE=pathlib.Path(__file__).parent;PY=ROOT/'envs/quality-judge-sm80/bin/python';RUNTIME_TAG=CODE.parent.name
def read(p):return json.loads(p.read_text())
def stage(state,message,**kw):
 p=RUN/'stage.json'
 if state=='failed' and p.exists():
  previous=read(p);kw={**{key:previous[key] for key in ['active_model','server_log','score_log'] if key in previous},**kw}
 q=p.with_suffix('.tmp');q.write_text(json.dumps(dict(state=state,message=message,updated_unix=time.time(),**kw),ensure_ascii=False,indent=2));q.replace(p);print(message,flush=True)
def compatibility():
 patch=read(RUN/'sm80-patch.json');validation=read(RUN/'sm80-lookup-validation.json')
 assert patch['status']=='patched' and patch['weight_conversion'] is False
 assert validation['status']=='passed' and validation['capability']==[8,0] and validation['dequantization_equal'] is True
 assert len(validation['rows'])==3 and all(all(row[k] for k in ['bitwise_equal','nonowned_zero','prefetch_equal']) for row in validation['rows'])
 assert pathlib.Path(validation['vllm']).resolve().is_relative_to(PY.parent.parent.resolve())
 for prefix,key in [('quality-judge','base_sha256'),('quality-judge-sm80','patched_sha256')]:
  p=ROOT/'envs'/prefix/'lib/python3.12/site-packages/vllm'/patch['module']
  assert hashlib.sha256(p.read_bytes()).hexdigest()==patch[key], 'Unexpected SM80 module identity'
 sampler=read(RUN/'native-sampler-validation.json')
 assert sampler['status']=='passed' and sampler['flashinfer_sampler_supported'] is False and sampler['greedy_argmax_equal'] is True and sampler['tie_first_index_equal'] is True
 assert sampler['native_forward']=='forward_native'
 p=PY.parent.parent/'lib/python3.12/site-packages/vllm/v1/sample/sampler.py'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==sampler['sampler_source_sha256'], 'Unexpected native sampler identity'
def migrated():
 receipt=ROOT/'download_jobs/migration-env.json'
 if not receipt.exists() or read(receipt).get('state')!='completed':return False
 p=ROOT/'download_jobs/environment-transfer-manifest.json.gz'
 if not p.exists():return False
 try:
  with gzip.open(p,"rt") as f:m=json.load(f)
 except:return False
 for rel,x in m.items():
  if rel.endswith('.pyc'):continue
  # The copied editable Lance pointer is intentionally removed during relocation.
  if pathlib.Path(rel).name.startswith('__editable__.lance_mice') and rel.endswith('.pth') and not (ROOT/'envs/quality-judge'/rel).exists():continue
  f=ROOT/'envs/quality-judge'/rel
  if 'link' in x:
   if not f.is_symlink() or os.readlink(f)!=x['link']:return False
  elif not f.is_file() or f.stat().st_size!=x['bytes']:return False
 base=ROOT/'outputs/quality_baseline_20261029_v1'
 return len(list(base.glob('hosts/a800_0/gpu0/results/*/*/turn_*.json')))==874 and (ROOT/'dataset/优质评测样本/dataset.json').exists()
def main():
 RUN.mkdir(parents=True,exist_ok=True);stage('preparing','等待必要数据、环境迁移和官方权重哈希校验')
 wait_started=time.time()
 while not migrated():
  states={k:read(ROOT/'download_jobs'/f'migration-{k}.json') if (ROOT/'download_jobs'/f'migration-{k}.json').exists() else {'state':'missing'} for k in ['dataset','baseline','env']}
  if any(x['state']=='failed' for x in states.values()):raise RuntimeError('Asset migration failed: '+str(states))
  if time.time()-wait_started>86400:raise TimeoutError('Asset migration incomplete after 24h')
  stage('preparing','必要资产迁移中：'+', '.join(k+'='+v['state'] for k,v in states.items()),migration=states)
  time.sleep(30)
 env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',OMP_NUM_THREADS='4',NCCL_CUMEM_ENABLE='0',VLLM_USE_FLASHINFER_SAMPLER='0')
 env['LD_LIBRARY_PATH']=str(ROOT/'tools/cuda-compat/compat')+':'+str(ROOT/'envs/quality-judge/lib')+':'+env.get('LD_LIBRARY_PATH','')
 compatibility()
 # Relocate only editable source pointers belonging to the copied environment.
 for p in (ROOT/'envs/quality-judge/lib/python3.12/site-packages').glob('__editable__.lance_mice*.pth'):p.unlink()
 check='import torch,vllm,transformers,json; print(json.dumps({"torch":torch.__version__,"vllm":vllm.__version__,"transformers":transformers.__version__,"cuda":torch.version.cuda,"devices":torch.cuda.device_count()})); assert torch.cuda.device_count()==8; x=torch.ones(4,device="cuda"); print(x.sum().item())'
 with (RUN/('environment-check-'+RUNTIME_TAG+'.log')).open('x') as f:subprocess.run([str(PY),'-c',check],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 if not (RUN/'manifest.json').exists():subprocess.run([str(PY),str(CODE/'quality_judge_pilot.py'),'prepare'],env=env,check=True)
 pending=[('qwen38','Qwen3.8-Flash-Next-FP8')]
 while pending:
  ready=next(((a,n) for a,n in pending if (ROOT/'models'/n/'download-receipt.json').exists()),None)
  if ready is None:
   for a,n in pending:
    p=ROOT/'download_jobs'/(a+'-download-state.json')
    if p.exists() and read(p).get('state')=='failed':raise RuntimeError(a+' download failed; inspect bounded download log before resuming')
   stage('downloading','数据与环境就绪，等待模型下载及逐文件哈希校验');time.sleep(30);continue
  alias,name=ready;pending.remove(ready)
  if (RUN/alias/'completion.json').exists():continue
  used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
  if any(int(x)>1000 for x in used.split()):raise RuntimeError('GPU occupied by another task; refusing to start')
  uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
  expected=['GPU-d42f2d7c-1e5e-9a0d-e705-3af32d899b56','GPU-c249b8be-7a35-8190-051e-573ddd34cd5c','GPU-54d946c6-d80b-c9d7-e60b-9a36da461ea7','GPU-2c452076-d0a8-ac22-8aab-e0e28fb588cf','GPU-4444d31b-b902-fbb4-47f7-808a94d84f45','GPU-ce441ccb-3ea2-7695-b2cd-4a6320e7a214','GPU-d13fd5b1-65fe-9994-b070-01b4ca7311df','GPU-5d6c4f3a-cf1b-0804-7350-0f6a06bab392']
  if uuids!=expected:raise RuntimeError('A100 GPU identity changed')
  active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
  if active:raise RuntimeError('Other GPU compute processes exist; refusing overlap')
  env['CUDA_VISIBLE_DEVICES']=','.join(expected)
  runenv=env.copy();server=None
  with tempfile.TemporaryDirectory(prefix='umm-quality-judge-') as temp:
   for k in ['TMPDIR','XDG_CACHE_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','VLLM_CACHE_ROOT','FLASHINFER_WORKSPACE_BASE','TORCH_EXTENSIONS_DIR']:runenv[k]=temp+'/'+k;pathlib.Path(runenv[k]).mkdir()
   args=[str(PY),'-m','vllm.entrypoints.cli.main','serve',str(ROOT/'models'/name),'--served-model-name',alias,'--host','127.0.0.1','--port','38381','--tensor-parallel-size','8','--distributed-executor-backend','mp','--dtype','bfloat16','--max-model-len','32768','--max-num-seqs','1','--max-num-batched-tokens','4096','--gpu-memory-utilization','0.90','--limit-mm-per-prompt','{"image":12,"video":0}','--mm-processor-kwargs','{"max_pixels":1048576}','--enforce-eager','--reasoning-parser','qwen3']
   if alias=='qwen38':args+=['--enable-expert-parallel','--all2all-backend','naive','--moe-backend','marlin','--engram-config','{"cpu_offload":true}','--kv-cache-dtype','bfloat16','--attention-config.indexer_kv_dtype','bf16']
   prefix=alias+'-'+RUNTIME_TAG;serverlog=RUN/(prefix+'-server.log');scorelog=RUN/(prefix+'-score.log')
   with (RUN/(prefix+'-launch.json')).open('x') as f:json.dump({'args':args,'execution_environment':{'VLLM_USE_FLASHINFER_SAMPLER':runenv['VLLM_USE_FLASHINFER_SAMPLER']},'model_receipt':read(ROOT/'models'/name/'download-receipt.json'),'compatibility_patch':read(RUN/'sm80-patch.json')},f,indent=2)
   stage('loading',namestr:=f'{name}：加载模型，尚未评分',active_model=alias,server_log=str(serverlog))
   try:
    with serverlog.open('x') as log:server=subprocess.Popen(args,env=runenv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (RUN/(alias+'-server.pid')).write_text(str(server.pid));start=time.time()
    while True:
     if server.poll() is not None:raise RuntimeError(f'{name} server exited {server.returncode}; inspect {serverlog}')
     try:
      with urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:38381/health',timeout=2) as r:
       if r.status==200:break
     except Exception:pass
     if time.time()-start>3600:raise TimeoutError('Server startup exceeded one hour')
     time.sleep(5)
    stage('scoring',f'{name}：逐轮评分中，保存首次回答',active_model=alias,server_log=str(serverlog),score_log=str(scorelog))
    with scorelog.open('x') as log:subprocess.run([str(PY),'-u',str(CODE/'quality_judge_pilot.py'),'score','--model',alias],env=runenv,stdout=log,stderr=subprocess.STDOUT,check=True)
   finally:
    if server is not None:
     try:os.killpg(server.pid,signal.SIGTERM)
     except ProcessLookupError:pass
     try:server.wait(timeout=90)
     except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
   subprocess.run([str(PY),str(CODE/'quality_judge_pilot.py'),'summary'],env=env,check=True)
   stage('validating','Qwen3.8首答收集结束，正在独立核对输入、请求、原答和有效分母',active_model=alias)
   with (RUN/('validation-'+RUNTIME_TAG+'.log')).open('x') as log:subprocess.run([str(PY),str(CODE/'validate_quality_judge_pilot.py')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 stage('completed','Qwen3.8-Flash-Next FP8评分测试完成；请查看逐轮分数、理由及待核查项。')
if __name__=='__main__':
 try:main()
 except Exception as e:
  stage('failed','任务停止：'+repr(e));raise
