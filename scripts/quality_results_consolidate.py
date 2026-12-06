#!/usr/bin/env python3
"""Stream immutable result files between servers and verify their byte identities."""
import argparse,hashlib,io,json,os,sys,tarfile,time
from pathlib import Path

BASE=Path('/media/datasets/lihaoran/chs/exp0_attention/Lance-infer-on-EdiVal')
ROOTS=['quality_focus_full_a10_20261030_v1','quality_focus_a100_repair_20261031_v1','quality_scoring_20261031_v1','quality_scoring_model_20261031_v1']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while data:=f.read(8*1024*1024):h.update(data)
 return h.hexdigest()
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2))
def export(shard=0,shards=1):
 records={};links={};cache={}
 with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as archive:
  for name in ROOTS:
   root=Path('/home/chs/outputs')/name
   for directory,dirs,files in os.walk(root,followlinks=False):
    for filename in sorted(dirs+files):
     p=Path(directory)/filename;relative=str(Path(name)/p.relative_to(root))
     if int(hashlib.sha256(relative.encode()).hexdigest(),16)%shards!=shard:continue
     if p.is_symlink():
      resolved=p.resolve();digest=None
      if resolved.is_file():
       if str(resolved) not in cache:cache[str(resolved)]=sha(resolved)
       digest=cache[str(resolved)]
      links[relative]={'target':os.readlink(p),'resolved':str(resolved),'sha256':digest,'directory':resolved.is_dir()};continue
     if not p.is_file():continue
     before=p.stat();digest=sha(p);info=archive.gettarinfo(str(p),arcname=relative)
     with p.open('rb') as f:archive.addfile(info,f)
     after=p.stat()
     if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError('Source changed during transfer: '+str(p))
     records[relative]={'bytes':before.st_size,'sha256':digest}
   print('exported '+name,file=sys.stderr,flush=True)
  data=json.dumps({'roots':ROOTS,'files':records,'symlinks':links,'time':time.time(),'shard':shard,'shards':shards},ensure_ascii=False).encode();info=tarfile.TarInfo('SOURCE-MANIFEST.json');info.size=len(data);archive.addfile(info,io.BytesIO(data))
def import_results(target,shard=None):
 target=Path(target);destination=target/'evidence/a100/outputs';received={};manifest=None
 with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as archive:
  for item in archive:
   if not item.isfile() or Path(item.name).is_absolute() or '..' in Path(item.name).parts:raise ValueError('Unexpected archive entry')
   source=archive.extractfile(item)
   if item.name=='SOURCE-MANIFEST.json':manifest=json.load(source);continue
   if Path(item.name).parts[0] not in ROOTS:raise ValueError('Unexpected root')
   p=destination/item.name;p.parent.mkdir(parents=True,exist_ok=True);part=p.with_name(p.name+'.incoming');h=hashlib.sha256();size=0
   with part.open('wb') as f:
    while block:=source.read(8*1024*1024):f.write(block);h.update(block);size+=len(block)
   digest=h.hexdigest()
   if p.exists():
    if sha(p)!=digest:raise RuntimeError('Existing destination differs: '+str(p))
    part.unlink()
   else:part.replace(p)
   received[item.name]={'bytes':size,'sha256':digest}
 if manifest is None or received!=manifest['files']:raise RuntimeError('Transferred file identities differ')
 if shard is not None:
  assert manifest['shard']==shard
  write(target/f'transfer-shards/{shard}.json',manifest)
  print(json.dumps({'shard':shard,'status':'passed','files':len(received),'bytes':sum(v['bytes'] for v in received.values())}));return
 finish_import(target,manifest,received)
def merge(target,shards):
 target=Path(target);manifest={'roots':ROOTS,'files':{},'symlinks':{},'shards':shards,'time':time.time()}
 for n in range(shards):
  part=json.loads((target/f'transfer-shards/{n}.json').read_text());assert part['shard']==n and part['shards']==shards
  for kind in ['files','symlinks']:
   assert not (manifest[kind].keys()&part[kind].keys());manifest[kind].update(part[kind])
 finish_import(target,manifest,manifest['files'])
def finish_import(target,manifest,received):
 destination=target/'evidence/a100/outputs'
 write(target/'source-manifest-a100.json',manifest)
 mapping={str(Path('/home/chs/outputs')/n):str(destination/n) for n in ROOTS}
 mapping.update({'/home/chs/outputs/imported_a800_alpha5_20261031_v1':str(BASE/'outputs/quality_focus_full_a5_20261030_v1'),'/home/chs/outputs/imported_a800_alpha10_tail_20261031_v1':str(BASE/'outputs/quality_focus_a10_a800_tail_20261031_v1'),'/home/chs/dataset/优质评测样本':'/media/datasets/lihaoran/chs/dataset/优质评测样本'})
 errors=[];cache={};relocated=[]
 for relative,record in manifest['symlinks'].items():
  p=destination/relative;old=record['target'];new=None
  for a,b in sorted(mapping.items(),key=lambda v:-len(v[0])):
   if old==a or old.startswith(a+'/'):new=Path(b+old[len(a):]);break
  if new is None:errors.append({'path':relative,'unmapped':old});continue
  if p.is_symlink():
   if p.resolve()!=new.resolve():raise RuntimeError('Existing link differs')
  elif p.exists():raise RuntimeError('Destination link collides with file')
  else:p.parent.mkdir(parents=True,exist_ok=True);p.symlink_to(new,target_is_directory=record['directory'])
  relocated.append((relative,str(new)))
 # Directory links can reference later entries; verify only after all links exist.
 for relative,new in relocated:
  p=destination/relative;expected=manifest['symlinks'][relative]['sha256']
  if not p.exists():errors.append({'broken_link':relative});continue
  if expected:
   key=str(p.resolve())
   if key not in cache:cache[key]=sha(p)
   if cache[key]!=expected:errors.append({'link_identity_differs':relative})
 write(target/'path-map.json',mapping)
 receipt={'status':'passed' if not errors else 'failed','files':len(received),'bytes':sum(v['bytes'] for v in received.values()),'symlinks':len(manifest['symlinks']),'errors':errors,'time':time.time(),'all_regular_file_bytes_preserved':True,'source_symlink_targets_preserved_in_manifest':True}
 write(target/'transfer-acceptance-a100.json',receipt);print(json.dumps(receipt,ensure_ascii=False))
 if errors:raise SystemExit(1)
def finalize(target):
 import concurrent.futures,collections
 target=Path(target);out=BASE/'outputs';global_scores=out/'quality_scoring_20261031_v1';peer=target/'evidence/a100/outputs'
 assert json.loads((target/'transfer-acceptance-a100.json').read_text())['status']=='passed'
 acceptance=json.loads((global_scores/'completion-acceptance.json').read_text());assert acceptance['status']=='passed'
 for name,digest in acceptance['output_sha256'].items():assert sha(global_scores/name)==digest,name
 def link(path,dest):
  path.parent.mkdir(parents=True,exist_ok=True)
  if path.is_symlink():assert path.resolve()==dest.resolve()
  elif path.exists():raise RuntimeError('Existing entry differs: '+str(path))
  else:path.symlink_to(dest,target_is_directory=dest.is_dir())
 link(target/'scores',global_scores)
 for name,source in [('scoring',global_scores),('inference_baseline',out/'quality_baseline_20261029_v1'),('inference_alpha5',out/'quality_focus_full_a5_20261030_v1'),('inference_alpha10_tail',out/'quality_focus_a10_a800_tail_20261031_v1'),('alpha5_repair',out/'quality_focus_completion_20261031_v1'),('alpha10_tail_repair',out/'quality_focus_a10_a800_tail_control_20261031_v1')]:
  assert source.exists(),source;link(target/'evidence/a800'/name,source)
 tasks=json.loads((global_scores/'manifest.json').read_text())['tasks'];index=[]
 def one(task):
  g=task['group'];sid=task['session'];folder=global_scores/'tasks'/task['task'];s=json.loads((folder/'manifest.json').read_text())['sessions'][0]
  if g=='baseline':source=out/'quality_baseline_20261029_v1/hosts/a800_0/gpu0/results'/sid
  elif g=='alpha5':source=out/'quality_focus_full_a5_20261030_v1/results'/sid
  else:
   source=peer/'quality_focus_full_a10_20261030_v1/results'/sid
   if not all((source/f'turn_{t}.png').is_file() for t in range(1,task['turns']+1)):source=out/'quality_focus_a10_a800_tail_20261031_v1/results'/sid
  assert source.is_dir(),source
  dest=target/'inference'/g/'results'/sid;link(dest,source);turns=[]
  for t in range(1,task['turns']+1):
   image=dest/f'turn_{t}.png';meta=dest/f'turn_{t}.json';assert image.is_file() and meta.is_file()
   digest=sha(image);assert digest==s['sha256'][t],str(image)
   raw=dest/f'focus/{t}/response.json'
   if g!='baseline':assert raw.is_file(),str(raw)
   turns.append({'turn':t,'image':str(image.relative_to(target)),'image_sha256':digest,'metadata_sha256':sha(meta),'focus_response_sha256':sha(raw) if raw.exists() else None})
  return {'task':task['task'],'source_directory':str(source),'directory':str(dest.relative_to(target)),'turns':turns,'scoring_task':str(folder)}
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:index=list(pool.map(one,tasks))
 counts={g:{'sessions':sum(x['task'].startswith(g+'/') for x in index),'output_images':sum(len(x['turns']) for x in index if x['task'].startswith(g+'/')),'metadata_files':sum(len(x['turns']) for x in index if x['task'].startswith(g+'/')),'focus_responses':sum(bool(t['focus_response_sha256']) for x in index if x['task'].startswith(g+'/') for t in x['turns'])} for g in ['baseline','alpha5','alpha10']}
 assert all(v['sessions']==213 and v['output_images']==874 for v in counts.values()),counts
 write(target/'inference-index.json',index)
 origins={'a100':sum(x['task'].startswith('alpha10/') and x['source_directory'].startswith(str(peer)) for x in index),'a800':sum(x['task'].startswith('alpha10/') and not x['source_directory'].startswith(str(peer)) for x in index)}
 assert origins=={'a100':179,'a800':34},origins
 assert not list((target/'evidence/a100/outputs').rglob('*.incoming')),'Incomplete transfer file remains'
 result={'status':'passed','time':time.time(),'groups':counts,'sessions':639,'output_images':2622,'alpha10_session_origins':origins,'score_output_sha256':acceptance['output_sha256'],'a100_transfer':json.loads((target/'transfer-acceptance-a100.json').read_text()),'originals_preserved':True,'regular_file_bytes_unchanged':True,'no_model_or_environment_copied':True,'source_paths_in_original_json_preserved':True,'inference_index_sha256':sha(target/'inference-index.json')}
 write(target/'consolidation-acceptance.json',result)
 (target/'README.md').write_text('# 优质评测集三组推理与评分汇总\n\n- `inference/{baseline,alpha5,alpha10}/results/`：三组完整结果，每组213会话874轮，alpha10已合并A100前179会话和A800后34会话。\n- `scores/`：全局有效评分、native-summary.json、paired-comparisons.json、逐会话结果和终态验收。\n- `evidence/a100/outputs/`：A100完整推理、推理修复、评分请求与原答、评分修复和模型运行记录的字节一致副本。\n- `evidence/a800/`：A800原有推理、修复与评分记录入口。\n- `source-manifest-a100.json`：全部迁入普通文件SHA及原symlink目标；`path-map.json`：迁入副本的路径映射。原JSON中的历史绝对路径保留，副本内symlink已迁移并校验。\n- `inference-index.json`：639会话逐轮图像/元数据/干涉VLM原答SHA；`consolidation-acceptance.json`：最终完整性与身份验收。\n\n原服务器文件保留，未重跑推理或评分。统一入口通过本机符号链接复用原有A800文件，未复制模型权重或环境。\n')
 print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['export','import','merge','finalize']);p.add_argument('--target',type=Path);p.add_argument('--shard',type=int);p.add_argument('--shards',type=int,default=1);a=p.parse_args()
 if a.command=='export':export(a.shard or 0,a.shards)
 elif a.command=='import':import_results(a.target,a.shard)
 elif a.command=='merge':merge(a.target,a.shards)
 else:finalize(a.target)
