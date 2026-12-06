#!/usr/bin/env python3
"""Explicit source-only, no-clobber IMUG runtime deployment via SSH."""
import argparse,hashlib,io,json,shlex,subprocess,tarfile
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--host',choices=['a800_0','a800_1'],required=True);p.add_argument('--revision',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
repo=Path(__file__).resolve().parents[1]
names=['__init__.py','backend.py','settings.py','protocol.py','images.py','omni_pipeline.py','cache_semantics.py']
files=[repo/'src/lance_mice'/n for n in names]+sorted((repo/'src/lance_mice').glob('imug*.py'))+sorted((repo/'scripts').glob('imug*'))+sorted((repo/'tests').glob('test_imug*.py'))
dest=f'/home/chs/exp0_attention/Lance-infer-on-EdiVal/runtime/imug_lance_cfg_ab_20261021_v1/{a.revision}'
root='/home/chs/exp0_attention/Lance-infer-on-EdiVal/outputs/imug_lance_cfg_ab_20261021_v1'
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w') as tar:
 for f in files:tar.add(f,arcname=str(f.relative_to(repo)),recursive=False)
cmd=f'mkdir -p {shlex.quote(str(Path(dest).parent))} && mkdir {shlex.quote(dest)} && tar -xf - -C {shlex.quote(dest)}'
subprocess.run(['ssh',a.host,cmd],input=buf.getvalue(),check=True)
if a.preflight:
 out=root+'/preflight/'+a.revision
 cmd=f'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={shlex.quote(dest+"/src")} /home/chs/conda/envs/lance/bin/python -B {shlex.quote(dest+"/scripts/imug_preflight.py")} --root {shlex.quote(out)}'
 subprocess.run(['ssh',a.host,cmd],check=True)
print(json.dumps(dict(host=a.host,runtime=dest,files=len(files))))
