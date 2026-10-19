"""ImgEdit full-population analysis paths and atomic persistence."""
import datetime,hashlib,json,os
from pathlib import Path
import numpy as np
PROJECT=Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal')
TASK='imgedit_full_20261013_v1'
FULL=PROJECT/'outputs/attention_analysis'/TASK
ROOT=FULL/'extended'
BASE=FULL/'base'
HOSTS={'a800_0':'aibox-r61097f954fe-7d74d99d65-l874f','a800_1':'aibox-r7df77faf487-f8c468557-b9c9s'}
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic_json(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.part');tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n');tmp.replace(p)
def save_array(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as f:np.savez_compressed(f,**obj)
