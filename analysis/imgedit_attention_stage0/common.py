"""Host-local ImgEdit shard paths; no inference or remote transport."""
import datetime,hashlib,json,os,pathlib
TASK='imgedit_semantic_20261012_v1'
PROJECT=pathlib.Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal')
ROOT=PROJECT/'outputs/attention_analysis'/TASK
HOSTS={'a800_0':'aibox-r61097f954fe-7d74d99d65-l874f','a800_1':'aibox-r7df77faf487-f8c468557-b9c9s'}
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic_json(path,obj):
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_name(path.name+'.part');part.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n');part.replace(path)
def status(stage,**kw):atomic_json(ROOT/'status.json',dict(stage=stage,at=now(),**kw))
