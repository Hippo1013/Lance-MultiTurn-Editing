#!/usr/bin/env python3
"""Read actual data, weights and installed source; persist a per-host receipt."""
import argparse,collections,importlib.metadata,json,os,platform,sys
from pathlib import Path
from PIL import Image
from lance_mice.imug_data import load,sha,write,SETTINGS,RUN
from lance_mice.images import bucket_size,image_hash
from lance_mice.protocol import digest

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
a.root.mkdir(parents=True,exist_ok=True)
samples=load('/home/chs/dataset/IMUG-Bench-Multi-Turn-Editing');rows=[]
for s in samples:
 with Image.open(s.image) as im:
  im.load();rows.append(dict(session_id=s.session_id,instructions=list(s.instructions),source=str(s.image),
   source_sha256=sha(s.image),source_rgb=image_hash(im),source_size=list(im.size),target_size=list(bucket_size(*im.size,768)),turns=len(s.instructions),category=s.category))
versions={k:importlib.metadata.version(k) for k in ['torch','vllm','vllm-omni','transformers','pillow','torchvision']}
model=Path('/home/chs/model/Lance')
names=['Lance_3B/model.safetensors','Lance_3B/llm_config.json','Qwen2.5-VL-ViT/vit.safetensors','Wan2.2_VAE.pth']
weights={n:dict(bytes=(model/n).stat().st_size,sha256=sha(model/n)) for n in names}
import vllm_omni
omni=Path(vllm_omni.__file__).parent
installed={str(f.relative_to(omni)):sha(f) for d in ['diffusion/models/lance','diffusion/models/bagel'] for f in (omni/d).rglob('*.py')}
runtime=Path(__file__).resolve().parents[1]
source={str(f.relative_to(runtime)):sha(f) for f in runtime.rglob('*') if f.suffix in ('.py','.json') and '__pycache__' not in str(f)}
identity=dict(run=RUN,settings=SETTINGS.identity(),source=source,installed=installed,weights=weights,versions=versions)
identity['fingerprint']=digest(identity)
write(a.root/'runtime_identity.json',identity)
write(a.root/'preflight.json',dict(status='passed',hostname=platform.node(),python=sys.executable,samples=rows,
    fingerprint=identity['fingerprint'],source_receipt=json.loads(Path('/home/chs/dataset/IMUG-Bench-Multi-Turn-Editing/validation_receipt.json').read_text()),
    buckets=dict(collections.Counter(str(r['target_size']) for r in rows))))
print(json.dumps(dict(status='passed',hostname=platform.node(),fingerprint=identity['fingerprint'],samples=len(rows),turns=sum(r['turns'] for r in rows))),flush=True)
