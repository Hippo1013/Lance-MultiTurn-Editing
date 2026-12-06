"""Isolated EdiVal previous-image/current-instruction experiment identity."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from .protocol import derive_seed, digest
from .settings import Settings

PROTOCOL = 'lance-edival-multipass-v1'
BATCHES = (4, 8, 12, 16, 24)
SETTINGS = Settings(resolution=512, cache_mode='none', attention_format='target-token-region-stats-v2')
SYSTEM_PROMPT = ('Describe the key features of the input image (color, shape, size, '
    'texture, objects, background), then explain how the user\'s text '
    'instruction should alter or modify the image. Generate a new image '
    'that meets the user\'s requirements while maintaining consistency '
    'with the original input where appropriate.')

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def read(path): return json.loads(Path(path).read_text())

def write(path, obj, *, exclusive=False):
    p=Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with p.open('x') as f: json.dump(obj,f,ensure_ascii=False,indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    else:
        t=p.with_suffix(p.suffix+'.part')
        with t.open('w') as f: json.dump(obj,f,ensure_ascii=False,indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
        t.replace(p)

def request(sid, turn, instruction, image_hash):
    if turn not in (1,2,3) or not instruction.strip(): raise ValueError('Invalid turn/instruction')
    r=dict(protocol=PROTOCOL,session_id=sid,turn=turn,instruction=instruction,input_hash=image_hash,
        source_image_turn=turn-1,current_instruction_turn=turn,
        seed=derive_seed(42,sid,'noise',turn),
        vit_seed=derive_seed(42,sid,'vit',turn-1),vae_seed=derive_seed(42,sid,'vae',turn-1))
    r['request_key']=digest(r)
    return r

def validate_request(r):
    expected=request(r['session_id'],r['turn'],r['instruction'],r['input_hash'])
    if r != expected: raise ValueError('Request contains unexpected/changed fields or seed')

def engineering_ids(ids):
    pinned=['0','1','14','27']
    if not set(pinned)<=set(ids): raise ValueError('Pinned engineering IDs missing')
    return sorted(pinned+[s for s in sorted(ids,key=int) if s not in pinned][:12],key=int)

def shards(ids):
    ordered=sorted(ids,key=int)
    if len(ordered)!=572 or len(set(ordered))!=572: raise ValueError('Expected 572 unique sessions')
    return [ordered[i::4] for i in range(4)]

def throughput_choice(rows):
    valid=[r for r in rows if r.get('status')=='passed' and r['batch_size'] in BATCHES
        and r.get('repeats')==2 and r.get('requests')==96 and r['wall_seconds']>0]
    if not valid: return 1
    return min(valid,key=lambda r:(r['wall_seconds']/r['requests'],r['peak_allocated_bytes'],r['batch_size']))['batch_size']
