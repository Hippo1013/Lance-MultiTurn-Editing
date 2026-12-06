"""IMUG source identities, immutable artifacts and CPU-only request contracts."""
from __future__ import annotations
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from .protocol import CHAT_PROTOCOL_VERSION, derive_seed, digest
from .settings import Settings

RUN = 'imug_lance_cfg_ab_20261021_v1'
SOURCE_SHA = 'f21f87e323415feeb66c844809e28ae280397d5c2fa263904523cdfb25e576cf'
MODES = {'A': 'drop_current', 'B': 'latest_image_only', 'shared': 'drop_current'}
SETTINGS = Settings(resolution=768, cache_mode='prefix', history_protocol=CHAT_PROTOCOL_VERSION)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value, *, replace=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace: raise FileExistsError(path)
    part = path.with_name(path.name + f'.{os.getpid()}.part')
    with part.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    if replace: os.replace(part, path)
    else:
        # Link is no-clobber, unlike rename on POSIX.
        os.link(part, path); part.unlink()

@dataclass(frozen=True)
class ImugSample:
    session_id: str
    image: Path
    instructions: tuple[str, ...]
    category: str

def load(root):
    root = Path(root).resolve(); p = root / 'data/benchmark.jsonl'
    if sha(p) != SOURCE_SHA: raise ValueError('IMUG source identity changed')
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    samples = []
    for r in rows:
        sid = '/'.join((r['domain'], r['subdomain'], str(r['sample_id'])))
        if any(x in ('', '.', '..') for x in sid.split('/')): raise ValueError(sid)
        ts = r['tasks']
        if [t['turn'] for t in ts] != list(range(1, len(ts)+1)): raise ValueError('Turn gap')
        if len(ts) not in (2, 5): raise ValueError('Unexpected turn count')
        instructions = []; image = None
        for i, t in enumerate(ts):
            if t['modality'] != 'image' or len(t['input']) != 1: raise ValueError('Input structure')
            item = t['input'][0]; text = item['text']
            if not isinstance(text, str) or not text.strip(): raise ValueError('Empty instruction')
            instructions.append(text)  # No translations, evaluation points, or system prompt.
            if i == 0:
                image = (root / 'data/images' / item['image']).resolve()
                if not image.is_relative_to(root) or not image.is_file(): raise ValueError('Image path')
            elif item.get('image'): raise ValueError('Unexpected later input image')
        samples.append(ImugSample(sid, image, tuple(instructions), r['subdomain']))
    if len(samples) != 150 or len({s.session_id for s in samples}) != 150: raise ValueError('Sample coverage')
    if sum(len(s.instructions) for s in samples) != 390: raise ValueError('Turn coverage')
    return samples

def request_key(sid, group, turn):
    if group not in MODES or turn < 1: raise ValueError('Request identity')
    return f'{sid}/{group}/turn_{turn}'

def negative_spec(turn, mode):
    if mode == 'drop_current': return dict(images=list(range(turn)), instructions=list(range(1, turn)))
    if mode == 'latest_image_only': return dict(images=[turn-1], instructions=[])
    raise ValueError(mode)

def noise_seed(sid, turn):
    return derive_seed(42, sid, 'noise', turn)

def validate_request(h):
    sid, group, turn = h['session_id'], h['group'], len(h['instructions'])
    if h['request_key'] != request_key(sid, group, turn): raise ValueError('Request key mismatch')
    if h['negative_mode'] != MODES[group]: raise ValueError('Group/CFG mismatch')
    if h.get('protocol') != CHAT_PROTOCOL_VERSION: raise ValueError('History protocol drift')
    if group == 'shared' and turn != 1: raise ValueError('Only turn one is shared')
    if len(h['image_hashes']) != turn or not 1 <= turn <= 5: raise ValueError('History length')
    if h['seed'] != noise_seed(sid, turn): raise ValueError('Unstable seed')
    if h['settings'] != json.loads(json.dumps(SETTINGS.identity()['settings'])): raise ValueError('Settings drift')
    if h.get('intervention') or h.get('attention_output') or h.get('system_prompt'): raise ValueError('Out of scope')

def history_spec(sample, group, turn, hashes):
    h = dict(session_id=sample.session_id, group=group, negative_mode=MODES[group],
             request_key=request_key(sample.session_id, group, turn), seed=noise_seed(sample.session_id, turn),
             instructions=list(sample.instructions[:turn]), image_hashes=hashes,
             protocol=CHAT_PROTOCOL_VERSION, settings=json.loads(json.dumps(SETTINGS.identity()['settings'])))
    validate_request(h); return h

def validate_record(record, h):
    validate_request(h)
    if record['request'] != h: raise ValueError('Result/request mismatch')
    b = record['backend']; turn = len(h['instructions'])
    if b['seed'] != h['seed'] or b['input_hashes'] != h['image_hashes']: raise ValueError('Result identity')
    for name, images, texts in [('positive_trace', list(range(turn)), list(range(1,turn+1))),
                               ('negative_trace', negative_spec(turn,h['negative_mode'])['images'],
                                negative_spec(turn,h['negative_mode'])['instructions'])]:
        trace=b[name]
        for kind in ('vit','vae'):
            if [s['image_index'] for s in trace if s['kind']==kind] != images: raise ValueError(name+' image order')
        if [(s['turn'],s['text']) for s in trace if s.get('role') in ('current','history')] != [(t,h['instructions'][t-1]) for t in texts]:
            raise ValueError(name+' instruction identity')
    if b['audit']['status'] != 'passed': raise ValueError('Tensor audit failed')

def batch_sizes(start=16):
    """Unbounded candidates; stop at measured memory/throughput/backlog limits."""
    n=start
    while True:
        yield n
        n=24 if n==16 else 32 if n==24 else ((n*3//2+7)//8)*8
