from __future__ import annotations
import contextlib
from functools import lru_cache
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

PROJECT = Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal')
SOURCE = Path(__file__).resolve().parents[2]
RUN = 'edival_global_t3_a2_v1_effects_v1'
DEFAULT_OUTPUT = PROJECT / 'outputs/intervention_effects' / RUN
CONDITIONS = ('T1_a2', 'T2_a2', 'T1_T2_a2', 'T3_a2', 'I0_a2', 'I1_a2', 'I2_a2')
CC_KEYS = ('object_dinov3_consistency_mean', 'background_dinov3_consistency',
           'object_l1_consistency_mean', 'background_l1_consistency')
REVISION = '96d34b00d7ea2dc3de90f2bb01f292f6dec6294a'


def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def actual(path):
    path=Path(path)
    mirror=os.environ.get('EFFECTS_MIRROR_ROOT')
    if mirror and str(path).startswith(str(PROJECT)+'/'):
        candidate=Path(mirror)/path.relative_to(PROJECT)
        if candidate.exists():return candidate
    return path

def read(path): return json.loads(actual(path).read_text())
def sha(path):
    with actual(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write(path, value, *, replace=False):
    """Atomic create-only publication, or explicit replacement of progress only."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        if replace: os.replace(name, path)
        else: os.link(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)


def check(path, expected):
    actual = sha(path)
    if actual != expected: raise ValueError(f'Changed input: {path}: {actual} != {expected}')
    return actual


def bound(path): return dict(path=str(path), sha256=sha(path))
def image_bound(path):
    from PIL import Image
    with Image.open(path) as im:
        im.load(); im = im.convert('RGB')
        if im.size != (512, 512): raise ValueError(f'Image size differs: {path}')
        rgb = hashlib.sha256(f'RGB:{im.width}:{im.height}:'.encode() + im.tobytes()).hexdigest()
    return dict(**bound(path), pixel_sha256=rgb)


def localize(path, mapping):
    for old, new in sorted(mapping.items(), key=lambda x: -len(x[0])):
        if path == old or path.startswith(old + '/'): return Path(new + path[len(old):])
    return Path(path)


def filename(record): return f"{record['sid']}__{record['condition']}.json"
def result_path(root, stage, record): return Path(root) / 'stages' / stage / filename(record)

def manifest(root):
    m = read(Path(root) / 'manifest.json')
    if m['protocol'] != 'edival-intervention-effects-v1': raise ValueError('Wrong analysis protocol')
    binding=Path(root)/'runtime_bindings'/f'{SOURCE.name}.json'
    expected=m['runtime_files']
    if binding.exists():
        revision=read(binding)
        check(Path(root)/'manifest.json',revision['manifest_sha256'])
        if revision['runtime_root']!=str(SOURCE):raise ValueError('Runtime root identity differs')
        expected=revision['runtime_files']
    for rel, digest in expected.items(): check(SOURCE / rel, digest)
    return m


def records_for(m, shard=None, pilot=False):
    rows = m['records'] if shard is None else [r for r in m['records'] if r['shard'] == shard]
    return [r for r in rows if not pilot or r['sid'] in m['pilot_sessions']]


def check_record(r):
    for key in ('original', 'previous', 'native', 'target', 'generation_receipt'):
        check(r[key]['path'], r[key]['sha256'])


@contextlib.contextmanager
def lock(root, key):
    p = Path(root) / 'locks' / (hashlib.sha256(key.encode()).hexdigest() + '.lock')
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def serialize_output(result):
    x = result.outputs[0]
    return dict(response=x.text, backend_request_id=getattr(result,'request_id',None), prompt_token_ids=list(result.prompt_token_ids),
                output_token_ids=list(x.token_ids), finish_reason=x.finish_reason)


def response_object(value):
    from types import SimpleNamespace
    return SimpleNamespace(prompt_token_ids=value['prompt_token_ids'],
        outputs=[SimpleNamespace(text=value['response'], token_ids=value['output_token_ids'],
                                 finish_reason=value['finish_reason'])])


@lru_cache(maxsize=1)
def runtime_identity():
    files={str(p.relative_to(SOURCE)):sha(p) for p in sorted((SOURCE/'analysis/edival_intervention_effects').glob('*.py'))}
    for rel in ('scripts/analyze_intervention_effects.py','scripts/edival_scoring.py'):files[rel]=sha(SOURCE/rel)
    return dict(runtime_root=str(SOURCE),files_sha256=identity(files))
