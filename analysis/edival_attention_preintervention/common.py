"""CPU-only EdiVal preintervention analysis; no model/scoring imports."""
from __future__ import annotations
import csv, datetime, gzip, hashlib, json, os
from pathlib import Path
import numpy as np

PROJECT = Path('/home/chs/exp0_attention/Lance-infer-on-EdiVal')
TASK = 'edival_preintervention_20261013_v1'
ROOT = PROJECT / 'outputs/attention_analysis' / TASK
REPORT = PROJECT / 'outputs/attention_reports' / TASK
SOURCE = PROJECT / 'analysis/edival_attention_preintervention'
EXT = PROJECT / 'outputs/attention_analysis/edival_extended_20261010_v1'
SEM = PROJECT / 'outputs/attention_analysis/edival_semantic_20261009_v2'
SCORE = PROJECT / 'outputs/sixrun_20261007/experiment/scoring/edival_chat'
MIGRATION = PROJECT / 'outputs/sixrun_20261007/storage_migration/locations.json'
OBJECTS = ['T1', 'T2', 'T3', 'I0', 'I1', 'I2']
LOW = 1e-6
REPS = 2000
SEED = 20261013
HEAD_STORAGE_ATOL = 6e-8  # one rounding of accepted FP32 step-mean heads
SCALAR_ATOL = 1e-12

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def identity(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False,
                                   allow_nan=False).encode()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, x):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    def clean(v):
        if isinstance(v, np.generic): v = v.item()
        if isinstance(v, float) and not np.isfinite(v): return None
        if isinstance(v, dict): return {k:clean(a) for k,a in v.items()}
        if isinstance(v, (list,tuple)): return [clean(a) for a in v]
        return v
    p.write_text(json.dumps(clean(x), indent=2, ensure_ascii=False, allow_nan=False) + '\n')

def jsonl(path, rows):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, 'wt', encoding='utf8') as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False, allow_nan=False) + '\n')

def table(path, rows, fields=None):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    opener = gzip.open if p.suffix == '.gz' else open
    with opener(p, 'wt', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for row in rows:
            clean = {}
            for k, v in row.items():
                if isinstance(v, np.generic): v = v.item()
                if isinstance(v, float) and not np.isfinite(v): v = None
                if isinstance(v, (dict, list)): v = json.dumps(v, ensure_ascii=False)
                clean[k] = v
            w.writerow(clean)

def save(path, **x):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('wb') as f: np.savez_compressed(f, **x)

def mean(x, axis=0):
    x = np.asarray(x, dtype=np.float64)
    valid = np.isfinite(x); n = valid.sum(axis=axis)
    s = np.where(valid, x, 0).sum(axis=axis)
    return np.divide(s, n, out=np.full(s.shape, np.nan), where=n > 0)

def preference(m):
    """m is [session-turn, layer, head, object], absent objects are NaN.

    All nonlinear operations occur here, before any averaging of sessions.
    E validity requires D>LOW, sum_h D>LOW, b>LOW. True zero m remains valid 0.
    """
    present = np.isfinite(m)
    D = np.nansum(m, axis=-1)
    p = np.divide(m, D[..., None], out=np.full(m.shape, np.nan),
                  where=present & (D[..., None] > LOW))
    layer_D = D.sum(axis=2)
    layer_m = np.nansum(m, axis=2)
    b = np.divide(layer_m, layer_D[..., None], out=np.full(layer_m.shape, np.nan),
                  where=(layer_D[..., None] > LOW))
    valid = np.isfinite(p) & (b[:, :, None, :] > LOW)
    E = np.divide(p, b[:, :, None, :], out=np.full(m.shape, np.nan), where=valid)
    return D, p, b, E, np.isfinite(p), valid

def top4_fraction(x, valid=None):
    """Fractional membership at exact ties, within each layer's 16 heads.

    Positive finite scores only: zero mass and invalid E never create top heads.
    If q tie across the rank-4 boundary and k places remain, each gets k/q.
    Sum is min(4, number of eligible heads). NaNs and zeros receive zero credit.
    """
    good = np.isfinite(x) & (x > 0)
    if valid is not None: good &= valid
    # [n,l,h,o,comparison-head]; exact equality, no arbitrary epsilon tie.
    scores = x[:, :, None, :, :]
    own = x[:, :, :, None, :]
    eligible = good[:, :, None, :, :]
    above = ((scores > own) & eligible).sum(axis=3)
    equal = ((scores == own) & eligible).sum(axis=3)
    return np.where(good, np.clip(np.divide(4-above, equal,
                    out=np.zeros(x.shape), where=equal > 0), 0, 1), 0)
