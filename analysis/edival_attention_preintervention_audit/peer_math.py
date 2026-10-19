"""Independent CPU implementation of the user contract, written before bundle arrival.

Imports only numpy/stdlib, never the main or historical analysis functions.
Objects are T1..T3 and each spatial ViT/VAE group. Combined I0..I2 are
additional reporting views and MUST NOT be counted a second time in D.
All axes and head identities are zero based. NaN denotes masked/absent.
"""
from __future__ import annotations

import hashlib
import numpy as np

LOW = 1e-6
BASE_OBJECTS = ("T1", "T2", "T3", "I0_vit", "I0_vae", "I1_vit", "I1_vae", "I2_vit", "I2_vae")
OBJECTS = BASE_OBJECTS + ("I0", "I1", "I2")


def finite_mean(values, axis=0, weights=None):
    a = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(a)
    w = np.ones_like(a) if weights is None else np.broadcast_to(weights, a.shape)
    valid &= np.isfinite(w) & (w > 0)
    n = np.sum(np.where(valid, w, 0.0), axis=axis)
    s = np.sum(np.where(valid, a, 0.0) * np.where(valid, w, 0.0), axis=axis)
    mean = np.full(np.shape(s), np.nan, dtype=np.float64)
    np.divide(s, n, out=mean, where=n > 0)
    return mean, n


def safe_fraction(numerator, denominator, threshold=LOW):
    a, b = np.broadcast_arrays(np.asarray(numerator, float), np.asarray(denominator, float))
    good = np.isfinite(a) & np.isfinite(b) & (b > threshold)
    out = np.full(a.shape, np.nan)
    np.divide(a, b, out=out, where=good)
    return out


def present_objects(turn):
    if turn not in (1, 2, 3):
        raise ValueError("turn must be 1, 2, or 3")
    return np.array([int(o[1]) <= turn if o.startswith("T") else int(o[1]) < turn for o in OBJECTS])


def expand_images(base):
    """Append combined image masses without altering primitive object values."""
    a = np.asarray(base, float)
    if a.shape[-1] != len(BASE_OBJECTS):
        raise ValueError("incorrect primitive object axis")
    return np.concatenate([a] + [(a[..., 3 + 2*i] + a[..., 4 + 2*i])[..., None] for i in range(3)], axis=-1)


def preference(step_mean_base, turn):
    """For each session: step mean -> D -> p -> layer reference b -> E.

    Input is [layer, head, primitive object], already averaged over steps.
    Denominator sums ONLY present primitive objects; never target/markers.
    True zero m remains zero p/E when its denominators are valid.
    """
    a = np.asarray(step_mean_base, dtype=np.float64)
    if a.ndim != 3 or a.shape[-1] != len(BASE_OBJECTS):
        raise ValueError("expected [layer, head, 9]")
    mask = present_objects(turn)[:len(BASE_OBJECTS)]
    if not np.isfinite(a[..., mask]).all() or (a[..., mask] < 0).any():
        raise ValueError("present mass must be finite and nonnegative")
    # Absence is not equivalent to zero mass; it is excluded from D explicitly.
    d = a[..., mask].sum(axis=-1)
    m = expand_images(a)
    m[..., ~present_objects(turn)] = np.nan
    p = safe_fraction(m, d[..., None])
    layer_d = d.sum(axis=1)
    b = safe_fraction(m.sum(axis=1), layer_d[:, None])
    e = safe_fraction(p, b[:, None, :])
    return {"mass": m, "D": d, "p": p, "b": b, "E": e,
            "valid_p": np.isfinite(p), "valid_E": np.isfinite(e),
            "E_gt_1": np.where(np.isfinite(e), (e > 1).astype(float), np.nan)}


def summarize_steps(step_mass_base, token_counts, turn):
    a = np.asarray(step_mass_base, dtype=float)
    if a.ndim != 4 or a.shape[-1] != len(BASE_OBJECTS):
        raise ValueError("expected [step, layer, head, 9]")
    present = present_objects(turn)[:len(BASE_OBJECTS)]
    if not np.isfinite(a[..., present]).all():
        raise ValueError("missing present mass is an invalid observation")
    # Uniform 30 x 36 x 16 mean; no mass weights and no pooled ratio.
    m = np.mean(a[..., present], axis=(0, 1, 2))
    scalar_base = np.full(len(BASE_OBJECTS), np.nan)
    scalar_base[present] = m
    scalar = expand_images(scalar_base)
    counts = np.asarray(token_counts, float)
    if counts.shape != (len(BASE_OBJECTS),):
        raise ValueError("token count axis mismatch")
    density_base = np.full(a.shape[-1], np.nan)
    density_base[present] = scalar_base[present] / counts[present]
    head_base = np.full(a.shape[1:], np.nan)
    head_base[..., present] = np.mean(a[..., present], axis=0)
    out = preference(head_base, turn)
    out.update(scalar_mass=scalar, primitive_per_token=density_base, token_counts=counts)
    return out


def topk_membership(values, k=4):
    """Rank the penultimate head axis, descending then ascending head index.

    Only positive, finite scores may be nominated (up to k). A wholly zero
    or wholly invalid layer/object has no ranking trial. Invalid heads are
    masked separately. Exact ties at the cutoff are reported, not hidden.
    Equal positive scores can produce arbitrary stable-index nomination;
    callers must disclose its frequency before interpreting head preference.
    """
    a = np.asarray(values, float)
    if a.ndim < 2 or k < 1:
        raise ValueError("head/object axes or k invalid")
    rows = np.moveaxis(a, -2, -1)
    good = np.isfinite(rows)
    positive = good & (rows > 0)
    any_positive = positive.any(axis=-1)
    order = np.argsort(np.where(positive, -rows, np.inf), axis=-1, kind="stable")
    chosen = np.zeros(rows.shape, bool)
    for rank in range(min(k, rows.shape[-1])):
        ids = order[..., rank:rank+1]
        is_positive = np.take_along_axis(positive, ids, axis=-1)
        np.put_along_axis(chosen, ids, is_positive, axis=-1)
    ordered = np.take_along_axis(rows, order, axis=-1)
    enough = positive.sum(axis=-1) >= k
    ties = np.zeros(any_positive.shape, bool)
    if rows.shape[-1] > k:
        ties = enough & (ordered[..., k-1] > 0) & (ordered[..., k-1] == ordered[..., k])
    trials = good & any_positive[..., None]
    hits = np.where(trials, chosen.astype(float), np.nan)
    return {"membership": np.moveaxis(hits, -1, -2), "cutoff_tie": ties,
            "ranking_valid": any_positive, "positive_heads": positive.sum(axis=-1)}


def head_summary(session_values):
    """Equal-session head means, counts and top4 frequency across 16 heads."""
    a = np.asarray(session_values, float)
    mean, n = finite_mean(a, axis=0)
    top = topk_membership(a)
    freq, top_n = finite_mean(top["membership"], axis=0)
    return {"mean": mean, "n": n, "top4_frequency": freq, "top4_n": top_n,
            "cutoff_tie_n": top["cutoff_tie"].sum(axis=0),
            "ranking_valid_n": top["ranking_valid"].sum(axis=0)}


def fixed_heads(exploration_mean, k=4):
    """Global layer/head top k; positive finite means; stable flat id tie rule."""
    a = np.asarray(exploration_mean, float)
    if a.ndim != 3:
        raise ValueError("expected [layer, head, object]")
    out = {}
    for obj in range(a.shape[-1]):
        vals = a[..., obj].ravel()
        eligible = np.flatnonzero(np.isfinite(vals) & (vals > 0))
        ordered = eligible[np.argsort(-vals[eligible], kind="stable")]
        if len(ordered) < k:
            out[obj] = {"status": "insufficient_positive_heads", "heads": []}
            continue
        out[obj] = {"status": "ok", "heads": [[int(i // a.shape[1]), int(i % a.shape[1])] for i in ordered[:k]],
                    "cutoff_tie": bool(len(ordered) > k and vals[ordered[k-1]] == vals[ordered[k]])}
    return out


def verify_fixed_heads(frozen, exploration_mean, k=4):
    expected = fixed_heads(exploration_mean, k)
    for obj, row in expected.items():
        if frozen[str(obj)] != row:
            raise ValueError(f"frozen heads mismatch for object {obj}")
    return True


def validate_split(source_rows, design):
    groups = {}
    for row in source_rows:
        sid, group = row["session_id"], row["input_hashes"][0]
        if sid in groups and groups[sid] != group:
            raise ValueError("session original RGB identity changed")
        groups[sid] = group
    if len(groups) != 572 or len(set(groups.values())) != 570:
        raise ValueError("expected 572 sessions in 570 original image groups")
    ranking = sorted(set(groups.values()), key=lambda h: hashlib.sha256(("edival_extended_20261010_v1" + h).encode()).hexdigest())
    exploration = set(ranking[:285])
    expected = {sid: {"cluster": group, "split": "exploration" if group in exploration else "confirmation"} for sid, group in groups.items()}
    if design["split"] != expected:
        raise ValueError("existing split identity/ranking mismatch")
    return expected


def pair_if(attention_rows, official_rows):
    """Bundle adapter contract: full rows, explicit status, exact RGB binding.

    Never derive scores from filenames, sample scores, or missing fields.
    Adapter on bundle arrival must supply normalized row schemas documented
    in README. Every existing pairing must agree on session fingerprint,
    generated RGB hash and entire input RGB history, or abort the audit.
    """
    expected = {(r["session_id"], int(r["generation_turn"])): r for r in attention_rows}
    if len(expected) != len(attention_rows):
        raise ValueError("duplicate attention identity")
    official = {}
    for row in official_rows:
        key = (row["session_id"], int(row["generation_turn"]))
        if key in official or key not in expected:
            raise ValueError("duplicate or unknown official identity")
        official[key] = row
    paired = []
    for key, attn in sorted(expected.items()):
        row = official.get(key)
        if row is None:
            paired.append({"session_id": key[0], "generation_turn": key[1], "status": "missing", "IF": None})
            continue
        for field in ("output_hash", "input_hashes", "session_fingerprint"):
            if field not in row or row[field] != attn[field]:
                raise ValueError(f"official/attention identity mismatch: {key}, {field}")
        status = row["status"]
        if status not in ("valid", "invalid", "missing", "pending_review"):
            raise ValueError("unknown official status")
        score = row.get("IF")
        if status == "valid":
            if isinstance(score, bool) or score not in (0, 1):
                raise ValueError("valid official IF must be exactly 0 or 1")
        elif score is not None:
            raise ValueError("unresolved status must not fabricate a score")
        paired.append({"session_id": key[0], "generation_turn": key[1], "status": status, "IF": score})
    return paired


def group_comparison(values, labels, weights=None):
    """Session means for IF=0/1 and success-minus-failure, common weights."""
    a = np.asarray(values, float)
    labels = np.asarray(labels, float)
    if labels.ndim != a.ndim:
        labels = labels.reshape(labels.shape + (1,) * (a.ndim-labels.ndim))
    labels = np.broadcast_to(labels, a.shape)
    w = np.ones(a.shape[0], float) if weights is None else np.asarray(weights, float)
    w = w.reshape((len(w),) + (1,) * (a.ndim-1))
    out, ns = [], []
    for score in (0, 1):
        mean, n = finite_mean(a, axis=0, weights=np.where(labels == score, w, 0))
        out.append(mean); ns.append(n)
    return {"failure": out[0], "success": out[1], "difference": out[1]-out[0],
            "failure_n": ns[0], "success_n": ns[1]}


def cluster_bootstrap(values, labels, groups, seed, reps=2000, draws=None):
    """Resample original image groups once per replicate for all groups/metrics.

    Repeated-image sessions each keep unit weight per occurrence of their
    original group; NEVER average a group's sessions before the IF means.
    Draw matrices contain sorted-unique group indices, shape [reps, K].
    Passing main draw indices permits exact random-sequence reproduction.
    """
    a = np.asarray(values, float)
    groups = np.asarray(groups, str)
    if len(groups) != a.shape[0]:
        raise ValueError("session/group axis mismatch")
    unique, session_group = np.unique(groups, return_inverse=True)
    k = len(unique)
    if not k or reps < 1:
        raise ValueError("empty groups or replicate count")
    rng = np.random.default_rng(seed)
    if draws is not None:
        draws = np.asarray(draws)
        if draws.shape != (reps, k) or not np.issubdtype(draws.dtype, np.integer) or (draws < 0).any() or (draws >= k).any():
            raise ValueError("invalid bootstrap draw indices")
    rows = []
    for rep in range(reps):
        selected = rng.integers(0, k, size=k) if draws is None else draws[rep]
        multiplicity = np.bincount(selected, minlength=k)
        rows.append(group_comparison(a, labels, multiplicity[session_group]))
    samples = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    bounds = {}
    for key in ("failure", "success", "difference"):
        x = samples[key]
        # Explicit per-position valid replicate count; no NaN-as-zero CI.
        bounds[key] = {"valid_reps": np.isfinite(x).sum(axis=0), "percentiles": np.nanpercentile(x, [2.5, 97.5], axis=0)}
    return {"group_order": unique, "samples": samples, "bounds": bounds,
            "point": group_comparison(a, labels), "seed": seed, "reps": reps}
