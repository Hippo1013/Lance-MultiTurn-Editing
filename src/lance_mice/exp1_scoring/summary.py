"""Native per-benchmark aggregates and within-model paired comparisons.

Benchmarks are reported separately (no cross-benchmark total). Every group is
compared only with its own model's baseline, paired by session, with a
session-level bootstrap interval. Unparseable or unresolved judgements are
listed, never counted as zero.
"""
from __future__ import annotations

import collections
import math
import random
import statistics
from pathlib import Path

from .common import read_json, utc, write_json
from .data import selection_summary

BOOTSTRAP = 5000
SEED = 20261201


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def load_results(run):
    registry = read_json(Path(run) / "tasks.json")
    results = collections.defaultdict(dict)
    stats = collections.defaultdict(lambda: collections.Counter())
    for tid, task in registry["tasks"].items():
        for stage in task["stages"]:
            folder = Path(run) / "tasks" / tid / stage
            if (folder / "done.json").exists():
                results[tid][stage] = read_json(folder / "result.json")
                ledger = read_json(folder / "done.json").get("ledger")
                if ledger:
                    counter = stats[f"{task['group']}/{task['dataset']}/{stage}"]
                    counter["answered_requests"] += ledger.get("answered", 0)
                    for outcome, count in (ledger.get("non_answer_attempts") or {}).items():
                        counter[f"non_answer:{outcome}"] += count
                    for reason, count in (ledger.get("finish_reasons") or {}).items():
                        counter[f"finish:{reason}"] += count
    return registry, results, {k: dict(v) for k, v in sorted(stats.items())}


# ---------------------------------------------------------------- per-session vectors
def mse_vector(result):
    if result.get("unresolved"):
        return None
    vector, consecutive, failed = {}, 0, False
    for t in range(1, 6):
        row = result["turns"].get(str(t)) or result["turns"].get(t)
        if row is None:
            pf = c = s = 0
        else:
            pf, c, s = row["prompt_following"], row["consistency"], row["success"]
        vector[f"turn{t}/success"] = s
        vector[f"turn{t}/prompt_following"] = pf
        vector[f"turn{t}/consistency"] = c
        vector[f"turn{t}/overall"] = math.sqrt(pf * c) if pf is not None and c is not None else None
        vector[f"turn{t}/evaluated"] = int(row is not None)
        if not failed and s == 1:
            consecutive += 1
        else:
            failed = True
    vector["consecutive_successes"] = consecutive
    return vector


def mice_vector(result):
    rows = result["rows"]
    vector = {"IF": mean(r["IF"] for r in rows), "CC": mean(r["CC"] for r in rows), "GA": mean(r["GA"] for r in rows),
              "GA_final": rows[-1]["GA"]}
    for r in rows:
        for key in ("IF", "CC", "GA"):
            vector[f"turn{r['turn']}/{key}"] = r[key]
    return vector


FIDELITY_KEYS = ("LPIPS", "PSNR", "SSIM", "CLIP_I", "FG_LPIPS", "FG_CLIP_I", "BG_LPIPS", "BG_CLIP_I")
WEIGHTED = (("BG_LPIPS", "_BG_Weight"), ("BG_CLIP_I", "_BG_Weight"), ("FG_LPIPS", "_FG_Weight"))


def omni_aggregate(rows):
    """Official multi-turn aggregation: means, region metrics weighted by region fraction."""
    if not rows:
        return {}
    result = {k: mean(r.get(k) for r in rows) for k in FIDELITY_KEYS}
    for key, weight in WEIGHTED:
        pairs = [(r.get(key), r.get(weight)) for r in rows if r.get(key) is not None and r.get(weight) is not None]
        total = sum(w for _, w in pairs)
        result[key] = sum(v * w for v, w in pairs) / total if total else None
    return result


def omni_overall(metrics, qa):
    keys = ("LPIPS", "FG_LPIPS", "BG_LPIPS", "CLIP_I", "FG_CLIP_I", "BG_CLIP_I", "SSIM")
    if qa is None or any(metrics.get(k) is None for k in keys):
        return None
    return (1 - (metrics["LPIPS"] + metrics["FG_LPIPS"] + metrics["BG_LPIPS"]) / 3
            + (metrics["CLIP_I"] + metrics["FG_CLIP_I"] + metrics["BG_CLIP_I"]) / 3 + qa + metrics["SSIM"]) / 4


def omni_vector(fidelity, qa):
    vector = {}
    if fidelity:
        vector.update(omni_aggregate(fidelity["rows"]))
    if qa:
        values = [r["QA"] for r in qa["rows"]]
        vector["QA"] = mean(values) if all(v is not None for v in values) else None
        vector["QA_resolved"] = mean(values)
    if fidelity and qa:
        vector["Overall"] = omni_overall(vector, vector.get("QA"))
    return vector


OCCUR_KEYS = ("S_restore", "S_preserve", "S_VC", "S_preserve_v2", "S_VC_v2", "detection_failed")


def occur_vector(vc, judged):
    vector = {}
    if vc:
        vector.update({k: vc["vc"].get(k) for k in OCCUR_KEYS})
    if judged:
        scores = [r["IF"] for r in judged["rows"]]
        vector["IF_mean"] = mean(scores) if all(s is not None for s in scores) else None
        vector["IF_final"] = scores[-1]
    return vector


# ---------------------------------------------------------------- group aggregates
def mse_group(sessions):
    """compute_score.py summary: per-turn rates over all sessions (missing turns contribute 0)."""
    valid = [v for v in sessions.values() if v is not None]
    def complete_mean(values):
        return mean(values) if all(value is not None for value in values) else None

    rows = []
    for t in range(1, 6):
        rows.append({"turn": t, "success_rate": mean(v[f"turn{t}/success"] for v in valid),
                     "prompt_following": complete_mean([v[f"turn{t}/prompt_following"] for v in valid]),
                     "consistency": complete_mean([v[f"turn{t}/consistency"] for v in valid]),
                     "overall": complete_mean([v[f"turn{t}/overall"] for v in valid]),
                     "valid_turns": sum(v[f"turn{t}/evaluated"] for v in valid)})
    return {"rows": rows, "mean_consecutive_successes": mean(v["consecutive_successes"] for v in valid),
            "sessions": len(valid), "unresolved_sessions": sorted(k for k, v in sessions.items() if v is None)}


def bootstrap_ci(diffs, rng):
    if len(diffs) < 2:
        return None
    n = len(diffs)
    draws = sorted(statistics.fmean(rng.choice(diffs) for _ in range(n)) for _ in range(BOOTSTRAP))
    return [draws[int(0.025 * BOOTSTRAP)], draws[int(0.975 * BOOTSTRAP) - 1]]


def paired(vectors, base, group, sessions=None):
    rng = random.Random(f"{SEED}:{base}:{group}")
    keys = sorted({k for v in vectors.get(group, {}).values() if v for k in v})
    result = {}
    for key in keys:
        diffs = []
        for session, value in vectors.get(group, {}).items():
            if sessions is not None and session not in sessions:
                continue
            reference = (vectors.get(base) or {}).get(session)
            if not value or not reference or value.get(key) is None or reference.get(key) is None:
                continue
            diffs.append(value[key] - reference[key])
        if diffs:
            result[key] = {"mean_difference": statistics.fmean(diffs), "paired_sessions": len(diffs),
                           "positive": sum(d > 0 for d in diffs), "negative": sum(d < 0 for d in diffs),
                           "bootstrap_95ci": bootstrap_ci(diffs, rng)}
    return result


def summarize(run):
    run = Path(run)
    config = read_json(run / "config.json")
    registry, results, judge_stats = load_results(run)
    vectors = collections.defaultdict(lambda: collections.defaultdict(dict))  # dataset -> group -> session -> vector
    omni_rows = collections.defaultdict(lambda: {"fidelity": [], "qa": []})
    occur_categories = {}
    mice_categories = {}
    unresolved = []
    for tid, task in registry["tasks"].items():
        group, dataset, session = task["group"], task["dataset"], task["session"]
        result = results.get(tid, {})
        if dataset == "mse" and "judge" in result:
            vectors["mse"][group][session] = mse_vector(result["judge"])
            if result["judge"].get("unresolved"):
                unresolved.append({"task": tid, "stage": "judge", "reason": "native MSE evaluation error"})
            else:
                for turn, row in result["judge"]["turns"].items():
                    missing = [key for key in ("prompt_following", "consistency") if row[key] is None]
                    if missing:
                        unresolved.append({"task": tid, "stage": "judge", "turn": int(turn),
                                           "reason": "native MSE score field missing", "fields": missing})
        elif dataset == "mice" and "mice" in result:
            vectors["mice"][group][session] = mice_vector(result["mice"])
            mice_categories[session] = result["mice"]["category"]
        elif dataset == "omni" and result:
            vectors["omni"][group][session] = omni_vector(result.get("fidelity"), result.get("qa"))
            if "fidelity" in result:
                omni_rows[group]["fidelity"].extend(result["fidelity"]["rows"])
            if "qa" in result:
                omni_rows[group]["qa"].extend(result["qa"]["rows"])
                for turn in result["qa"]["unresolved_turns"]:
                    unresolved.append({"task": tid, "stage": "qa", "turn": turn, "reason": "verdict not True/False"})
        elif dataset == "occur" and result:
            vectors["occur"][group][session] = occur_vector(result.get("vc"), result.get("if"))
            manifest = read_json(run / "tasks" / tid / "manifest.json")
            occur_categories[session] = manifest["session"]["category"]
            if "if" in result:
                for turn in result["if"]["unresolved_turns"]:
                    unresolved.append({"task": tid, "stage": "if", "turn": turn, "reason": "unparseable 0-3 score"})
    groups = {}
    for group in config["groups"]:
        entry = {}
        if vectors["mse"].get(group):
            entry["mse"] = mse_group(vectors["mse"][group])
        if vectors["mice"].get(group):
            by_category = {}
            for category in ("CM", "CU", None):
                chosen = [v for s, v in vectors["mice"][group].items() if category is None or mice_categories[s] == category]
                by_category[category or "all"] = {k: mean(v[k] for v in chosen) for k in ("IF", "CC", "GA", "GA_final")}
                by_category[category or "all"]["sessions"] = len(chosen)
            entry["mice"] = by_category
        if group in omni_rows and (omni_rows[group]["fidelity"] or omni_rows[group]["qa"]):
            metrics = omni_aggregate(omni_rows[group]["fidelity"])
            qa_values = [r["QA"] for r in omni_rows[group]["qa"]]
            qa = mean(qa_values) if qa_values and all(v is not None for v in qa_values) else None
            entry["omni"] = {"fidelity": metrics, "QA": qa, "QA_resolved_mean": mean(qa_values),
                             "qa_turns": len(qa_values), "fidelity_turns": len(omni_rows[group]["fidelity"]),
                             "Overall": omni_overall(metrics, qa) if len(qa_values) == len(omni_rows[group]["fidelity"]) else None,
                             "Overall_note": "QA by the exp0-approved completion prompt (project QA version)"}
        if vectors["occur"].get(group):
            by_category = {}
            for category in ("A", "B", "C", "D", "E", None):
                chosen = [v for s, v in vectors["occur"][group].items() if category is None or occur_categories[s] == category]
                if chosen:
                    by_category[category or "all"] = {k: mean(v.get(k) for v in chosen)
                                                      for k in OCCUR_KEYS + ("IF_mean", "IF_final")}
                    by_category[category or "all"]["sessions"] = len(chosen)
            entry["occur"] = by_category
        selection = selection_summary(config["groups"][group]) or {}
        entry["selection"] = {k.split("/", 1)[1]: v for k, v in selection.items() if k.startswith(group + "/")}
        groups[group] = entry
    comparisons = {}
    for model, base in config["baselines"].items():
        for group, spec in config["groups"].items():
            if spec["model"] != model or group == base:
                continue
            comparison = {}
            for dataset in ("mse", "mice", "omni", "occur"):
                if vectors[dataset].get(group) and vectors[dataset].get(base):
                    comparison[dataset] = paired(vectors[dataset], base, group)
            cm = {s for s, c in mice_categories.items() if c == "CM"}
            cu = {s for s, c in mice_categories.items() if c == "CU"}
            if vectors["mice"].get(group) and vectors["mice"].get(base):
                comparison["history/mice_cm"] = paired(vectors["mice"], base, group, cm)
                comparison["history/mice_cu"] = paired(vectors["mice"], base, group, cu)
            comparisons[f"{group} vs {base}"] = comparison
    session_vectors = {d: {g: dict(v) for g, v in groups_.items()} for d, groups_ in vectors.items()}
    summary = {"generated_utc": utc(), "groups": groups, "comparisons": comparisons, "unresolved": unresolved,
               "judge_stats": judge_stats,
               "bootstrap": {"resamples": BOOTSTRAP, "seed": SEED, "unit": "session"},
               "notes": ["Scores are not comparable with exp0 (different judge).",
                         "No cross-benchmark total; each benchmark keeps its native aggregation.",
                         "History-dependent subsets: MICE CM / CU; OCCUR is scored on its final revelation turn."]}
    write_json(run / "summary.json", summary)
    write_json(run / "session-vectors.json", session_vectors)
    return summary
