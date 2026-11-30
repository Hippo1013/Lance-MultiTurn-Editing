"""Sessions, native annotations and generated images for exp1 scoring.

Every native record is rebuilt from the frozen official benchmark copies on
A100 and cross-checked against the 200-session selection manifest, so the
evaluator receives the same fields the official scripts read.
"""
from __future__ import annotations

import json
import re
import tarfile
from pathlib import Path

from .common import read_json, sha256_file, write_json

SOURCE_COMMITS = {
    "mse": "97cd2c5701e694dabcfea320c0cf59893d427fab",      # ByteDance-Seed/VINCIE
    "mice": "26b55829246e1a67fc3c8d522324fee3d49cd954",     # yuxiaooye/Edit-R2
    "omni": "d957aea591d98b7840db6d12a788d624e8b35bc4",     # Young-2000/OmniIIEBench
    "occur": "e3d0eaf927207503bf8b63b9b406e60278cdb3e3",    # implicit-preservation-editing
}
SELECTION_SHA256 = "4a67a97e52877a7173af610b0b8416a2537d966c81e0a56241776f38f9922392"
SUBSET_SHA256 = "df1069e4d22864e1dae4f2bc5f3f6c69e4f42a2c18c4533437d7d8907fb6d8e5"
OMNI_ARCHIVE_SHA256 = "cd752007d491dce72ea080c05cbe373e33293992b8a891e01a9f71028dea1c26"
OMNI_ANNOTATION_SHA256 = "268013e0ef3274e90f7ef1eaaa6e5142c129d1eaaf35b84210a53b238d639282"
SELECTION_DIR = "/home/chs/umm_image_edit/outputs/benchmark_selection_20261129"
DEFAULT_DATA = {
    "selection": f"{SELECTION_DIR}/selected-max5turns-omni50.json",
    "selection_sha256": SELECTION_SHA256,
    "subset": f"{SELECTION_DIR}/first-half-100.json",
    "subset_sha256": SUBSET_SHA256,
    "mse_root": "/home/zecongt/benchmark/MSE-Bench",
    "mice_root": "/home/zecongt/benchmark/MICE-Bench",
    "occur_root": "/home/zecongt/benchmark/OCCUR-Bench/data",
    "omni_archive": "/home/zecongt/benchmark/Omni IIE Bench/multi_turn/multi_turn.tar.gz",
    "omni_assets": f"{SELECTION_DIR}/omni-selected-assets",
}
DATASETS = ("mse", "mice", "occur", "omni")


class InputError(RuntimeError):
    pass


def check(condition, message):
    if not condition:
        raise InputError(message)


def load_samples(data, subset_only=True):
    """Selected samples in subset order (or all 200 for the Omni QA bank)."""
    selection = Path(data["selection"])
    check(sha256_file(selection) == data["selection_sha256"], f"Selection manifest changed: {selection}")
    manifest = read_json(selection)
    samples = {f"{s['dataset']}/{s['id']}": s for s in manifest["samples"]}
    if not subset_only:
        return [samples[k] for k in samples]
    subset = Path(data["subset"])
    check(sha256_file(subset) == data["subset_sha256"], f"Subset manifest changed: {subset}")
    ids = read_json(subset)["session_ids"]
    check(len(ids) == len(set(ids)) and all(i in samples for i in ids), "Subset ids do not match the selection")
    return [samples[i] for i in ids]


def _source_image(sample):
    sources = [x for x in sample["images"] if x.get("role") == "source"]
    check(len(sources) == 1, f"{sample['id']}: expected one source image")
    path = Path(sources[0]["path"])
    check(path.is_file() and sha256_file(path) == sources[0]["sha256"], f"{sample['id']}: source image changed")
    return {"path": str(path), "sha256": sources[0]["sha256"]}


def _mse_native(sample, data, cache):
    if "mse" not in cache:
        cache["mse"] = read_json(Path(data["mse_root"]) / "manifest.json")
    rows = {r["source_row"]: r for r in cache["mse"]["rows"]}
    row = rows.get(sample["source_row"])
    check(row is not None and row["id"] == sample["id"], f"{sample['id']}: MSE row missing")
    check(row["instructions"] == sample["instructions"], f"{sample['id']}: MSE instructions differ")
    check(len(sample["instructions"]) == 5, f"{sample['id']}: MSE native evaluator needs five turns")
    # compute_score.py only reads `context` and `index`; the HF dataset index equals the row number.
    return {"record": {"context": row["instructions"], "index": row["source_row"]},
            "benchmark": {"repo": cache["mse"]["repo"], "revision": cache["mse"]["revision"],
                          "parquet_sha256": cache["mse"]["parquet_sha256"], "row": row["source_row"]}}, []


def _mice_native(sample, data, cache):
    category = sample["category"].lower()
    check(category in ("cm", "cu"), f"{sample['id']}: unknown MICE category")
    key = f"mice-{category}"
    path = Path(data["mice_root"]) / category / "test_metadata.jsonl"
    if key not in cache:
        cache[key] = (sha256_file(path), [json.loads(x) for x in path.read_text().splitlines() if x.strip()])
    digest, rows = cache[key]
    row = rows[sample["source_row"]]
    check(row["instruction"] == sample["instructions"], f"{sample['id']}: MICE instructions differ")
    check(Path(row["image"]).name == Path(_source_image(sample)["path"]).name, f"{sample['id']}: MICE image differs")
    for field in ("task_type", "formatted_instruction", "bg_consistency", "unchanged_objects", "all_objects"):
        check(len(row[field]) == len(sample["instructions"]), f"{sample['id']}: MICE field {field} length")
    return {"category": category.upper(), "row": row,
            "benchmark": {"file": str(path), "sha256": digest, "line": sample["source_row"]}}, []


def _occur_native(sample, data, cache):
    path = Path(data["occur_root"]) / "scenarios" / f"{sample['id']}.json"
    scenario = read_json(path)
    turns = len(sample["instructions"])
    for t, text in enumerate(sample["instructions"], 1):
        check(scenario["scenario"][f"instruction_turn{t}"] == text, f"{sample['id']}: OCCUR instruction {t} differs")
    match = re.match(r"^(\d{4})_s\d+_t(\d+)(?:_v\d+)?$", sample["id"])
    check(match and int(match.group(2)) == turns, f"{sample['id']}: OCCUR turn count")
    truth = scenario.get("ground_truth", {}).get(f"turn{turns}", {})
    check(truth.get("restoration_source_id") == sample.get("restoration_reference_id"),
          f"{sample['id']}: OCCUR restoration reference differs")
    original = Path(data["occur_root"]) / "images" / f"{match.group(1)}_turn0.png"
    check(sha256_file(original) == _source_image(sample)["sha256"], f"{sample['id']}: OCCUR original differs")
    return {"scenario": scenario, "scenario_file": str(path), "scenario_sha256": sha256_file(path),
            "original_image": str(original)}, []


def omni_records(data, run_root):
    """multi_turn.json from the frozen official archive, extracted once per run."""
    target = Path(run_root) / "inputs" / "omni" / "multi_turn.json"
    if not target.exists():
        archive = Path(data["omni_archive"])
        check(sha256_file(archive) == OMNI_ARCHIVE_SHA256, "Omni archive changed")
        with tarfile.open(archive) as handle:
            member = handle.extractfile("./multi_turn/multi_turn.json")
            content = member.read()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    check(sha256_file(target) == OMNI_ANNOTATION_SHA256, "Omni annotation changed")
    return read_json(target)


def _omni_native(sample, data, cache, run_root):
    if "omni" not in cache:
        cache["omni"] = omni_records(data, run_root)
    track, source, base = [x.strip() for x in sample["source_row"].split("/")]
    prefix = f"{track}/{source}/{base}_"
    records = [r for r in cache["omni"] if r["modified_image_path"].startswith(prefix)
               and re.fullmatch(r"\d+\.png", r["modified_image_path"][len(prefix):])]
    records.sort(key=lambda r: int(r["level"]))
    check([r["modification_text"] for r in records] == sample["instructions"], f"{sample['id']}: Omni texts differ")
    check([int(r["level"]) for r in records] == list(range(1, len(records) + 1)), f"{sample['id']}: Omni levels")
    assets = []
    root = Path(data["omni_assets"])
    official = sample.get("official_assets") or {}
    for record in records:
        for key in ("modified_image_path", "target_mask_path"):
            relative = record[key]
            path = root / relative
            expected = (official.get(relative) or {}).get("sha256")
            check(path.is_file() and expected and sha256_file(path) == expected, f"{sample['id']}: asset {relative}")
            assets.append({"official_path": relative, "path": str(path), "sha256": expected})
    return {"records": records}, assets


def build_session(sample, data, cache, run_root):
    dataset = sample["dataset"]
    check(dataset in DATASETS, f"Unknown dataset {dataset}")
    if dataset == "mse":
        native, assets = _mse_native(sample, data, cache)
    elif dataset == "mice":
        native, assets = _mice_native(sample, data, cache)
    elif dataset == "occur":
        native, assets = _occur_native(sample, data, cache)
    else:
        native, assets = _omni_native(sample, data, cache, run_root)
    return {"dataset": dataset, "id": sample["id"], "session_id": f"{dataset}/{sample['id']}",
            "category": sample.get("category"), "turns": len(sample["instructions"]),
            "instructions": sample["instructions"], "source_image": _source_image(sample),
            "native": native, "assets": assets}


def build_sessions(data, run_root, subset_only=True):
    cache = {}
    return [build_session(s, data, cache, run_root) for s in load_samples(data, subset_only)]


def generated_images(group, spec, session, verify_pixels=True):
    """Paths and identities of a group's generated turns, cross-checked with the inference record."""
    folder = Path(spec["run"]) / "results" / group / session["dataset"] / session["id"]
    images = []
    for t in range(1, session["turns"] + 1):
        png, record_path = folder / f"turn_{t}.png", folder / f"turn_{t}.json"
        if not (png.is_file() and record_path.is_file()):
            return None
        record = read_json(record_path)
        check(record.get("session_id") == session["session_id"] and record.get("turn") == t
              and record.get("group") == group, f"{group}/{session['session_id']} turn {t}: record identity")
        entry = {"turn": t, "path": str(png), "sha256": sha256_file(png), "output_hash": record.get("output_hash")}
        if verify_pixels:
            from PIL import Image
            from .common import image_hash

            with Image.open(png) as image:
                check(image_hash(image) == record.get("output_hash"), f"{group}/{session['session_id']} turn {t}: pixels")
        images.append(entry)
    return images


def inference_status(spec):
    path = Path(spec["run"]) / "validation.json"
    if not path.exists():
        return {"status": "missing", "path": str(path)}
    value = read_json(path)
    return {"status": value.get("status"), "path": str(path), "sha256": sha256_file(path),
            "checked_turns": value.get("checked_turns"), "expected_turns": value.get("expected_turns")}


def selection_summary(spec):
    """VLM selection statistics as reported by the inference run (Lance and BAGEL name the field differently)."""
    path = Path(spec["run"]) / "validation.json"
    if not path.exists():
        return None
    value = read_json(path)
    return value.get("selection_summary") or value.get("selection_by_group_and_source")


def write_sessions(path, sessions):
    write_json(path, {"sessions": sessions})
