"""Worker processes: one judge-backed stage per process, or a persistent GPU metric worker.

Run through scripts/exp1_scoring.py; the runner owns scheduling and retries.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from .common import append_jsonl, read_json, sha256_file, utc, write_json
from .judge import JudgeClient, JudgeError, Ledger


def sanitize(value):
    """JSON-safe copy: numpy scalars to Python, NaN/inf to None, tuples to lists."""
    if hasattr(value, "item") and not isinstance(value, (list, dict, str, bytes)):
        try:
            value = value.item()
        except (ValueError, TypeError):
            value = str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def task_dir(run, task):
    return Path(run) / "tasks" / task


def stage_dir(run, task, stage):
    return task_dir(run, task) / stage


def load_task(run, task):
    manifest = read_json(task_dir(run, task) / "manifest.json")
    for entry in manifest["inputs"]:
        if sha256_file(entry["path"]) != entry["sha256"]:
            raise RuntimeError(f"Input changed since prepare: {entry['path']}")
    return manifest


def make_context(run, task, stage, manifest, config, with_ledger):
    folder = stage_dir(run, task, stage)
    folder.mkdir(parents=True, exist_ok=True)
    ledger = None
    if with_ledger:
        ledger = Ledger(folder / "requests", JudgeClient(config["judge"], run), Path(run) / "blobs")
    ctx = SimpleNamespace(run=Path(run), task=task, stage=stage, stage_dir=folder, manifest=manifest,
                          session=manifest["session"], images=[e["path"] for e in manifest["inputs"]],
                          config=config, sources=Path(config["sources_root"]), models=config["models"],
                          ledger=ledger, detector_failures=[], detector_url=config.get("detector_url"))
    ctx.detector_handler = detector_handler(ctx)
    return ctx


def detector_handler(ctx):
    """GroundingDINO calls from MICE: generous timeout, retries, and no silent empty detections."""
    import requests

    def handler(url, payload):
        session = requests.Session()
        session.trust_env = False
        last = None
        for attempt in range(1, 6):
            try:
                response = session.post(url, json=payload, timeout=600)
                if response.status_code == 200:
                    body = response.json()
                    if body.get("success"):
                        append_jsonl(ctx.stage_dir / "detector-calls.jsonl", {
                            "time": utc(), "objects": payload.get("objects") or payload.get("target_object"),
                            "attempt": attempt, "result_keys": sorted(body.keys())})
                        return body
                    last = f"unsuccessful detector response: {str(body)[:200]}"
                else:
                    last = f"HTTP {response.status_code}"
            except (requests.ConnectionError, requests.Timeout) as exc:
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(min(60, 5 * attempt))
        ctx.detector_failures.append(last)
        raise RuntimeError(f"Detector failed: {last}")

    return handler


def finish(ctx, result, started):
    from .sources import ensure_no_failure

    ensure_no_failure(ctx)
    result = sanitize(result)
    path = write_json(ctx.stage_dir / "result.json", result)
    done = {"task": ctx.task, "stage": ctx.stage, "completed_utc": utc(), "seconds": round(time.time() - started, 3),
            "result_sha256": sha256_file(path), "inputs": [e["sha256"] for e in ctx.manifest["inputs"]]}
    if ctx.ledger is not None:
        done["ledger"] = ctx.ledger.summary()
    error = ctx.stage_dir / "error.json"
    if error.exists():
        error.rename(ctx.stage_dir / f"error-resolved-{int(time.time())}.json")
    write_json(ctx.stage_dir / "done.json", done)
    return done


def record_error(folder, exc, kind=None):
    folder = Path(folder)
    kind = kind or getattr(exc, "kind", "native_error")
    write_json(folder / "error.json", {"kind": kind, "error": f"{type(exc).__name__}: {exc}"[:4000],
                                       "traceback": traceback.format_exc()[-8000:], "time": utc()})
    return kind


def run_judge_stage(run, task, stage):
    """Subprocess entry for MSE judge, MICE, Omni QA and OCCUR IF stages."""
    from . import sources

    config = read_json(Path(run) / "config.json")
    manifest = load_task(run, task)
    dataset = manifest["session"]["dataset"]
    function = {("mse", "judge"): sources.mse_judge, ("mice", "mice"): sources.mice_score,
                ("omni", "qa"): sources.omni_qa, ("occur", "if"): sources.occur_if}[(dataset, stage)]
    started = time.time()
    ctx = make_context(run, task, stage, manifest, config, with_ledger=True)
    try:
        result = function(ctx)
        finish(ctx, result, started)
        return 0
    except JudgeError as exc:
        kind = record_error(ctx.stage_dir, exc)
        return 3 if kind == "fatal_api" else 2
    except Exception as exc:  # noqa: BLE001 - every failure is recorded for the runner
        if ctx.ledger is not None and ctx.ledger.failure:
            record_error(ctx.stage_dir, exc, kind="transport_failure")
        else:
            record_error(ctx.stage_dir, exc)
        return 2


def run_metric_worker(run, batch_file):
    """Persistent GPU worker: loads Omni and OCCUR metric models once, then scores a batch."""
    from . import sources

    config = read_json(Path(run) / "config.json")
    items = read_json(batch_file)
    datasets = {item["dataset"] for item in items}
    control = Path(run) / "control"
    scorers = {}
    try:
        if "omni" in datasets:
            scorers["omni"] = sources.OmniFidelity(Path(config["sources_root"]), config["models"], "cuda:0",
                                                   control / "omni-function-identity.json")
        if "occur" in datasets:
            scorers["occur"] = sources.OccurVisualConsistency(Path(config["sources_root"]), config["models"], "cuda:0",
                                                              control, control)
    except Exception as exc:  # noqa: BLE001
        for item in items:
            record_error(stage_dir(run, item["task"], item["stage"]), exc, kind="metric_model_load")
        return 2
    failures = 0
    for item in items:
        folder = stage_dir(run, item["task"], item["stage"])
        if (folder / "done.json").exists():
            continue
        if (Path(run) / "control" / "STOP").exists():
            break
        started = time.time()
        try:
            manifest = load_task(run, item["task"])
            ctx = make_context(run, item["task"], item["stage"], manifest, config, with_ledger=False)
            write_json(folder / "started.json", {"time": utc(), "pid": os.getpid()})
            finish(ctx, scorers[item["dataset"]](ctx), started)
        except Exception as exc:  # noqa: BLE001
            failures += 1
            record_error(folder, exc)
    return 1 if failures else 0


def main():
    # The optional Hub-kernels plugin visible through the base environment targets Transformers 5;
    # block it before anything imports transformers (exp0 did the same).
    sys.modules["kernels"] = None
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["stage", "metrics"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--task")
    parser.add_argument("--stage")
    parser.add_argument("--batch")
    args = parser.parse_args()
    if args.mode == "stage":
        sys.exit(run_judge_stage(args.run, args.task, args.stage))
    sys.exit(run_metric_worker(args.run, args.batch))


if __name__ == "__main__":
    main()
