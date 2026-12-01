"""exp1 scoring run: init, prepare, QA bank, scheduling, status and validation."""
from __future__ import annotations

import collections
import os
import signal
import subprocess
import threading
import time
import traceback
from pathlib import Path

from .common import REPO, canonical, digest, file_lock, read_json, sha256_file, utc, write_json
from .data import DEFAULT_DATA, SOURCE_COMMITS, build_sessions, generated_images, inference_status
from .judge import DEFAULT_JUDGE
from .sources import GPU_STAGES, JUDGE_STAGES, STAGES

ROOT = "/home/chs/umm_image_edit"
LANCE_RUN = f"{ROOT}/outputs/exp1_lance_20261130_first_half100_v1"
BAGEL_RUN = f"{ROOT}/outputs/exp1_bagel_first_half100_v1"
DEFAULT_GROUPS = {
    **{g: {"model": "lance", "run": LANCE_RUN} for g in
       ("L-base", "L-vit-a1.2", "L-vit-a1.5", "L-vit-a2", "L-both-a1.2", "L-both-a1.5", "L-both-a2")},
    **{g: {"model": "bagel", "run": BAGEL_RUN} for g in
       ("B-base", "B-vit-a1.2", "B-vit-a1.5", "B-vit-a2", "B-both-a1.2", "B-both-a1.5", "B-both-a2")},
}
BASELINES = {"lance": "L-base", "bagel": "B-base"}
NATIVE_MODELS = "/home/zecongt/models/native-evaluation"
OCCUR_MODELS = "/home/zecongt/models/occur-evaluation"
DEFAULT_MODELS = {
    "clip-b32": f"{NATIVE_MODELS}/clip-b32",
    "dinov3-l16": f"{NATIVE_MODELS}/dinov3-l16",
    "bert-base-uncased": f"{NATIVE_MODELS}/bert-base-uncased",
    "groundingdino-swint": f"{NATIVE_MODELS}/groundingdino_swint_ogc.pth",
    "openai-clip-b32": f"{NATIVE_MODELS}/openai-clip/ViT-B-32.pt",
    "vgg16": f"{NATIVE_MODELS}/torch/hub/checkpoints/vgg16-397923af.pth",
    "native-torch-home": f"{NATIVE_MODELS}/torch",
    "yolov8l-worldv2": f"{OCCUR_MODELS}/yolov8l-worldv2.pt",
    "sam-vit-h": f"{OCCUR_MODELS}/sam_vit_h_4b8939.pth",
    "alexnet": f"{OCCUR_MODELS}/torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
    "occur-torch-home": f"{OCCUR_MODELS}/torch",
}
# Single-file weights with their verified SHA-256 (HF snapshots are checked by file list below).
MODEL_SHA256 = {
    "groundingdino-swint": "3b3ca2563c77c69f651d7bd133e97139c186df06231157a64c507099c52bc799",
    "openai-clip-b32": "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
    "vgg16": "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
    "yolov8l-worldv2": "276b618c2f04e6e08e32f085b3c0e8baf2dbffa46af5119b888423e859a6ee01",
    "sam-vit-h": "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e",
    "alexnet": "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
}
ENVS = {
    "python": f"{ROOT}/envs/quality-native-metrics/bin/python",
    "addons": f"{ROOT}/envs/exp1-scoring-addons",
    # Same CUDA forward-compatibility libraries as the exp1 Lance worker (driver 550 with cu130 Torch).
    "ld_library_path": [f"{ROOT}/tools/cuda-compat/compat", f"{ROOT}/envs/quality-judge/lib"],
}


def default_config(run, groups=None):
    return {
        "schema": "exp1-scoring-config-v1",
        "run": str(run),
        "created_utc": utc(),
        "data": dict(DEFAULT_DATA),
        "groups": {g: DEFAULT_GROUPS[g] for g in (groups or DEFAULT_GROUPS)},
        "baselines": dict(BASELINES),
        "sources_root": f"{ROOT}/upstream/native-evaluator-sources",
        "source_commits": dict(SOURCE_COMMITS),
        "models": dict(DEFAULT_MODELS),
        "envs": dict(ENVS),
        "judge": dict(DEFAULT_JUDGE),
        "omni_qa_generation_model": "qwen3.8-27b",
        "metric_gpu_uuid": None,
        "detector_port": 38591,
        "detector_url": "http://127.0.0.1:38591",
        "sessions_filter": None,
        "require_inference_validation": True,
    }


# ------------------------------------------------------------------ prepare
def git_head(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def source_lock(config):
    root = Path(config["sources_root"])
    lock = {}
    for name, commit in config["source_commits"].items():
        head = git_head(root / name)
        if head != commit:
            raise RuntimeError(f"Upstream {name} at {head}, expected {commit}")
        status = subprocess.check_output(["git", "-C", str(root / name), "status", "--porcelain", "--untracked-files=no"],
                                         text=True).strip()
        if status:
            raise RuntimeError(f"Upstream {name} has local modifications")
        lock[name] = {"commit": head, "py_files": {
            str(p.relative_to(root / name)): sha256_file(p) for p in sorted((root / name).rglob("*.py"))
            if ".git" not in p.parts and "__pycache__" not in p.parts}}
    for name in ("clip", "groundingdino"):
        lock[name] = {"commit": git_head(root / name)}
    return lock


def model_lock(config):
    lock = {}
    for name, path in config["models"].items():
        path = Path(path)
        if not path.exists():
            raise RuntimeError(f"Model asset missing: {name} {path}")
        if path.is_file():
            digest_value = sha256_file(path)
            expected = MODEL_SHA256.get(name)
            if expected and digest_value != expected:
                raise RuntimeError(f"Model {name} SHA-256 {digest_value} != {expected}")
            lock[name] = {"path": str(path), "sha256": digest_value, "bytes": path.stat().st_size}
        else:
            lock[name] = {"path": str(path), "files": {str(p.relative_to(path)): p.stat().st_size
                                                       for p in sorted(path.rglob("*")) if p.is_file()}}
    return lock


def add_group(run, name, model, inference_run):
    """Append a new group (e.g. the later VAE-only groups) without touching anything already frozen."""
    run = Path(run)
    if model not in BASELINES:
        raise RuntimeError(f"Unknown model {model}; expected one of {sorted(BASELINES)}")
    with file_lock(run / "control" / "prepare.lock"):
        config = read_json(run / "config.json")
        if name in config["groups"]:
            raise RuntimeError(f"Group {name} already configured")
        config["groups"][name] = {"model": model, "run": str(inference_run)}
        write_json(run / "config.json", config)
        record = {"time": utc(), "added_group": name, "model": model, "run": str(inference_run),
                  "config_sha256": sha256_file(run / "config.json")}
        frozen = run / "frozen.json"
        if frozen.exists():
            state = read_json(frozen)
            state.setdefault("config_history", []).append({"previous_sha256": state["config_sha256"], **record})
            state["config_sha256"] = record["config_sha256"]
            write_json(frozen, state)
        from .common import append_jsonl

        append_jsonl(run / "config-changes.jsonl", record)
    return record


def task_id(group, session):
    return f"{group}/{session['dataset']}/{session['id']}"


def prepare(run, verify_pixels=True):
    run = Path(run)
    config = read_json(run / "config.json")
    with file_lock(run / "control" / "prepare.lock"):
        frozen = run / "frozen.json"
        if frozen.exists():
            state = read_json(frozen)
            sessions = read_json(run / "sessions.json")["sessions"]
        else:
            sessions = build_sessions(config["data"], run)
            if config.get("sessions_filter"):
                wanted = set(config["sessions_filter"])
                sessions = [s for s in sessions if s["session_id"] in wanted]
                if len(sessions) != len(wanted):
                    raise RuntimeError("sessions_filter names sessions outside the subset")
            write_json(run / "sessions.json", {"sessions": sessions})
            state = {"frozen_utc": utc(), "config_sha256": sha256_file(run / "config.json"),
                     "sessions_sha256": sha256_file(run / "sessions.json"), "sources": source_lock(config),
                     "models": model_lock(config), "code_commit": _code_commit()}
            write_json(frozen, state)
        if sha256_file(run / "config.json") != state["config_sha256"]:
            raise RuntimeError("config.json changed after the run was frozen")
        registry_path = run / "tasks.json"
        registry = read_json(registry_path) if registry_path.exists() else {"tasks": {}, "groups": {}}
        added = 0
        for group, spec in config["groups"].items():
            inference = inference_status(spec)
            if config.get("require_inference_validation", True) and inference["status"] != "passed":
                registry["groups"][group] = {"state": "waiting_for_inference", "inference": inference}
                continue
            missing = []
            for session in sessions:
                tid = task_id(group, session)
                if tid in registry["tasks"]:
                    continue
                images = generated_images(group, spec, session, verify_pixels=verify_pixels)
                if images is None:
                    missing.append(session["session_id"])
                    continue
                inputs = [{"turn": 0, **session["source_image"]}] + [
                    {"turn": e["turn"], "path": e["path"], "sha256": e["sha256"], "output_hash": e["output_hash"]}
                    for e in images]
                manifest = {"schema": "exp1-scoring-task-v1", "task": tid, "group": group, "model": spec["model"],
                            "session": session, "inputs": inputs, "inference": inference,
                            "stages": list(STAGES[session["dataset"]]), "prepared_utc": utc()}
                path = run / "tasks" / tid / "manifest.json"
                if path.exists() and canonical(read_json(path)["inputs"]) != canonical(inputs):
                    raise RuntimeError(f"Existing task inputs changed: {tid}")
                write_json(path, manifest)
                registry["tasks"][tid] = {"group": group, "dataset": session["dataset"], "session": session["session_id"],
                                          "turns": session["turns"], "stages": manifest["stages"],
                                          "manifest_sha256": sha256_file(path)}
                added += 1
            registry["groups"][group] = {"state": "prepared" if not missing else "partial", "inference": inference,
                                         "missing_sessions": missing}
        write_json(registry_path, registry)
    return {"tasks": len(registry["tasks"]), "added": added,
            "groups": {g: v["state"] for g, v in registry["groups"].items()}}


def _code_commit():
    try:
        head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain", "--", "src/lance_mice/exp1_scoring",
                                         "scripts/exp1_scoring.py"], text=True, stderr=subprocess.DEVNULL).strip()
        return {"commit": head, "dirty": bool(dirty)}
    except (OSError, subprocess.CalledProcessError):
        return None


# ------------------------------------------------------------------ Omni QA bank
def qa_bank(run, scope="subset"):
    """Generate the Omni QA pairs once (official QA_generation.py) and freeze them."""
    from types import SimpleNamespace

    from .judge import JudgeClient, Ledger
    from .sources import omni_qa_generate

    run = Path(run)
    config = read_json(run / "config.json")
    bank_dir = run / "qa-bank"
    if (bank_dir / "bank.json").exists():
        return {"status": "frozen", "entries": len(read_json(bank_dir / "bank.json")["entries"])}
    if scope == "subset":
        sessions = [s for s in read_json(run / "sessions.json")["sessions"] if s["dataset"] == "omni"]
    else:
        sessions = [s for s in build_sessions(config["data"], run, subset_only=False) if s["dataset"] == "omni"]
    entries, failures = {}, []
    qa_model = config.get("omni_qa_generation_model", config["judge"]["model"])
    qa_config = {**config, "judge": {**config["judge"], "model": qa_model}}
    client = JudgeClient(qa_config["judge"], run)
    for session in sessions:
        for t, instruction in enumerate(session["instructions"], 1):
            key = f"{session['session_id']}#{t}"
            folder = bank_dir / "items" / digest(key)[:16]
            if (folder / "qa.json").exists():
                entries[key] = read_json(folder / "qa.json")
                continue
            ctx = SimpleNamespace(sources=Path(config["sources_root"]), config=qa_config, stage_dir=folder,
                                  ledger=Ledger(folder / "requests", client, run / "blobs"), detector_failures=[])
            folder.mkdir(parents=True, exist_ok=True)
            try:
                qa = omni_qa_generate(ctx, instruction, key)
            except Exception as exc:  # noqa: BLE001
                failures.append({"key": key, "error": str(exc)})
                if (run / "control" / "FATAL_API").exists():
                    break
                continue
            if not isinstance(qa, list) or not 1 <= len(qa) <= 3 or not all(
                    isinstance(x, dict) and "question" in x and "correct_answer" in x for x in qa):
                failures.append({"key": key, "error": "native generation returned no valid QA list", "value": qa})
                continue
            entry = {"instruction": instruction, "qa_pairs": qa, "requests": str(folder / "requests")}
            write_json(folder / "qa.json", entry)
            entries[key] = entry
    expected = sum(s["turns"] for s in sessions)
    if failures or len(entries) != expected:
        write_json(bank_dir / "failures.json", {"failures": failures, "expected": expected, "have": len(entries)})
        return {"status": "incomplete", "entries": len(entries), "expected": expected, "failures": len(failures)}
    write_json(bank_dir / "bank.json", {"scope": scope, "created_utc": utc(), "model": qa_model,
                                        "source": "omni dataset_construction/QA_generation.py call_llm_api",
                                        "entries": entries})
    write_json(bank_dir / "bank-identity.json", {"sha256": sha256_file(bank_dir / "bank.json"), "entries": len(entries)})
    return {"status": "frozen", "entries": len(entries)}


# ------------------------------------------------------------------ status
def stage_state(run, tid, stage):
    folder = Path(run) / "tasks" / tid / stage
    if (folder / "done.json").exists():
        return "done"
    if (folder / "error.json").exists():
        return "error:" + read_json(folder / "error.json").get("kind", "?")
    return "pending"


def status(run):
    run = Path(run)
    registry = read_json(run / "tasks.json")
    counts = collections.defaultdict(collections.Counter)
    errors = []
    for tid, task in registry["tasks"].items():
        for stage in task["stages"]:
            state = stage_state(run, tid, stage)
            counts[f"{task['group']}/{task['dataset']}/{stage}"][state.split(":")[0]] += 1
            if state.startswith("error"):
                errors.append({"task": tid, "stage": stage, "kind": state.split(":", 1)[1]})
    return {"time": utc(), "groups": {g: v["state"] for g, v in registry["groups"].items()},
            "stages": {k: dict(v) for k, v in sorted(counts.items())}, "errors": errors,
            "fatal_api": (run / "control" / "FATAL_API").exists(), "stop_requested": (run / "control" / "STOP").exists(),
            "qa_bank": (run / "qa-bank" / "bank.json").exists()}


# ------------------------------------------------------------------ scheduling
RETRYABLE = {"transport_failure", "transport_exhausted", "transport", "ledger_blocked", "worker_crash"}


def _env(config, gpu):
    env = os.environ.copy()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        env.pop(key, None)
    paths = [str(REPO / "src"), config["envs"]["addons"]]
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=os.pathsep.join(paths), OMP_NUM_THREADS="4",
               CUDA_VISIBLE_DEVICES=gpu or "", TORCH_HOME=config["models"].get("native-torch-home", ""),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", NO_PROXY="localhost,127.0.0.1",
               no_proxy="localhost,127.0.0.1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
               LD_LIBRARY_PATH=os.pathsep.join([*config["envs"].get("ld_library_path", []),
                                                env.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep))
    return env


def _spawn(config, args, log, gpu):
    with open(log, "a") as handle:
        handle.write(f"\n===== {utc()} {' '.join(args)}\n")
        handle.flush()
        return subprocess.Popen([config["envs"]["python"], "-B", "-u", "-m", "lance_mice.exp1_scoring.worker", *args],
                                stdout=handle, stderr=subprocess.STDOUT, env=_env(config, gpu), start_new_session=True,
                                cwd=str(REPO))


def start_detector(run, config):
    folder = Path(run) / "services" / "detector"
    folder.mkdir(parents=True, exist_ok=True)
    log = open(folder / "service.log", "a")
    process = subprocess.Popen([config["envs"]["python"], "-B", "-u", "-m", "lance_mice.exp1_scoring.services",
                                "detector", "--run", str(run), "--port", str(config["detector_port"])],
                               stdout=log, stderr=subprocess.STDOUT, env=_env(config, config["metric_gpu_uuid"]),
                               start_new_session=True, cwd=str(REPO))
    import requests

    deadline = time.time() + 600
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Detector exited with {process.returncode}; see {folder / 'service.log'}")
        try:
            if requests.get(config["detector_url"] + "/health", timeout=5,
                            proxies={"http": None, "https": None}).status_code == 200:
                return process
        except requests.RequestException:
            pass
        time.sleep(3)
    process.terminate()
    raise RuntimeError("Detector did not become healthy")


def run(run_dir, judge_workers=8, mice_workers=2, metric_workers=1, datasets=None, groups=None, stages=None,
        retry_failed=False, max_auto_retries=2):
    run_dir = Path(run_dir)
    config = read_json(run_dir / "config.json")
    registry = read_json(run_dir / "tasks.json")
    control = run_dir / "control"
    for name in ("STOP",):
        if (control / name).exists():
            raise RuntimeError(f"Remove {control / name} before starting")
    if (control / "FATAL_API").exists():
        raise RuntimeError("FATAL_API present: fix the account or key, then delete the flag")
    gpu = config.get("metric_gpu_uuid")

    def wanted(tid, task, stage):
        if datasets and task["dataset"] not in datasets:
            return False
        if groups and task["group"] not in groups:
            return False
        if stages and stage not in stages:
            return False
        state = stage_state(run_dir, tid, stage)
        if state == "done":
            return False
        if state.startswith("error"):
            kind = state.split(":", 1)[1]
            if retry_failed or kind in RETRYABLE:
                return True
            return False
        return True

    judge_queue, mice_queue, gpu_queue = [], [], []
    waiting_for_qa_bank = 0
    for tid, task in registry["tasks"].items():
        for stage in task["stages"]:
            if not wanted(tid, task, stage):
                continue
            key = (task["dataset"], stage)
            if key == ("omni", "qa") and not (run_dir / "qa-bank" / "bank.json").exists():
                waiting_for_qa_bank += 1
                continue
            item = {"task": tid, "stage": stage, "dataset": task["dataset"]}
            if key in GPU_STAGES:
                gpu_queue.append(item)
            elif key == ("mice", "mice"):
                mice_queue.append(item)
            elif key in JUDGE_STAGES:
                judge_queue.append(item)
    if (mice_queue or gpu_queue) and not gpu:
        raise RuntimeError("metric_gpu_uuid must be set in config.json for MICE and GPU metric stages")
    write_json(control / "run-state.json", {"started_utc": utc(), "pid": os.getpid(), "judge": len(judge_queue),
                                            "mice": len(mice_queue), "gpu": len(gpu_queue),
                                            "omni_qa_waiting_for_qa_bank": waiting_for_qa_bank,
                                            "workers": {"judge": judge_workers, "mice": mice_workers,
                                                        "metric": metric_workers}})
    detector = start_detector(run_dir, config) if mice_queue else None
    attempts = collections.Counter()
    lock = threading.Lock()
    stop = threading.Event()

    def judge_loop(queue, capacity, use_gpu):
        active = {}
        while queue or active:
            if (control / "FATAL_API").exists() or (control / "STOP").exists():
                stop.set()
            while queue and len(active) < capacity and not stop.is_set():
                item = queue.pop(0)
                folder = run_dir / "tasks" / item["task"] / item["stage"]
                folder.mkdir(parents=True, exist_ok=True)
                if (folder / "error.json").exists():
                    (folder / "error.json").rename(folder / f"error-{int(time.time() * 1000)}.json")
                write_json(folder / "started.json", {"time": utc()})
                active[_spawn(config, ["stage", "--run", str(run_dir), "--task", item["task"], "--stage", item["stage"]],
                              folder / "worker.log", gpu if use_gpu else "")] = item
            if stop.is_set() and not active:
                break
            time.sleep(1)
            for process in [p for p in active if p.poll() is not None]:
                item = active.pop(process)
                state = stage_state(run_dir, item["task"], item["stage"])
                if state.startswith("error"):
                    kind = state.split(":", 1)[1]
                    with lock:
                        attempts[(item["task"], item["stage"])] += 1
                        again = kind in RETRYABLE and attempts[(item["task"], item["stage"])] <= max_auto_retries
                    if again and not stop.is_set():
                        queue.append(item)
                elif state == "pending":  # crashed before recording anything
                    folder = run_dir / "tasks" / item["task"] / item["stage"]
                    write_json(folder / "error.json", {"kind": "worker_crash", "exit_code": process.returncode,
                                                       "time": utc()})

    def metric_loop():
        if not gpu_queue:
            return
        batches = [gpu_queue[i::metric_workers] for i in range(metric_workers)]
        processes = []
        for number, batch in enumerate(b for b in batches if b):
            path = control / f"metric-batch-{number}.json"
            write_json(path, batch)
            processes.append(_spawn(config, ["metrics", "--run", str(run_dir), "--batch", str(path)],
                                    control / f"metric-worker-{number}.log", gpu))
        for process in processes:
            process.wait()

    scheduler_errors = []

    def guarded(target, *args):
        def inner():
            try:
                target(*args)
            except BaseException:  # noqa: BLE001 - a dead scheduler thread must stop the run visibly
                scheduler_errors.append(traceback.format_exc())
                stop.set()
                write_json(control / "scheduler-error.json", {"time": utc(), "errors": scheduler_errors})
        return inner

    threads = [threading.Thread(target=guarded(judge_loop, judge_queue, judge_workers, False)),
               threading.Thread(target=guarded(judge_loop, mice_queue, mice_workers, True)),
               threading.Thread(target=guarded(metric_loop))]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        if detector is not None:
            os.killpg(detector.pid, signal.SIGTERM)
            detector.wait(timeout=60)
    result = status(run_dir)
    result["scheduler_errors"] = scheduler_errors
    write_json(control / "run-state.json", {**read_json(control / "run-state.json"), "finished_utc": utc(),
                                            "status": result})
    return result


# ------------------------------------------------------------------ validation
def validate(run_dir, partial=False):
    """Coverage, input identity, ledger completeness and result sanity for every stage."""
    from .summary import summarize

    run_dir = Path(run_dir)
    registry = read_json(run_dir / "tasks.json")
    problems, checked = [], 0
    for tid, task in registry["tasks"].items():
        manifest_path = run_dir / "tasks" / tid / "manifest.json"
        if sha256_file(manifest_path) != task["manifest_sha256"]:
            problems.append({"task": tid, "problem": "manifest changed"})
        manifest = read_json(manifest_path)
        for entry in manifest["inputs"]:
            if sha256_file(entry["path"]) != entry["sha256"]:
                problems.append({"task": tid, "problem": f"input changed: {entry['path']}"})
        for stage in task["stages"]:
            folder = run_dir / "tasks" / tid / stage
            if not (folder / "done.json").exists():
                if not partial:
                    problems.append({"task": tid, "stage": stage, "problem": stage_state(run_dir, tid, stage)})
                continue
            checked += 1
            done = read_json(folder / "done.json")
            if sha256_file(folder / "result.json") != done["result_sha256"]:
                problems.append({"task": tid, "stage": stage, "problem": "result changed after completion"})
            ledger = done.get("ledger")
            if ledger is not None and ledger.get("failure"):
                problems.append({"task": tid, "stage": stage, "problem": "ledger failure on a completed stage"})
            if ledger is not None:
                for receipt in (folder / "requests").glob("*/receipt.json"):
                    value = read_json(receipt)
                    if value.get("response_sha256") and sha256_file(receipt.parent / "response.json") != value["response_sha256"]:
                        problems.append({"task": tid, "stage": stage, "problem": f"response changed {receipt.parent.name}"})
    groups = {g: v["state"] for g, v in registry["groups"].items()}
    complete = not problems and all(state == "prepared" for state in groups.values())
    summary = summarize(run_dir)
    result = {"status": "passed" if complete else ("partial" if partial and not problems else "failed"),
              "checked_stages": checked, "problems": problems[:200], "problem_count": len(problems),
              "groups": groups, "unresolved": summary.get("unresolved"), "validated_utc": utc()}
    write_json(run_dir / ("validation-partial.json" if partial else "validation.json"), result)
    return result
