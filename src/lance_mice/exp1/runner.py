"""exp1 Lance run: plan, per-GPU worker with concurrent VLM selection, status, validation.

Units are (group, session). ``prepare`` assigns them to workers deterministically.
A worker loads Lance once on its GPU, keeps up to ``max_active`` units open,
requests VLM selections in a thread pool and spends the GPU on whichever unit's
next turn is ready. Every turn feeds the unit's own saved-and-reread PNG history
forward; nothing is resampled for quality.
"""
from __future__ import annotations

import collections
import copy
import fcntl
import hashlib
import importlib.metadata
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from ..images import bucket_size, image_hash
from ..protocol import CHAT_PROTOCOL_VERSION, derive_seed, digest, history_segments
from . import selector as focus
from .data import DEFAULT_GROUPS, GROUPS, MANIFEST, MANIFEST_SHA256, load_sessions, load_source, sha256_file
from .protocol import INTERVENTION_SCHEMA, PROTOCOL, SETTINGS, SYSTEM_SHA256

SCHEMA = "exp1-lance-run-v1"
TURN_SCHEMA = "exp1-lance-turn-v1"
REPO = Path(__file__).resolve().parents[3]
MODEL = Path("/home/zecongt/models/Lance")
MODEL_REVISION = "7395315758865e6f56ab87ad06a88c7ac172f056"
MODEL_FILES = ("Lance_3B/model.safetensors", "Lance_3B/llm_config.json",
               "Qwen2.5-VL-ViT/vit.safetensors", "Wan2.2_VAE.pth")
VLM_STORE = Path("/home/chs/umm_image_edit/outputs/exp1_vlm_focus_store")
DEFAULT_VLM_PROVIDER = "dashscope"
API_KEY_FILES = {provider: Path("/home/chs/.config") / provider / "api_key" for provider in focus.PROVIDERS}
EXIT_FATAL = 3


class Paused(Exception):
    pass


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f"{path.name}.{os.getpid()}.part")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(path)


def append(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def source_identity():
    paths = sorted((REPO / "src/lance_mice/exp1").glob("*")) + [
        REPO / "src/lance_mice" / name for name in
        ("omni_pipeline.py", "protocol.py", "settings.py", "images.py", "__init__.py")] + [
        REPO / "scripts/exp1_lance.py", REPO / "scripts/exp1_lance_worker.sh"]
    return {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths if p.is_file() and p.suffix in (".py", ".txt", ".sh")}


def git_commit():
    try:
        quiet = {"text": True, "stderr": subprocess.DEVNULL}
        head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], **quiet).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain", "--", "src", "scripts"],
                                             **quiet).strip())
        return {"commit": head, "dirty_src_or_scripts": dirty}
    except (OSError, subprocess.CalledProcessError):
        return None


def environment():
    return {"python": sys.version.split()[0], "packages": {
        name: importlib.metadata.version(name)
        for name in ("torch", "vllm", "vllm-omni", "transformers", "numpy", "Pillow", "requests")}}


def model_identity(model):
    receipt = read(model / "download-receipt.json")
    require(receipt.get("status") == "verified" and receipt.get("revision") == MODEL_REVISION,
            "Lance download receipt is not the verified fixed revision")
    files = {}
    for name in MODEL_FILES:
        stat = (model / name).stat()
        files[name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return {"path": str(model), "revision": MODEL_REVISION, "files": files}


def gpu_uuids():
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    return {int(i): u.strip() for i, u in (line.split(",") for line in rows.strip().splitlines())}


def shard(units, workers):
    """Deterministic longest-first balance of turn counts (LPT)."""
    loads = [0] * workers
    assignment = [[] for _ in range(workers)]
    for unit in sorted(units, key=lambda u: (-u["turns"], u["session_id"], u["group"])):
        target = min(range(workers), key=lambda w: (loads[w], w))
        assignment[target].append(unit)
        loads[target] += unit["turns"]
    return assignment, loads


def plan_digest(plan):
    return digest({k: v for k, v in plan.items() if k != "fingerprint"})


def load_subset(path, expected_sha256, manifest, sessions):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected_sha256, "Subset file changed")
    subset = json.loads(raw)
    require(subset["schema"] == "exp1-first-half-subset/v1"
            and subset["parent_manifest"] == {"filename": manifest.name, "sha256": MANIFEST_SHA256},
            "Subset parent manifest does not match")
    ids = set(subset["session_ids"])
    selected = [s for s in sessions if s["session_id"] in ids]
    turns = collections.Counter()
    for session in selected:
        turns[session["dataset"]] += len(session["instructions"])
    require(len(ids) == len(subset["session_ids"]) == len(selected) == subset["sessions"] == 100
            and collections.Counter(s["dataset"] for s in selected) == dict.fromkeys(turns, 25)
            and turns == subset["turns_by_source"] and sum(turns.values()) == subset["turns"] == 346,
            "Expected 100 unique subset sessions, 25 per source, and 346 turns")
    return selected


def result_fingerprint(plan, group, sid, turn):
    parent = plan.get("inherited", {})
    if turn <= parent.get("turns", {}).get(group, {}).get(sid, 0):
        return parent["plan_fingerprint"]
    return plan["fingerprint"]


def inherit_results(source, output, plan, sessions):
    parent = read(source / "plan.json")
    require(parent.get("schema") == SCHEMA and plan_digest(parent) == parent["fingerprint"]
            and "inherited" not in parent, "Expected an original, intact parent run")
    for field in ("hostname", "protocol", "manifest", "settings_fingerprint", "system_sha256",
                  "model", "intervention", "max_turns", "environment"):
        require(parent[field] == plan[field], f"Parent run differs in {field}")
    for field in ("identity", "config", "store"):
        require(parent["selector"][field] == plan["selector"][field], f"Parent selector differs in {field}")
    require(set(plan["sessions"]) <= set(parent["sessions"]), "Subset contains a session outside the parent run")
    require(all(parent["groups"].get(g) == c for g, c in plan["groups"].items()), "Parent group differs")
    inherited = {g: {} for g in plan["groups"]}
    with ExitStack() as locks:
        for worker in parent["workers"]:
            path = source / "workers" / f"w{worker['worker']}" / "worker.lock"
            if path.exists():
                lock = locks.enter_context(path.open("rb"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for group, config in plan["groups"].items():
            for session in sessions:
                sid = session["session_id"]
                relative = Path("results") / group / session["dataset"] / session["id"]
                original, target = source / relative, output / relative
                records = list(original.glob("turn_*.json"))
                markers = list(original.glob("failed-turn-*.json")) + list(original.glob("retried-*-failed-turn-*.json"))
                if not records and not markers:
                    continue
                names = {f"turn_{i}.json" for i in range(1, len(records) + 1)}
                require({p.name for p in records} == names and len(records) <= len(session["instructions"]),
                        f"Parent has a noncontiguous history at {group}:{sid}")
                target.mkdir(parents=True)
                if records:
                    spec = read(original / "session.json")
                    require(spec["plan_fingerprint"] == parent["fingerprint"] and spec["session_id"] == sid
                            and spec["group"] == group and spec["group_config"] == config
                            and spec["instructions"] == session["instructions"]
                            and spec["source_sha256"] == session["source_sha256"], f"Parent identity differs at {group}:{sid}")
                    shutil.copy2(original / "session.json", target / "session.json")
                    for i in range(1, len(records) + 1):
                        meta = original / f"turn_{i}.json"
                        png = original / f"turn_{i}.png"
                        record = read(meta)
                        require(record["plan_fingerprint"] == parent["fingerprint"] and record["group"] == group
                                and record["session_id"] == sid and record["turn"] == i, f"Parent turn differs at {group}:{sid}:{i}")
                        shutil.copy2(png, target / png.name)
                        shutil.copy2(meta, target / meta.name)
                    inherited[group][sid] = len(records)
                for marker in markers:
                    shutil.copy2(marker, target / marker.name)
    return {"output": str(source.resolve()), "plan_fingerprint": parent["fingerprint"], "turns": inherited}


def prepare(args):
    output = Path(args.output)
    require(not output.exists(), "prepare needs a new output directory")
    groups = list(args.groups)
    require(groups and all(g in GROUPS for g in groups) and len(set(groups)) == len(groups), "Unknown groups")
    sessions = load_sessions(args.manifest, args.manifest_sha256)
    if args.subset:
        require(args.manifest_sha256 == MANIFEST_SHA256, "Formal subset needs the frozen 200-session manifest")
        sessions = load_subset(args.subset, args.subset_sha256, args.manifest, sessions)
    if args.sessions:
        wanted = set(args.sessions)
        sessions = [s for s in sessions if s["session_id"] in wanted]
        require({s["session_id"] for s in sessions} == wanted, "Requested sessions are absent")
    max_turns = args.max_turns or 5
    uuids = gpu_uuids()
    require(all(g in uuids for g in args.gpus) and len(set(args.gpus)) == len(args.gpus), "Unknown GPU index")
    units = [{"group": g, "session_id": s["session_id"], "turns": min(max_turns, len(s["instructions"]))}
             for s in sessions for g in groups]
    assignment, loads = shard(units, len(args.gpus))
    orientation = {}
    for s in sessions:
        from PIL import Image

        with Image.open(s["source_path"]) as image:
            value = image.getexif().get(0x0112, 1)
        if value != 1:
            orientation[s["session_id"]] = value
    plan = {
        "schema": SCHEMA, "run_id": output.name, "created_utc": utc(), "protocol": PROTOCOL,
        "groups": {g: GROUPS[g] for g in groups},
        "manifest": {"path": str(Path(args.manifest)), "sha256": args.manifest_sha256},
        "sessions": [s["session_id"] for s in sessions], "max_turns": max_turns,
        "turns_per_group": sum(min(max_turns, len(s["instructions"])) for s in sessions),
        "exif_orientation_applied": orientation,
        "settings": asdict(SETTINGS), "settings_fingerprint": SETTINGS.fingerprint(),
        "system_sha256": SYSTEM_SHA256,
        "selector": {"config": focus.CONFIG, "identity": focus.IDENTITY, "store": str(Path(args.vlm_store)),
                     "provider": args.vlm_provider,
                     "api_key_file": str(args.api_key_file or API_KEY_FILES[args.vlm_provider])},
        "model": model_identity(Path(args.model)),
        "intervention": {"schema": INTERVENTION_SCHEMA, "rule": "positive branch, all target spatial queries, "
                         "all layers/heads/steps, +ln(alpha) on selected keys, softmax over all keys"},
        "workers": [{"worker": w, "gpu_index": g, "gpu_uuid": uuids[g], "turns": loads[w],
                     "units": [[u["group"], u["session_id"]] for u in assignment[w]]}
                    for w, g in enumerate(args.gpus)],
        "hostname": socket.gethostname(), "source": source_identity(), "git": git_commit(),
        "environment": environment(),
    }
    output.mkdir(parents=True)
    if args.subset:
        plan["subset"] = {"path": str(args.subset), "sha256": args.subset_sha256}
    if args.reuse_from:
        plan["inherited"] = inherit_results(args.reuse_from, output, plan, sessions)
    plan["fingerprint"] = plan_digest(plan)
    write(output / "plan.json", plan)
    print(json.dumps({"state": "prepared", "output": str(output), "groups": groups, "sessions": len(sessions),
                      "turns": plan["turns_per_group"] * len(groups), "worker_turns": loads}))


def checked_plan(output, accept_source_change=False):
    plan = read(Path(output) / "plan.json")
    require(plan.get("schema") == SCHEMA and plan_digest(plan) == plan["fingerprint"], "Run plan changed")
    require(plan["settings_fingerprint"] == SETTINGS.fingerprint() and plan["system_sha256"] == SYSTEM_SHA256,
            "Generation settings changed")
    require(plan["selector"]["identity"] == focus.IDENTITY, "VLM selector configuration changed")
    current = source_identity()
    if current != plan["source"]:
        changed = sorted(p for p in set(current) | set(plan["source"]) if current.get(p) != plan["source"].get(p))
        require(accept_source_change, f"Source changed since prepare: {changed}; see docs before --accept-source-change")
        append(Path(output) / "source-changes.jsonl", {"time": utc(), "changed": changed, "pid": os.getpid(),
                                                         "source": current, "git": git_commit()})
    return plan


def vlm_runtime(output, plan):
    path = Path(output) / "vlm-provider.json"
    if not path.exists():
        return plan["selector"].get("provider", "siliconflow"), plan["selector"]["api_key_file"]
    override = read(path)
    require(override["plan_fingerprint"] == plan["fingerprint"], "VLM provider override belongs to a different plan")
    require(override["provider"] in focus.PROVIDERS, "Unknown VLM provider override")
    return override["provider"], override["api_key_file"]


def configure_vlm(args):
    output = Path(args.output)
    plan = checked_plan(output, args.accept_source_change)
    key_file = args.api_key_file or API_KEY_FILES[args.vlm_provider]
    selector = focus.Selector(plan["selector"]["store"], key_file, provider=args.vlm_provider)
    selector._api_key()
    with ExitStack() as locks:
        for spec in plan["workers"]:
            path = output / "workers" / f"w{spec['worker']}" / "worker.lock"
            if path.exists():
                lock = locks.enter_context(path.open("rb"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous, _ = vlm_runtime(output, plan)
        receipt = {"plan_fingerprint": plan["fingerprint"], "previous_provider": previous,
                   "provider": args.vlm_provider, "api_key_file": str(key_file), "configured_utc": utc(),
                   "endpoint": selector.endpoint, "model": selector.request_model, "git": git_commit()}
        write(output / "vlm-provider.json", receipt)
        append(output / "vlm-provider-changes.jsonl", receipt)
    print(json.dumps({k: receipt[k] for k in ("previous_provider", "provider", "model", "configured_utc")}))


def build_selector(args, plan):
    interval = args.vlm_request_interval
    pace_path = Path(args.output) / "vlm-request-pace.lock"

    def pace():
        # All workers use one lock. Its mtime records the last granted request slot.
        with pace_path.open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            fd = lock.fileno()
            remaining = interval - (time.time_ns() - os.fstat(fd).st_mtime_ns) / 1e9
            if remaining > 0:
                time.sleep(min(interval, remaining))
            os.utime(fd, None)

    provider, key_file = vlm_runtime(args.output, plan)
    return focus.Selector(plan["selector"]["store"], key_file, args.vlm_concurrency,
                          before_request=pace if interval else None, provider=provider)


# ---------------------------------------------------------------------------------------
class Exp1Backend:
    """One vLLM-Omni Lance engine on the visible GPU, using Exp1LancePipeline."""

    def __init__(self, model):
        os.environ.setdefault("DIFFUSION_ATTENTION_BACKEND", "FLASH_ATTN")
        from vllm_omni.entrypoints.omni import Omni

        self.engine = Omni(
            model=str(Path(model).resolve()), dtype="bfloat16", num_gpus=1,
            parallel_config={"cfg_parallel_size": 1}, max_num_seqs=1, max_num_batched_tokens=32768,
            enforce_eager=True, step_execution=False, enable_prefix_caching=False,
            trust_remote_code=True, async_chunk=False, diffusion_load_format="custom_pipeline",
            custom_pipeline_args={"pipeline_class": "lance_mice.exp1.pipeline.Exp1LancePipeline"})

    def edit(self, session_id, images, instructions, intervention):
        from ..backend import find_history_metadata

        history = {"protocol": SETTINGS.history_protocol, "session_id": session_id,
                   "instructions": list(instructions), "image_hashes": [image_hash(im) for im in images],
                   "settings": asdict(SETTINGS), "audit": False, "end_session": True}
        if intervention is not None:
            history["intervention"] = intervention
        payload = {"prompt": instructions[-1], "modalities": ["image"],
                   "multi_modal_data": {"image": images}, "extra_args": {"lance_history": history}}
        params = copy.deepcopy(self.engine.default_sampling_params_list)
        params[0].num_inference_steps = SETTINGS.steps
        params[0].seed = derive_seed(SETTINGS.seed, session_id, "noise", len(instructions))
        outputs = list(self.engine.generate(payload, sampling_params_list=params, use_tqdm=False))
        require(len(outputs) == 1 and len(outputs[0].images or []) == 1, "Expected exactly one output image")
        return outputs[0].images[0].convert("RGB"), find_history_metadata(outputs[0])

    def close(self):
        self.engine.close()


class Unit:
    def __init__(self, group, session, root):
        self.group, self.session = group, session
        self.session_id = session["session_id"]
        self.directory = root / "results" / group / session["dataset"] / session["id"]
        self.images, self.hashes, self.done = [], [], 0
        self.future = self.selection = None
        self.state, self.ready_since, self.vlm_started = "new", None, None

    @property
    def key(self):
        return f"{self.group}:{self.session_id}"


class Worker:
    def __init__(self, args):
        self.output = Path(args.output)
        self.plan = checked_plan(self.output, args.accept_source_change)
        self.index = args.worker
        spec = self.plan["workers"][self.index]
        require(spec["worker"] == self.index, "Worker index mismatch")
        require(socket.gethostname() == self.plan["hostname"], "Run on the prepared host")
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == spec["gpu_uuid"], "Bind CUDA_VISIBLE_DEVICES to this worker's GPU UUID")
        self.spec, self.args = spec, args
        self.dir = self.output / "workers" / f"w{self.index}"
        sessions = {s["session_id"]: s for s in load_sessions(self.plan["manifest"]["path"], self.plan["manifest"]["sha256"],
                                                              check_images=False)}
        self.units = [Unit(g, sessions[sid], self.output) for g, sid in spec["units"]]
        self.max_turns = self.plan["max_turns"]
        self.selector = build_selector(args, self.plan)
        self.stats = collections.Counter()
        self.gpu_seconds, self.started, self.turns_done_here = 0.0, time.time(), 0
        self.recent = collections.deque(maxlen=200)

    # ---- unit state ------------------------------------------------------------------
    def turns(self, unit):
        return min(self.max_turns, len(unit.session["instructions"]))

    def alert(self, unit, kind, detail):
        row = {"time": utc(), "worker": self.index, "unit": unit.key, "turn": unit.done + 1, "kind": kind, **detail}
        append(self.dir / "alerts.jsonl", row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    def open_unit(self, unit):
        """Create or verify the unit directory; reload its saved history."""
        source = load_source(unit.session["source_path"])
        fingerprint = result_fingerprint(self.plan, unit.group, unit.session_id, 1)
        spec = {"schema": TURN_SCHEMA, "plan_fingerprint": fingerprint, "group": unit.group,
                "group_config": self.plan["groups"][unit.group], "session_id": unit.session_id,
                "instructions": unit.session["instructions"], "source_path": unit.session["source_path"],
                "source_sha256": unit.session["source_sha256"], "source_hash": image_hash(source)}
        path = unit.directory / "session.json"
        if path.exists():
            require(read(path) == spec, "Session specification changed")
        else:
            write(path, spec)
        unit.images, unit.hashes = [source], [spec["source_hash"]]
        for turn in range(1, self.turns(unit) + 1):
            png, meta_path = unit.directory / f"turn_{turn}.png", unit.directory / f"turn_{turn}.json"
            if not meta_path.exists():
                if png.exists():  # crash between the two renames: not a completed generation
                    orphan = unit.directory / "orphans" / f"turn_{turn}.{time.time_ns()}.png"
                    orphan.parent.mkdir(exist_ok=True)
                    png.replace(orphan)
                break
            meta = read(meta_path)
            with self.Image.open(png) as image:
                result = image.convert("RGB")
            require(meta["plan_fingerprint"] == result_fingerprint(self.plan, unit.group, unit.session_id, turn)
                    and meta["turn"] == turn
                    and meta["input_hashes"] == unit.hashes and meta["output_hash"] == image_hash(result),
                    f"Saved history check failed at turn {turn}")
            unit.images.append(result)
            unit.hashes.append(meta["output_hash"])
            unit.done = turn
        return unit.done < self.turns(unit)

    def failure_marker(self, unit):
        markers = sorted(unit.directory.glob("failed-turn-*.json"))
        if not markers:
            return None
        if self.args.retry_failed:
            for marker in markers:
                marker.replace(marker.with_name(f"retried-{time.time_ns()}-{marker.name}"))
            return None
        return markers[0]

    def request_next(self, unit, pool):
        turn = unit.done + 1
        unit.selection = None
        if self.plan["groups"][unit.group]["alpha"] is None:
            unit.state, unit.ready_since = "ready", time.monotonic()
            return
        instructions = unit.session["instructions"][:turn]
        unit.vlm_started = time.monotonic()
        unit.future = pool.submit(self.selector.select, unit.session_id, instructions, list(unit.images),
                                  retry_paused=self.args.retry_paused)
        unit.state = "waiting_vlm"

    def collect(self, active):
        for unit in active:
            if unit.state != "waiting_vlm" or not unit.future.done():
                continue
            future, unit.future = unit.future, None
            try:
                result = future.result()
            except focus.FatalAPIError:
                raise
            except Exception as exc:  # store or I/O problem: isolate this unit
                unit.state = "paused"
                self.alert(unit, "selector_error", {"error": type(exc).__name__, "message": str(exc)})
                continue
            if result["status"] != "valid":
                unit.state = "paused"
                self.alert(unit, "vlm_paused", {"fingerprint": result["fingerprint"], "reason": result.get("reason")})
                continue
            unit.selection = result
            unit.selection["wait_seconds"] = time.monotonic() - unit.vlm_started
            unit.state, unit.ready_since = "ready", time.monotonic()
            self.stats["vlm_reused" if result.get("reused") else "vlm_new"] += 1

    def generate(self, unit, backend, pool):
        turn = unit.done + 1
        config = self.plan["groups"][unit.group]
        instructions = unit.session["instructions"][:turn]
        intervention = None
        if config["alpha"] is not None:
            intervention = {"schema": INTERVENTION_SCHEMA, "alpha": config["alpha"], "tokens": config["tokens"],
                            "selection": unit.selection["selection"], "vlm_fingerprint": unit.selection["fingerprint"]}
        started = time.monotonic()
        image, meta = backend.edit(unit.session_id, list(unit.images), instructions, intervention)
        seconds = time.monotonic() - started
        self.gpu_seconds += seconds
        png, meta_path = unit.directory / f"turn_{turn}.png", unit.directory / f"turn_{turn}.json"
        staging = png.with_name(png.name + ".part")
        image.save(staging, format="PNG")
        with self.Image.open(staging) as reread:
            result = reread.convert("RGB")
        require(result.size == bucket_size(*unit.images[0].size, SETTINGS.resolution), "Unexpected output size")
        output_hash = image_hash(result)
        vlm = None
        if unit.selection is not None:
            s = unit.selection
            vlm = {"fingerprint": s["fingerprint"], "adopted_attempt": s.get("adopted_attempt"),
                   "selection": s["selection"], "format_repair": s.get("format_repair"),
                   "reused": bool(s.get("reused")), "wait_seconds": s["wait_seconds"],
                   "api_provider": s.get("api_provider", "siliconflow"),
                   "store": str(self.selector.directory(s["fingerprint"]))}
        record = {
            "schema": TURN_SCHEMA, "plan_fingerprint": self.plan["fingerprint"], "group": unit.group,
            "group_config": config, "session_id": unit.session_id, "turn": turn,
            "instruction": instructions[-1], "input_hashes": list(unit.hashes), "output_hash": output_hash,
            "output_size": list(result.size), "seed": derive_seed(SETTINGS.seed, unit.session_id, "noise", turn),
            "vlm": vlm, "intervention": meta.get("intervention"),
            "backend": {k: meta.get(k) for k in ("protocol", "exp1_protocol", "system_prompt_sha256", "system_segments",
                                                  "seed", "size", "image_hashes", "seconds", "counts",
                                                  "peak_memory_bytes", "positive_kv_tokens", "negative_kv_tokens",
                                                  "positive_trace", "negative_trace")},
            "generation_seconds": seconds, "worker": self.index, "completed_utc": utc(),
        }
        staging.replace(png)
        write(meta_path, record)
        unit.images.append(result)
        unit.hashes.append(output_hash)
        unit.done = turn
        self.turns_done_here += 1
        self.recent.append((time.time(), seconds))
        if unit.done >= self.turns(unit):
            unit.state = "done"
        else:
            self.request_next(unit, pool)

    # ---- status ----------------------------------------------------------------------
    def status(self, state, active, pending, error=None):
        now = time.time()
        hour = [s for t, s in self.recent if now - t <= 3600]
        write(self.dir / "status.json", {
            "state": state, "worker": self.index, "pid": os.getpid(), "gpu_uuid": self.spec["gpu_uuid"],
            "updated_utc": utc(), "uptime_seconds": now - self.started, "units": len(self.units),
            "units_done": sum(u.state == "done" for u in self.units),
            "units_paused": [u.key for u in self.units if u.state == "paused"],
            "units_failed": [u.key for u in self.units if u.state == "failed"],
            "turns_total": self.spec["turns"], "turns_done": sum(u.done for u in self.units),
            "turns_this_process": self.turns_done_here, "turns_last_hour": len(hour),
            "active": len(active), "pending": len(pending),
            "waiting_vlm": sum(u.state == "waiting_vlm" for u in active),
            "ready": sum(u.state == "ready" for u in active),
            "gpu_seconds_this_process": self.gpu_seconds,
            "median_turn_seconds": statistics.median([s for _, s in self.recent]) if self.recent else None,
            "vlm": dict(self.stats, **self.selector.counters),
            "settings": {"max_active": self.args.max_active, "vlm_concurrency": self.args.vlm_concurrency,
                         "vlm_request_interval": self.args.vlm_request_interval, "vlm_provider": self.selector.provider},
            **({"error": error} if error else {})})

    def run(self):
        from PIL import Image

        self.Image = Image
        pending = collections.deque(self.units)
        active = []
        self.status("loading", active, pending)
        backend = Exp1Backend(self.plan["model"]["path"])
        pool = ThreadPoolExecutor(max_workers=self.args.max_active, thread_name_prefix="vlm")
        last_status = 0.0
        try:
            while pending or active:
                while len(active) < self.args.max_active and pending:
                    unit = pending.popleft()
                    marker = self.failure_marker(unit)
                    if marker is not None:
                        unit.state = "failed"
                        self.alert(unit, "skipped_failed_unit", {"marker": str(marker)})
                        continue
                    try:
                        if not self.open_unit(unit):
                            unit.state = "done"
                            continue
                    except (ValueError, OSError) as exc:
                        unit.state = "failed"
                        self.alert(unit, "history_check_failed", {"error": type(exc).__name__, "message": str(exc)})
                        continue
                    active.append(unit)
                    self.request_next(unit, pool)
                self.collect(active)
                active = [u for u in active if u.state in ("waiting_vlm", "ready")]
                ready = sorted((u for u in active if u.state == "ready"), key=lambda u: u.ready_since)
                if ready:
                    unit = ready[0]
                    try:
                        self.generate(unit, backend, pool)
                    except Exception as exc:
                        # Persist the failure so a restarted worker skips this unit
                        # (retry later with --retry-failed); then restart the engine.
                        write(unit.directory / f"failed-turn-{unit.done + 1}.json",
                              {"time": utc(), "worker": self.index, "error": type(exc).__name__, "message": str(exc)})
                        unit.state = "failed"
                        self.alert(unit, "generation_failed", {"error": type(exc).__name__, "message": str(exc)})
                        raise
                    active = [u for u in active if u.state in ("waiting_vlm", "ready")]
                elif active:
                    wait([u.future for u in active if u.future is not None], timeout=20, return_when=FIRST_COMPLETED)
                if time.monotonic() - last_status > 15:
                    self.status("running", active, pending)
                    last_status = time.monotonic()
            paused = [u.key for u in self.units if u.state in ("paused", "failed")]
            self.status("finished_with_paused_units" if paused else "finished", active, pending)
        except focus.FatalAPIError as exc:
            self.status("api_fatal", active, pending, error=str(exc))
            raise
        except BaseException as exc:
            self.status("crashed", active, pending, error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            backend.close()


def run_worker(args):
    lock_path = Path(args.output) / "workers" / f"w{args.worker}" / "worker.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            Worker(args).run()
        except focus.FatalAPIError as exc:
            print(f"Fatal API error: {exc}", file=sys.stderr, flush=True)
            return EXIT_FATAL
    return 0


def prefetch(args):
    """Optional: request the shared first-turn selections before workers start."""
    plan = checked_plan(args.output, args.accept_source_change)
    if all(g["alpha"] is None for g in plan["groups"].values()):
        return
    sessions = {s["session_id"]: s for s in load_sessions(plan["manifest"]["path"], plan["manifest"]["sha256"],
                                                          check_images=False)}
    selector = build_selector(args, plan)

    def one(sid):
        s = sessions[sid]
        return sid, selector.select(sid, s["instructions"][:1], [load_source(s["source_path"])],
                                    retry_paused=args.retry_paused)["status"]

    with ThreadPoolExecutor(max_workers=args.vlm_concurrency) as pool:
        counts = collections.Counter(status for _, status in pool.map(one, plan["sessions"]))
    print(json.dumps({"state": "prefetched_first_turn", **counts, **selector.counters}))


# ---------------------------------------------------------------------------------------
def scan(output, plan):
    """Fast progress from turn JSON files only."""
    rows = collections.defaultdict(lambda: collections.Counter())
    by_source = collections.defaultdict(collections.Counter)
    for group in plan["groups"]:
        for meta in (Path(output) / "results" / group).glob("*/*/turn_*.json"):
            rows[group]["turns"] += 1
            by_source[group][meta.parent.parent.name] += 1
    return rows, by_source


def status(args):
    output = Path(args.output)
    plan = read(output / "plan.json")
    rows, by_source = scan(output, plan)
    total = plan["turns_per_group"]
    workers = []
    for spec in plan["workers"]:
        path = output / "workers" / f"w{spec['worker']}" / "status.json"
        if path.exists():
            workers.append(read(path))
            continue
        inherited = plan.get("inherited", {}).get("turns", {})
        count = sum(inherited.get(g, {}).get(sid, 0) for g, sid in spec["units"])
        state = "inherited_complete" if count == spec["turns"] and count else "not_started"
        workers.append({"worker": spec["worker"], "state": state, "turns_done": count, "turns_total": spec["turns"]})
    alerts = []
    for path in sorted(output.glob("workers/w*/alerts.jsonl")):
        alerts += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    done = sum(r["turns"] for r in rows.values())
    rate = sum(w.get("turns_last_hour", 0) for w in workers)
    report = {"run": plan["run_id"], "turns_done": done, "turns_total": total * len(plan["groups"]),
              "groups": {g: f"{rows[g]['turns']}/{total}" for g in plan["groups"]},
              "turns_last_hour": rate,
              "eta_hours": round((total * len(plan["groups"]) - done) / rate, 2) if rate else None,
              "workers": [{k: w.get(k) for k in ("worker", "state", "updated_utc", "turns_done", "turns_total",
                                                  "active", "waiting_vlm", "ready", "units_paused", "units_failed",
                                                  "median_turn_seconds", "vlm", "error")} for w in workers],
              "alerts": len(alerts), "recent_alerts": alerts[-5:], "vlm_provider": vlm_runtime(output, plan)[0]}
    if args.by_source:
        report["by_source"] = {g: dict(c) for g, c in by_source.items()}
    print(json.dumps(report, ensure_ascii=False, indent=2))


def validate(args):
    """Light acceptance: coverage, history chain, protocol identity, selection and intervention evidence."""
    output = Path(args.output)
    plan = checked_plan(output, accept_source_change=True)
    sessions = {s["session_id"]: s for s in load_sessions(plan["manifest"]["path"], plan["manifest"]["sha256"],
                                                          check_images=False)}
    selector = focus.Selector(plan["selector"]["store"])
    from PIL import Image

    problems, missing = [], []
    summary = collections.defaultdict(collections.Counter)
    checked = 0
    for group, config in plan["groups"].items():
        for sid in plan["sessions"]:
            session = sessions[sid]
            directory = output / "results" / group / session["dataset"] / session["id"]
            turns = min(plan["max_turns"], len(session["instructions"]))
            try:
                spec = read(directory / "session.json")
                hashes = [spec["source_hash"]]
            except OSError:
                missing.append(f"{group}:{sid}:all")
                continue
            for turn in range(1, turns + 1):
                meta_path = directory / f"turn_{turn}.json"
                if not meta_path.exists():
                    missing.append(f"{group}:{sid}:{turn}")
                    break
                where = f"{group}:{sid}:{turn}"
                try:
                    meta = read(meta_path)
                    with Image.open(directory / f"turn_{turn}.png") as image:
                        output_hash = image_hash(image)
                    require(meta["output_hash"] == output_hash and meta["input_hashes"] == hashes, "history chain")
                    require(meta["seed"] == derive_seed(SETTINGS.seed, sid, "noise", turn)
                            and meta["backend"]["seed"] == meta["seed"], "seed")
                    require(meta["group_config"] == config
                            and meta["plan_fingerprint"] == result_fingerprint(plan, group, sid, turn), "group")
                    require(meta["backend"]["system_prompt_sha256"] == SYSTEM_SHA256, "system prompt")
                    expected = history_segments(session["instructions"][:turn], version=CHAT_PROTOCOL_VERSION)
                    texts = [(r.role, r.turn, r.text) for r in expected if r.kind == "text"]
                    pos = [(r["role"], r["turn"], r["text"]) for r in meta["backend"]["positive_trace"] if r["kind"] == "text"]
                    neg = [(r["role"], r["turn"], r["text"]) for r in meta["backend"]["negative_trace"] if r["kind"] == "text"]
                    require(pos == texts, "positive text order")
                    require(neg == [t for t in texts if t[0] != "current"], "CFG reference text")
                    ev = meta["intervention"]
                    source = session["dataset"]
                    if config["alpha"] is None:
                        require(meta["vlm"] is None and ev is None, "baseline must not intervene")
                    else:
                        vlm = meta["vlm"]
                        fingerprint = focus.digest(focus.request_identity(sid, session["instructions"][:turn], hashes))
                        stored = selector.lookup(fingerprint)
                        require(vlm["fingerprint"] == fingerprint and stored and stored["status"] == "valid"
                                and stored["selection"] == vlm["selection"], "VLM answer identity")
                        require(ev["alpha"] == config["alpha"] and ev["tokens"] == config["tokens"], "intervention arm")
                        require(ev["status"] in ("passed", "no_keys"), "intervention status")
                        if ev["status"] == "passed":
                            require(ev["intervened_positions"] == ev["steps"] * ev["layers"] and ev["checks"], "coverage")
                        sel = vlm["selection"]
                        summary[(group, source)]["turns"] += 1
                        summary[(group, source)]["history_needed"] += sel["history"]["needed"]
                        summary[(group, source)]["global"] += sel["edit_scope"] == "global"
                        summary[(group, source)]["no_keys"] += ev["status"] == "no_keys"
                        summary[(group, source)]["reused_answer"] += vlm["reused"]
                        summary[(group, source)]["repaired_or_retried"] += (vlm["adopted_attempt"] or 1) > 1 or bool(vlm["format_repair"])
                except (ValueError, KeyError, OSError, TypeError) as exc:
                    problems.append({"where": where, "error": str(exc)})
                    break
                hashes.append(meta["output_hash"])
                checked += 1
    total = plan["turns_per_group"] * len(plan["groups"])
    complete = not missing and not problems and checked == total
    receipt = {"status": "passed" if complete else ("partial" if not problems else "problems"),
               "checked_turns": checked, "expected_turns": total, "missing": missing[:200],
               "missing_count": len(missing), "problems": problems[:200], "problem_count": len(problems),
               "selection_summary": {f"{g}/{s}": dict(c) for (g, s), c in sorted(summary.items())},
               "validated_utc": utc(), "plan_fingerprint": plan["fingerprint"]}
    write(output / ("validation.json" if complete else "validation-partial.json"), receipt)
    print(json.dumps({k: receipt[k] for k in ("status", "checked_turns", "expected_turns", "missing_count", "problem_count")}))
    return 0 if complete or (args.partial and not problems) else 1


def launch(args):
    output = Path(args.output).resolve()
    plan = checked_plan(output, args.accept_source_change)
    workers = args.workers if args.workers else [w["worker"] for w in plan["workers"]]
    session = args.tmux_session or f"exp1lance-{plan['run_id']}"
    script = REPO / "scripts/exp1_lance_worker.sh"
    exists = subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode == 0
    extra = []
    for flag in ("accept_source_change", "retry_paused", "retry_failed"):
        if getattr(args, flag):
            extra.append("--" + flag.replace("_", "-"))
    extra += ["--max-active", str(args.max_active), "--vlm-concurrency", str(args.vlm_concurrency),
              "--vlm-request-interval", str(args.vlm_request_interval)]
    for worker in workers:
        name = f"w{worker}"
        command = " ".join(["bash", str(script), str(output), str(worker), *extra])
        if not exists:
            subprocess.run(["tmux", "new-session", "-d", "-s", session, "-n", name, command], check=True)
            exists = True
        else:
            subprocess.run(["tmux", "new-window", "-d", "-t", session, "-n", name, command], check=True)
    print(json.dumps({"state": "launched", "tmux_session": session, "workers": workers}))
