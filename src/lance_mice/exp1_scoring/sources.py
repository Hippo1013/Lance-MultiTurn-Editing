"""Per-benchmark scoring stages. Each runs the official evaluator code.

Stage functions receive a ``Context`` (see worker.py) and return a JSON-able
result. Judge-backed stages raise if their ledger recorded any transport
failure, so a native fallback answer is never stored as a score.
"""
from __future__ import annotations

import base64
import functools
import json
import os
import re
import shutil
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

from .common import load_functions, load_module, read_json, write_json
from .judge import JUDGE_BASE, judge_route, openai_proxy, response_text, route_requests

# Omni QA judge completion prompt approved for exp0 (the official repo ships no QA answering judge).
OMNI_QA_PROMPT = ("Given the image, determine whether the provided answer is semantically correct for the question.\n"
                  "Question: {question}\nAnswer: {correct_answer}\nReturn only True or False.")
# OCCUR instruction-faithfulness prompt, transcribed verbatim from Figure 11 of arXiv:2607.07051v1.
OCCUR_IF_PROMPT = (
    "You are an image-editing instruction-following evaluator.\n\n"
    "You will receive:\n"
    "- The image before the target edit.\n"
    "- The current edited image to evaluate.\n"
    "- The editing instruction for the target turn.\n"
    "Judge only whether the current edited image follows the target editing instruction. This is an "
    "instruction-following evaluation, not an image-quality, preservation, or visual-consistency evaluation.\n"
    "Use the before-edit image only as reference for the requested edit.\n"
    "Use the following 0-3 score:\n"
    "3: Perfect or near-perfect. The requested edit is clearly correct and matches the instruction.\n"
    "2: Mostly or partially correct. The main requested change is present, but there may be minor visual "
    "imperfections, missing details, wrong attributes, or placement errors.\n"
    "1: Weak. Some relevant attempt is visible, but major requirements are missing or wrong.\n"
    "0: Failed. The requested edit is absent, contradictory, or the image is unusable.\n"
    "Return only valid JSON. Do not wrap it in markdown.")
# Project completion: the paper prints no JSON keys; these follow the released run_eval_if.py reader.
OCCUR_IF_FORMAT = '\nJSON keys: {"final_compliance": <integer 0-3>, "final_reason": "<short reason>"}'
OCCUR_MODEL_NAME = "exp1"


class StageError(RuntimeError):
    kind = "native_error"


class TransportFailure(StageError):
    kind = "transport_failure"


def data_url(path, mime="image/png"):
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def ensure_no_failure(ctx):
    if ctx.ledger is not None and ctx.ledger.failure:
        raise TransportFailure(ctx.ledger.failure)
    if ctx.detector_failures:
        raise TransportFailure(f"Detector failures: {ctx.detector_failures[:3]}")


def fresh_dir(path):
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def disable_hub_kernels():
    # The optional Hub-kernels plugin targets Transformers 5; standard Torch kernels are used instead (as in exp0).
    sys.modules["kernels"] = None
    import transformers.utils.import_utils as imports

    imports._kernels_available = False


# ---------------------------------------------------------------- MSE-Bench
def mse_judge(ctx):
    import openai
    import random
    import time
    import traceback
    from PIL import Image

    source = ctx.sources / "mse" / "evaluation"
    utils = load_module("native_mse_utils", source / "utils.py")
    record = ctx.session["native"]["record"]
    index = record["index"]
    scratch = fresh_dir(ctx.stage_dir / "native")
    data_dir, gen_dir = scratch / "data", scratch / "generated"
    data_dir.mkdir()
    gen_dir.mkdir()
    # The official script saves the dataset PIL image as `{index}.jpg` (JPEG) before encoding.
    Image.open(ctx.images[0]).save(data_dir / f"{index}.jpg")
    for t, image in enumerate(ctx.images[1:]):
        (gen_dir / f"{index}_turn{t}_rep0_seed{index}.png").symlink_to(image)
    with openai_proxy(ctx.ledger) as base:
        # Transport only: the native client keeps its request body; this sets where it connects.
        shim = SimpleNamespace(OpenAI=functools.partial(openai.OpenAI, base_url=base, timeout=7200, max_retries=0))
        namespace = {"openai": shim, "json": json, "os": os, "Image": Image, "random": random, "time": time,
                     "traceback": traceback, "parse_mixed_string": utils.parse_mixed_string,
                     "session_img_path_to_base64": utils.session_img_path_to_base64}
        native = load_functions(source / "compute_score.py", namespace,
                                names=("save_json", "read_json", "evaluate_with_gpt", "process_batch"),
                                assignments=("prompt_template", "NUM_TRY"),
                                identity_path=ctx.stage_dir / "function-identity.json")
        item = {"context": record["context"], "index": index, "img_paths": [f"{index}.jpg"]}
        args = SimpleNamespace(res_path=str(scratch / "native.json"), success_threshold=6)
        result = native.process_batch([(index, item)], str(data_dir), str(gen_dir), args,
                                      [("exp1-local", ctx.config["judge"]["model"])])
    ensure_no_failure(ctx)
    evaluation = result[0][1]
    unresolved = "error" in evaluation or "empty" in evaluation
    turns = {}
    for t in range(1, 6):
        value = evaluation.get(f"turn{t}")
        if isinstance(value, dict):
            turns[t] = {"prompt_following": value.get("prompt_following"), "consistency": value.get("consistency"),
                        "success": value.get("all"), "reason": value.get("reason")}
    return {"native_result": evaluation, "turns": turns, "unresolved": unresolved,
            "success_threshold": 6, "num_try": native.NUM_TRY}


# ---------------------------------------------------------------- MICE-Bench
def mice_score(ctx):
    disable_hub_kernels()
    from PIL import Image
    from werkzeug.serving import make_server

    source = ctx.sources / "mice"
    native = ctx.session["native"]
    row, category = native["row"], native["category"]
    turns = ctx.session["turns"]
    os.environ.update(
        DINOV3_PATH=ctx.models["dinov3-l16"], VLLM_MODEL_PATH=ctx.config["judge"]["model"], VLLM_URL=JUDGE_BASE,
        GROUNDINGDINO_URL=ctx.detector_url, VLM_TEMPERATURE="0.6", EDIVAL_GA_VLM_URL=JUDGE_BASE,
        EDIVAL_GA_TEMPERATURE="0.6", EDIVAL_IF_NUM_VOTES="1", EDIVAL_GA_NUM_VOTES="1",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    routes = {**judge_route(ctx.ledger), ctx.detector_url.rstrip("/") + "/detect": ctx.detector_handler}
    with route_requests(routes):
        service = load_module("native_mice_reward", source / "rewards/reward_server/edival_reward_server.py")
        if getattr(service, "DINOV3_BUNDLE", None) is None:
            raise StageError("MICE DINOv3 bundle failed to load")
        server = make_server("127.0.0.1", 0, service.app, threaded=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            os.environ["EDIVAL_SERVER_URL"] = f"http://127.0.0.1:{server.server_port}"
            client = load_module("native_mice_client", source / "flow_grpo/edival_client.py")
            rewards = load_functions(source / "flow_grpo/rewards.py", {}, names=("_strip_ga_prefix",),
                                     identity_path=ctx.stage_dir / "function-identity.json")
            images = [Image.open(p).convert("RGB") for p in ctx.images]
            metadata = [{k: row[k][t] for k in ("task_type", "formatted_instruction", "bg_consistency",
                                                 "unchanged_objects", "all_objects")} for t in range(turns)]
            # CC compares every turn against the original image (base image), as in the exp0 adapter.
            cc, cc_details = client.edival_cc_score_client()([images[0]] * turns, images[1:], metadata)
            ensure_no_failure(ctx)
            rows = []
            for t in range(turns):
                # In GA (CM) mode the official reward strips the global-rule prefix before IF.
                prompt = rewards._strip_ga_prefix(row["instruction"][t]) if category == "CM" else row["instruction"][t]
                if_score, if_details = client.edival_if_score_client()([images[t]], [images[t + 1]], [prompt],
                                                                      [metadata[t]])
                ensure_no_failure(ctx)
                if category == "CM":
                    ga, ga_details = client.edival_ga_score_client()([images[:t + 2]], [row["instruction"][:t + 1]])
                else:
                    ga, ga_details = client.edival_cu_score_client()([images[:t + 2]], [row["instruction"][:t + 1]],
                                                                    [row["formatted_instruction"][:t + 1]])
                ensure_no_failure(ctx)
                fallback = [v for details in (if_details, ga_details) for value in details.values()
                            for v in (value if isinstance(value, list) else [value]) if str(v).startswith("fallback:")]
                if fallback:
                    raise TransportFailure(f"Native MICE fallback retained: {fallback[:2]}")
                rows.append({"turn": t + 1, "IF": float(if_score[0]), "CC": float(cc[t]), "GA": float(ga[0]),
                             "IF_details": if_details, "GA_details": ga_details, "IF_prompt": prompt})
        finally:
            server.shutdown()
            thread.join()
            service.executor.shutdown(wait=True)
    ensure_no_failure(ctx)
    return {"category": category, "rows": rows, "cc_details": cc_details,
            "ga_client": "edival_ga_score_client" if category == "CM" else "edival_cu_score_client"}


# ---------------------------------------------------------------- Omni IIE Bench
def omni_qa_generate(ctx, instruction, key):
    """Official QA_generation.call_llm_api, run once per Omni turn; used only by the QA bank."""
    import requests
    import time
    from tqdm import tqdm

    source = ctx.sources / "omni" / "dataset_construction" / "QA_generation.py"
    scope = {"os": os, "json": json, "time": time, "requests": requests, "tqdm": tqdm,
             "API_KEY": "exp1-local", "API_URL": JUDGE_BASE + "/chat/completions",
             "MODEL_ID": ctx.config["judge"]["model"]}
    native = load_functions(source, scope, names=("call_llm_api",),
                            assignments=("QA_GENERATION_PROMPT_TEMPLATE_V4", "MAX_RETRIES", "RETRY_DELAY"),
                            identity_path=ctx.stage_dir / "function-identity.json")
    with route_requests(judge_route(ctx.ledger)):
        qa = native.call_llm_api(instruction, key)
    ensure_no_failure(ctx)
    return qa


def parse_true_false(answer):
    match = re.match(r"^[\s\"'`*_(\[]*(true|false)\b", (answer or "").strip().lower())
    return None if match is None else match.group(1) == "true"


def omni_qa(ctx):
    bank = read_json(ctx.run / "qa-bank" / "bank.json")["entries"]
    rows = []
    with route_requests(judge_route(ctx.ledger)):
        for t in range(1, ctx.session["turns"] + 1):
            entry = bank[f"{ctx.session['session_id']}#{t}"]
            if entry["instruction"] != ctx.session["instructions"][t - 1]:
                raise StageError(f"QA bank instruction mismatch at turn {t}")
            decisions = []
            for item in entry["qa_pairs"]:
                payload = {"model": "exp1-judge", "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": data_url(ctx.images[t])}},
                    {"type": "text", "text": OMNI_QA_PROMPT.format(**item)}]}], "temperature": 0, "max_tokens": 16}
                body = ctx.ledger.call("/chat/completions", payload)
                raw = response_text("/chat/completions", body)
                decisions.append({"qa": item, "raw": raw, "value": parse_true_false(raw)})
            values = [d["value"] for d in decisions]
            qa = 0 if False in values else (1 if values and all(v is True for v in values) else None)
            rows.append({"turn": t, "QA": qa, "decisions": decisions})
    ensure_no_failure(ctx)
    return {"rows": rows, "implementation": "project QA completion prompt (exp0-approved)",
            "unresolved_turns": [r["turn"] for r in rows if r["QA"] is None]}


class OmniFidelity:
    """Official evaluate.process_sample with CLIP/LPIPS models loaded once per worker."""

    def __init__(self, sources, models, device, identity_path):
        disable_hub_kernels()
        import numpy as np
        import torch
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor

        self.mu = load_module("metrics_utils", sources / "omni/evaluation/metrics_utils.py")
        self.mu._DEVICE = device
        self.mu._CLIP_MODEL_HF = CLIPModel.from_pretrained(models["clip-b32"]).to(device)
        self.mu._CLIP_PROCESSOR_HF = CLIPProcessor.from_pretrained(models["clip-b32"])
        namespace = {"torch": torch, "np": np, "Image": Image, "os": os, "json": json, "mu": self.mu}
        self.native = load_functions(sources / "omni/evaluation/evaluate.py", namespace,
                                     names=("_resize_image", "_resize_mask", "process_sample"),
                                     assignments=("STANDARD_SIZE",), identity_path=identity_path)

    def __call__(self, ctx):
        assets = {a["official_path"]: a["path"] for a in ctx.session["assets"]}
        rows = []
        for t, record in enumerate(ctx.session["native"]["records"], 1):
            paths = {"sample_id": record["sample_id"], "img_target": assets[record["modified_image_path"]],
                     "mask_target": assets[record["target_mask_path"]], "img_gen": ctx.images[t]}
            result = self.native.process_sample(paths)
            if result is None:
                raise StageError(f"Omni process_sample returned None at turn {t}")
            rows.append({"turn": t, **{k: (float(v) if isinstance(v, (int, float)) else v) for k, v in result.items()}})
        return {"rows": rows, "standard_size": list(self.native.STANDARD_SIZE)}


# ---------------------------------------------------------------- OCCUR-Bench
class OccurVisualConsistency:
    """Official detection -> SAM -> visual-consistency chain, models loaded once per worker."""

    def __init__(self, sources, models, device, control_dir, identity_dir):
        os.environ.setdefault("YOLO_OFFLINE", "true")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(control_dir) / "ultralytics"))
        os.environ["TORCH_HOME"] = models["occur-torch-home"]
        disable_hub_kernels()
        sys.path.insert(0, str(sources / "clip"))
        import clip

        native_load = clip.load
        # YOLO-World encodes class prompts with OpenAI CLIP ViT-B/32; use the verified local checkpoint.
        clip.load = lambda name, device="cpu", jit=False, download_root=None: native_load(
            name, device=device, jit=jit, download_root=str(Path(models["openai-clip-b32"]).parent))
        evaluation = sources / "occur" / "evaluation"
        sys.path.insert(0, str(evaluation))
        self.detection = load_module("occur_run_detection", evaluation / "run_detection.py")
        self.segmentation = load_module("occur_run_segmentation", evaluation / "run_segmentation.py")
        self.vc = load_module("occur_run_eval_vc", evaluation / "run_eval_vc.py")
        from occur_eval.metrics_vc import VisualConsistencyMetrics
        from segment_anything import SamPredictor, sam_model_registry
        from ultralytics import YOLOWorld

        self.detector = YOLOWorld(models["yolov8l-worldv2"])
        self.detector.to("cuda")
        sam = sam_model_registry["vit_h"](checkpoint=models["sam-vit-h"])
        sam.to(device="cuda")
        self.predictor = SamPredictor(sam)
        self.metrics = VisualConsistencyMetrics(device="cuda", clip_model_name=models["clip-b32"])
        # The official mains construct models per call; hand them the already loaded ones.
        self.detection.YOLOWorld = lambda weight: self.detector
        self.segmentation.import_sam = lambda path: (lambda model: self.predictor, {"vit_h": lambda checkpoint: sam})
        identity = {}
        for name in ("run_detection.py", "run_segmentation.py", "run_eval_vc.py", "occur_eval/preprocess.py",
                     "occur_eval/metrics_vc.py"):
            from .common import sha256_file

            identity[name] = sha256_file(evaluation / name)
        write_json(Path(identity_dir) / "occur-evaluation-files.json", identity)

    def __call__(self, ctx):
        session_id = ctx.session["id"]
        scratch = fresh_dir(ctx.stage_dir / "native")
        predictions = scratch / "predictions" / OCCUR_MODEL_NAME
        predictions.mkdir(parents=True)
        for t, image in enumerate(ctx.images[1:], 1):
            (predictions / f"{session_id}_{OCCUR_MODEL_NAME}_turn{t}.png").symlink_to(image)
        original_dir = Path(ctx.session["native"]["original_image"]).parent
        scenarios_dir = Path(ctx.session["native"]["scenario_file"]).parent
        argv = sys.argv
        try:
            sys.argv = ["run_detection.py", "--predictions_dir", str(scratch / "predictions"),
                        "--scenarios_dir", str(scenarios_dir), "--original_image_dir", str(original_dir),
                        "--out_dir", str(scratch / "detections"), "--vis_dir", str(scratch / "detection_vis"),
                        "--yolo_weight", "cached", "--models", OCCUR_MODEL_NAME]
            self.detection.main()
            sys.argv = ["run_segmentation.py", "--models", OCCUR_MODEL_NAME,
                        "--detections_dir", str(scratch / "detections"), "--predictions_dir", str(scratch / "predictions"),
                        "--original_image_dir", str(original_dir), "--mask_dir", str(scratch / "masks"),
                        "--log_dir", str(scratch / "logs"), "--sam_ckpt", ctx.models["sam-vit-h"], "--device", "cuda"]
            self.segmentation.main()
        finally:
            sys.argv = argv
        detection_json = scratch / "detections" / OCCUR_MODEL_NAME / f"{session_id}_{OCCUR_MODEL_NAME}.json"
        if not detection_json.is_file():
            raise StageError("OCCUR detection JSON missing")
        result = self.vc.evaluate_single_session(detection_json, self.metrics, original_dir)
        if result is None:
            raise StageError("OCCUR evaluation skipped the session")
        detections = read_json(detection_json)
        clean = {k: (float(v) if hasattr(v, "item") or isinstance(v, float) else v) for k, v in result.items()}
        return {"vc": clean, "detections": detections}


def parse_occur_if(answer):
    text = (answer or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        value = json.loads(text)
    except ValueError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return None, None
        try:
            value = json.loads(match.group(0))
        except ValueError:
            return None, None
    score = value.get("final_compliance") if isinstance(value, dict) else None
    if isinstance(score, bool) or not isinstance(score, (int, float)) or score not in (0, 1, 2, 3):
        return None, value
    return int(score), value


def occur_if(ctx):
    rows = []
    for t in range(1, ctx.session["turns"] + 1):
        payload = {"model": "exp1-judge", "messages": [{"role": "user", "content": [
            {"type": "text", "text": OCCUR_IF_PROMPT + OCCUR_IF_FORMAT},
            {"type": "text", "text": "Image before the target edit:"},
            {"type": "image_url", "image_url": {"url": data_url(ctx.images[t - 1])}},
            {"type": "text", "text": "Current edited image to evaluate:"},
            {"type": "image_url", "image_url": {"url": data_url(ctx.images[t])}},
            {"type": "text", "text": f"Editing instruction for the target turn: {ctx.session['instructions'][t - 1]}"}]}],
            "temperature": 0, "max_tokens": 512}
        body = ctx.ledger.call("/chat/completions", payload)
        raw = response_text("/chat/completions", body)
        score, parsed = parse_occur_if(raw)
        rows.append({"turn": t, "IF": score, "raw": raw, "parsed": parsed})
    ensure_no_failure(ctx)
    return {"rows": rows, "unresolved_turns": [r["turn"] for r in rows if r["IF"] is None],
            "prompt": "OCCUR Figure 11 verbatim + project JSON-key completion"}


STAGES = {
    "mse": ("judge",),
    "mice": ("mice",),
    "omni": ("qa", "fidelity"),
    "occur": ("vc", "if"),
}
JUDGE_STAGES = {("mse", "judge"), ("mice", "mice"), ("omni", "qa"), ("occur", "if")}
GPU_STAGES = {("omni", "fidelity"), ("occur", "vc")}
