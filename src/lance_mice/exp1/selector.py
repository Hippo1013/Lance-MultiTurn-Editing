"""exp1 VLM focus selector: frozen prompt, request, validation and validity loop.

Shared by the Lance and BAGEL exp1 repositories. Keep this file and
``focus_prompt.txt`` byte-identical in both: the request identity contains the
selector configuration, so a divergent copy would stop answers being reused
across models. Rules live in the UMM workspace,
``多轮次图像编辑/exp1/docs/VLM关注区域选择/选择规则.md``.

The module only needs Pillow and ``requests``; it imports no model code.
"""
from __future__ import annotations

import base64
import fcntl
import hashlib
import io
import json
import math
import os
import random
import threading
import time
from pathlib import Path

VERSION = "exp1-focus-selector-v1"
MODEL = "Qwen/Qwen3.8-27B"
ENDPOINT = "https://api.siliconflow.cn/v1/chat/completions"
PROVIDERS = {
    "siliconflow": (ENDPOINT, MODEL, "x-siliconcloud-trace-id"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", "qwen3.8-27b", "x-request-id"),
}
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 16384}
THINKING = {"enable_thinking": True, "thinking_budget": 16384}
MAX_PIXELS = 1_048_576
MAX_IMAGES = 10
BASE_SEED = 42
RNG_NAMESPACE = "lance-history-v1"
KINDS = ("coreference", "persistent_constraint", "visual_history")
PROMPT_BYTES = Path(__file__).with_name("focus_prompt.txt").read_bytes()
PROMPT = PROMPT_BYTES.decode("utf-8")
PROMPT_SHA256 = "4af1283d8158248ec34b66be86eb912f076db82b5ec06e717e44af96a3217808"
if hashlib.sha256(PROMPT_BYTES).hexdigest() != PROMPT_SHA256:
    raise RuntimeError("The frozen exp1 focus prompt changed")
MAX_CORRECTIONS = 3
MAX_NEW_REQUESTS = 3
MAX_ABNORMAL_FINISH = 6
MAX_TRANSPORT_FAILURES = 20
REQUEST_TIMEOUT = (15, 900)
FORMAT_REPAIR = "append-missing-container-closers-v1"

# Preserve the frozen store namespace for previously adopted answers.
CONFIG = {
    "version": VERSION, "model": MODEL, "endpoint": ENDPOINT, "prompt_sha256": PROMPT_SHA256,
    "sampling": SAMPLING, "thinking": THINKING, "stream": False,
    "images": {"max_pixels": MAX_PIXELS, "resize": "lanczos-only-above-max-pixels",
               "encoding": "png-data-url", "orientation": "exif-transposed-rgb"},
    "labels": "I0 [原图|原图，即最新图片] / I(n-1) [最新图片] / Tk [历史指令|当前指令]",
    "seed": {"base": BASE_SEED, "namespace": RNG_NAMESPACE,
             "first_sample": "derive(42, session, 'focus', turn)",
             "later_samples": "derive(42, session, 'focus-retry-turn-<turn>', sample)"},
    "validity": {"corrections": MAX_CORRECTIONS, "new_requests": MAX_NEW_REQUESTS,
                 "format_repair": FORMAT_REPAIR, "thinking_in_followups": False},
}


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


IDENTITY = digest(CONFIG)


def derive_seed(base, session_id, domain, index):
    """Same derivation as lance_mice.protocol.derive_seed (tested first-turn seeds)."""
    return int(digest([RNG_NAMESPACE, base, session_id, domain, index])[:16], 16) & ((1 << 63) - 1)


def attempt_seed(session_id, turn, sample_number):
    if sample_number == 1:
        return derive_seed(BASE_SEED, session_id, "focus", turn)
    return derive_seed(BASE_SEED, session_id, f"focus-retry-turn-{turn}", sample_number)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def image_hash(image):
    """RGB pixel identity, identical to lance_mice.images.image_hash."""
    rgb = image.convert("RGB")
    h = hashlib.sha256(f"RGB:{rgb.width}:{rgb.height}:".encode())
    h.update(rgb.tobytes())
    return h.hexdigest()


def prompted_png(image):
    """RGB PNG bytes, downscaled only above the pixel cap; boxes stay normalized."""
    from PIL import Image

    image = image.convert("RGB")
    width, height = image.size
    if width * height > MAX_PIXELS:
        scale = math.sqrt(MAX_PIXELS / (width * height))
        new_width = min(MAX_PIXELS, max(1, int(width * scale)))
        new_height = min(MAX_PIXELS // new_width, max(1, int(height * scale)))
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue(), image.size


def user_content(urls, instructions):
    n = len(instructions)
    if n < 1 or len(urls) != n or n > MAX_IMAGES:
        raise ValueError("Need one image per instruction, at most ten")
    content = []
    for i, url in enumerate(urls):
        if i == 0:
            label = "I0 [原图，即最新图片]" if n == 1 else "I0 [原图]"
        elif i == n - 1:
            label = f"I{i} [最新图片]"
        else:
            label = f"I{i}"
        tag = "当前指令" if i == n - 1 else "历史指令"
        content += [{"type": "text", "text": label},
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": f"T{i + 1} [{tag}]:\n{instructions[i]}"}]
    return content


def messages(urls, instructions):
    return [{"role": "system", "content": PROMPT},
            {"role": "user", "content": user_content(urls, instructions)}]


def correction(original, errors):
    violations = "\n".join(f"- {message}" for _, message in errors)
    return [
        {"role": "assistant", "content": original if isinstance(original, str) else ""},
        {"role": "user", "content": "你的上一条回答不符合以下要求：\n" + violations
         + "\n请对照输入的图片和指令修正，只输出修正后的完整JSON对象。"},
    ]


def decode_focus_json(content):
    """Parse; otherwise only append missing closing brackets at the end."""
    try:
        return json.loads(content), None
    except json.JSONDecodeError as original:
        stack, quoted, escaped = [], False, False
        for char in content:
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in "{[":
                stack.append("}" if char == "{" else "]")
            elif char in "}]":
                if not stack or char != stack.pop():
                    raise original
        if quoted or escaped or not stack:
            raise original
        suffix = "".join(reversed(stack))
        try:
            parsed = json.loads(content + suffix)
        except json.JSONDecodeError:
            raise original
        return parsed, {"policy": FORMAT_REPAIR, "appended_suffix": suffix,
                        "original_content_sha256": sha256(content.encode()),
                        "completed_content_sha256": sha256((content + suffix).encode())}


def valid_box(box):
    return (isinstance(box, list) and len(box) == 4
            and all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1000 for v in box)
            and box[0] < box[2] and box[1] < box[3])


def validate(value, turn):
    """Return (errors, ignored extra fields) for the selection rules of turn n."""
    errors, extras = [], []

    def object_fields(obj, name, fields):
        if not isinstance(obj, dict):
            errors.append((name + ".type", f"{name} 必须是对象"))
            return False
        for field in fields:
            if field not in obj:
                errors.append((name + ".missing", f"{name} 缺少字段 {field}"))
        extras.extend(f"{name}.{field}" for field in sorted(obj.keys() - set(fields)))
        return True

    if not object_fields(value, "根对象", ("history", "instructions", "edit_scope", "regions")):
        return errors, extras
    history = value.get("history")
    needed, kinds = None, []
    if object_fields(history, "history", ("needed", "kinds", "reason")):
        needed, kinds = history.get("needed"), history.get("kinds")
        if type(needed) is not bool:
            errors.append(("history.needed.type", "history.needed 必须为布尔值"))
        if turn == 1 and needed is True:
            errors.append(("history.needed.first_turn", "第1轮不存在历史，history.needed 必须为 false"))
        if not isinstance(kinds, list) or any(not isinstance(k, str) or k not in KINDS for k in kinds):
            errors.append(("history.kinds.value", "history.kinds 必须为由允许类别组成的数组"))
            kinds = []
        elif len(set(kinds)) != len(kinds):
            errors.append(("history.kinds.duplicate", "history.kinds 不得重复"))
        if type(needed) is bool and needed != bool(kinds):
            errors.append(("history.kinds.consistency", "history.kinds 必须在 needed 为 true 时非空，为 false 时为空"))
        if not isinstance(history.get("reason"), str):
            errors.append(("history.reason.type", "history.reason 必须是字符串"))
    instructions = value.get("instructions")
    allowed_instructions = {f"T{i}" for i in range(1, turn)}
    if not isinstance(instructions, list) or any(
            not isinstance(i, str) or i not in allowed_instructions for i in instructions):
        errors.append(("instructions.value", "instructions 必须为历史指令 ID 数组，且不得含当前指令"))
    else:
        if len(set(instructions)) != len(instructions):
            errors.append(("instructions.duplicate", "instructions 不得重复"))
        if needed is False and instructions:
            errors.append(("instructions.without_history", "history.needed 为 false 时 instructions 必须为空"))
    scope = value.get("edit_scope")
    if scope not in ("local", "global"):
        errors.append(("edit_scope.value", "edit_scope 必须为 local 或 global"))
    regions = value.get("regions")
    if not isinstance(regions, list):
        errors.append(("regions.type", "regions 必须是数组"))
        return errors, extras
    image_ids = set()
    latest = f"I{turn - 1}"
    allowed_images = {f"I{i}" for i in range(turn)}
    for index, region in enumerate(regions):
        name = f"regions[{index}]"
        if not object_fields(region, name, ("image_id", "box", "reason")):
            continue
        image_id = region.get("image_id")
        if not isinstance(image_id, str) or image_id not in allowed_images:
            errors.append(("regions.id.value", f"{name}.image_id 必须是本轮真实图像 ID"))
        else:
            image_ids.add(image_id)
        if not valid_box(region.get("box")):
            errors.append(("regions.box.coords",
                           f"{name}.box 必须有四个有限数字，坐标在 0–1000 之间且左上坐标小于右下坐标"))
        if not isinstance(region.get("reason"), str):
            errors.append(("regions.reason.type", f"{name}.reason 必须是字符串"))
    if image_ids - {latest} and "visual_history" not in kinds:
        errors.append(("regions.history_without_kind", "历史图只在 kinds 包含 visual_history 时出现"))
    if scope == "global" and latest in image_ids:
        errors.append(("regions.global_latest", f"global 编辑不得选择最新图 {latest}"))
    if scope == "local" and regions and latest not in image_ids:
        errors.append(("regions.local_missing_latest", f"local 编辑有区域选择时必须包含 {latest}"))
    return errors, extras


def inspect_answer(content, turn):
    """Return (selection or None, errors, ignored extras, format repair)."""
    if not isinstance(content, str) or not content.strip().startswith("{"):
        return None, [("json.object", "最终回答必须是单个 JSON 对象")], [], None
    try:
        value, repair = decode_focus_json(content.strip())
    except json.JSONDecodeError as exc:
        position = f"第 {exc.lineno} 行第 {exc.colno} 列，字符偏移 {exc.pos}"
        return None, [("json.syntax", f"JSON 解析错误（{position}）：{exc.msg}")], [], None
    errors, extras = validate(value, turn)
    if errors:
        return None, errors, extras, repair
    selection = {
        "history": {k: value["history"][k] for k in ("needed", "kinds", "reason")},
        "instructions": value["instructions"],
        "edit_scope": value["edit_scope"],
        "regions": [{k: region[k] for k in ("image_id", "box", "reason")} for region in value["regions"]],
    }
    return selection, [], extras, repair


def request_identity(session_id, instructions, image_hashes):
    if len(instructions) != len(image_hashes):
        raise ValueError("One input image per instruction")
    return {"selector": IDENTITY, "session_id": session_id,
            "instructions": list(instructions), "image_hashes": list(image_hashes)}


class FatalAPIError(RuntimeError):
    """Authentication or account failure; every later request would fail too."""


def _write(path, data):
    staging = path.with_name(path.name + ".part")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(path)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Selector:
    """Identity-keyed answer store with the rule-defined validity guarantee.

    Store layout: ``<store>/<fp[:2]>/<fp>/`` holds ``identity.json``, every
    ``attempt-NNN/{request,response,check}.json`` and ``result.json``. Request
    archives reference images as ``sha256:<hex>``; the PNG bytes actually sent
    are kept once under ``<store>/images/``.
    """

    def __init__(self, store, key_file=None, concurrency=8, *, before_request=None, provider="siliconflow"):
        self.store = Path(store)
        self.provider = provider
        self.endpoint, self.request_model, self.trace_header = PROVIDERS[provider]
        self.key_file = None if key_file is None else Path(key_file)
        self._key = None
        self._fatal_error = None
        self._local = threading.local()
        self.limit = threading.BoundedSemaphore(max(1, int(concurrency)))
        self.before_request = before_request
        self.counters = {"requests": 0, "rate_limited": 0, "transport": 0}
        self._counter_lock = threading.Lock()

    # ---- credentials and transport -------------------------------------------------
    def _api_key(self):
        if self._key is None:
            if self.key_file is None:
                raise FatalAPIError("No API key file configured")
            try:
                stat = self.key_file.stat()
            except OSError as exc:
                raise FatalAPIError(f"API key file unavailable: {exc}") from None
            if stat.st_mode & 0o077 or stat.st_uid != os.getuid():
                raise FatalAPIError("API key file must be owned by this user with mode 0600")
            key = self.key_file.read_text().strip()
            if not key or any(c.isspace() for c in key):
                raise FatalAPIError("API key file is empty or malformed")
            self._key = key
        return self._key

    def _http(self):
        session = getattr(self._local, "session", None)
        if session is None:
            import certifi
            import requests

            session = requests.Session()
            session.trust_env = False
            session.verify = certifi.where()
            session.headers.update({"Authorization": f"Bearer {self._api_key()}",
                                    "Content-Type": "application/json"})
            self._local.session = session
        return session

    def _count(self, name):
        with self._counter_lock:
            self.counters[name] = self.counters.get(name, 0) + 1

    def _check_api_available(self):
        if self._fatal_error is not None:
            raise FatalAPIError(self._fatal_error)

    def _post(self, payload, attempt_dir, archived_payload):
        import requests

        sent = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        request_sha256 = sha256(sent)
        with self.limit:
            self._check_api_available()
            try:
                session = self._http()
            except FatalAPIError as exc:
                self._fatal_error = str(exc)
                raise
            if self.before_request is not None:
                self.before_request()
            # Another request can fail while this thread is waiting for a slot.
            self._check_api_available()
            attempt_dir.mkdir()
            _write(attempt_dir / "request.json", archived_payload)
            meta = {"called_at_utc": _utc(), "api_provider": self.provider, "endpoint": self.endpoint,
                    "requested_model": self.request_model, "request_sha256": request_sha256}
            start = time.monotonic()
            self._count("requests")
            try:
                response = session.post(self.endpoint, data=sent, timeout=REQUEST_TIMEOUT, allow_redirects=False)
            except (requests.ConnectionError, requests.Timeout) as exc:
                meta.update(transport_error=type(exc).__name__, elapsed_seconds=time.monotonic() - start)
                return meta, None, "transport"
            if response.status_code in (401, 402, 403):
                self._fatal_error = f"HTTP {response.status_code} from the VLM API"
        meta.update(http_status=response.status_code, elapsed_seconds=time.monotonic() - start,
                    trace_id=response.headers.get(self.trace_header),
                    response_sha256=sha256(response.content))
        (attempt_dir / "response.json").write_bytes(response.content)
        if response.status_code == 429:
            return meta, None, "rate_limited"
        if response.status_code in (401, 402, 403):
            return meta, None, "fatal"
        if 500 <= response.status_code < 600:
            return meta, None, "transport"
        if response.status_code != 200:
            return meta, None, "request_error"
        try:
            body = response.json()
            choice, = body["choices"]
            message = choice["message"]
            if not isinstance(message, dict) or not isinstance(choice.get("finish_reason"), str):
                raise TypeError("missing message or finish_reason")
        except (ValueError, TypeError, KeyError) as exc:
            meta["response_error"] = type(exc).__name__
            return meta, None, "transport"
        content, reasoning = message.get("content"), message.get("reasoning_content")
        meta.update(model=body.get("model"), response_id=body.get("id"), finish_reason=choice["finish_reason"],
                    usage=body.get("usage"), message_fields=sorted(message),
                    answer_characters=len(content) if isinstance(content, str) else None,
                    reasoning_characters=len(reasoning) if isinstance(reasoning, str) else None)
        return meta, message, "ok"

    # ---- store -----------------------------------------------------------------------
    def directory(self, fingerprint):
        return self.store / fingerprint[:2] / fingerprint

    def _image_urls(self, images):
        urls, refs, sizes = [], [], []
        (self.store / "images").mkdir(parents=True, exist_ok=True)
        for image in images:
            png, size = prompted_png(image)
            digest_hex = sha256(png)
            path = self.store / "images" / f"{digest_hex}.png"
            if not path.exists():
                staging = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.part")
                staging.write_bytes(png)
                staging.replace(path)
            urls.append("data:image/png;base64," + base64.b64encode(png).decode("ascii"))
            refs.append("sha256:" + digest_hex)
            sizes.append(list(size))
        return urls, refs, sizes

    @staticmethod
    def _archived(payload, urls, refs):
        swap = dict(zip(urls, refs))
        archived = json.loads(json.dumps(payload))
        for message in archived["messages"]:
            if isinstance(message.get("content"), list):
                for part in message["content"]:
                    if part.get("type") == "image_url":
                        part["image_url"]["url"] = swap[part["image_url"]["url"]]
        return archived

    def lookup(self, fingerprint):
        path = self.directory(fingerprint) / "result.json"
        return _read(path) if path.exists() else None

    def select(self, session_id, instructions, images, *, retry_paused=False):
        """Return the adopted result for this exact input, requesting it if needed."""
        turn = len(instructions)
        identity = request_identity(session_id, instructions, [image_hash(im) for im in images])
        fingerprint = digest(identity)
        directory = self.directory(fingerprint)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (directory / "identity.json").exists():
                if _read(directory / "identity.json") != identity:
                    raise ValueError(f"VLM store identity collision: {directory}")
            else:
                _write(directory / "identity.json", identity)
            result = self.lookup(fingerprint)
            if result is not None and result["status"] == "valid":
                return dict(result, reused=True)
            if result is not None and not retry_paused:
                return dict(result, reused=True)
            if result is not None:
                (directory / "result.json").replace(directory / f"result-paused-{time.time_ns()}.json")
            attempts = sorted(directory.glob("attempt-*"))
            for attempt in attempts:
                check = attempt / "check.json"
                if check.exists() and _read(check).get("status") == "valid":
                    adopted = _read(check)
                    result = {"status": "valid", "fingerprint": fingerprint, "identity": identity,
                              "turn": turn, "adopted_attempt": adopted["attempt"],
                              "selection": adopted["selection"], "format_repair": adopted.get("format_repair"),
                              "api_provider": adopted.get("api_provider", "siliconflow"),
                              "attempts": len(attempts), "completed_utc": _utc(), "resumed": True}
                    _write(directory / "result.json", result)
                    return dict(result, reused=False)
            result = self._loop(session_id, instructions, images, turn, identity, fingerprint,
                                directory, len(attempts))
            return dict(result, reused=False)

    def _loop(self, session_id, instructions, images, turn, identity, fingerprint, directory, previous):
        urls, refs, sizes = self._image_urls(images)
        initial = messages(urls, instructions)
        conversation, kind = initial, "initial"
        sample_number = previous + 1
        corrections = new_requests = transport = abnormal = 0
        attempts = []
        started = time.monotonic()

        def finish(status, reason=None, adopted=None):
            result = {"status": status, "fingerprint": fingerprint, "identity": identity, "turn": turn,
                      "prompt_image_sizes": sizes, "attempt_summary": attempts,
                      "seconds": time.monotonic() - started, "completed_utc": _utc()}
            if reason:
                result["reason"] = reason
            if adopted is not None:
                result.update(adopted_attempt=adopted["attempt"], selection=adopted["selection"],
                              format_repair=adopted.get("format_repair"), api_provider=adopted["api_provider"])
            _write(directory / "result.json", result)
            return result

        while True:
            number = previous + len(attempts) + 1
            attempt_dir = directory / f"attempt-{number:03}"
            seed = attempt_seed(session_id, turn, sample_number)
            payload = {"model": self.request_model, "messages": conversation, **SAMPLING, "seed": seed,
                       **THINKING, "stream": False}
            meta, message, outcome = self._post(payload, attempt_dir, self._archived(payload, urls, refs))
            meta.update(attempt=number, request_kind=kind, seed=seed, sample_number=sample_number, turn=turn)
            attempts.append({"attempt": number, "kind": kind})
            if message is None:
                meta["status"] = {"rate_limited": "rate_limited", "transport": "no_reply",
                                  "fatal": "fatal", "request_error": "request_error"}[outcome]
                attempts[-1]["status"] = meta["status"]
                _write(attempt_dir / "check.json", meta)
                if outcome == "fatal":
                    raise FatalAPIError(f"HTTP {meta.get('http_status')} from the VLM API")
                if outcome == "request_error":
                    return finish("paused", f"http_{meta.get('http_status')}")
                if outcome == "rate_limited":
                    self._count("rate_limited")
                    time.sleep(random.uniform(10, 40))
                else:
                    self._count("transport")
                    transport += 1
                    if transport >= MAX_TRANSPORT_FAILURES:
                        return finish("paused", "transport_failures")
                    time.sleep(min(5 * 2 ** (transport - 1), 120) * random.uniform(0.8, 1.2))
                kind = "retry"
                continue
            transport = 0
            if meta.get("model") != self.request_model:
                meta["status"] = "model_mismatch"
                attempts[-1]["status"] = meta["status"]
                _write(attempt_dir / "check.json", meta)
                return finish("paused", "model_mismatch")
            if meta["finish_reason"] != "stop":
                meta["status"] = "truncated" if meta["finish_reason"] == "length" else "abnormal_finish"
                attempts[-1]["status"] = meta["status"]
                _write(attempt_dir / "check.json", meta)
                abnormal += 1
                if abnormal > MAX_ABNORMAL_FINISH:
                    return finish("paused", "abnormal_finish")
                kind, sample_number = "retry_finish", sample_number + 1
                continue
            content = message.get("content")
            selection, errors, extras, repair = inspect_answer(content, turn)
            meta.update(status="valid" if selection is not None else "invalid", errors=errors,
                        ignored_extra_fields=extras, format_repair=repair)
            if selection is not None:
                meta["selection"] = selection
            attempts[-1]["status"] = meta["status"]
            _write(attempt_dir / "check.json", meta)
            if selection is not None:
                return finish("valid", adopted=meta)
            sample_number += 1
            if corrections < MAX_CORRECTIONS:
                conversation = conversation + correction(content, errors)
                corrections += 1
                kind = "correction"
            elif new_requests < MAX_NEW_REQUESTS:
                conversation, corrections, kind = initial, 0, "new_request"
                new_requests += 1
            else:
                return finish("paused", "validity_exhausted")
