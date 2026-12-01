"""DashScope judge transport, per-task request ledger and in-process routing.

Native evaluators keep their prompts, image encodings, sampling fields, parsers
and call counts. This module only replaces where their HTTP requests go:

* ``Ledger.call`` stores every native request, replays a stored answer for an
  identical request when a task is resumed, and otherwise sends it once.
* ``JudgeClient`` adds what the hosted backend needs: the model id, an explicit
  ``enable_thinking=false`` (both models default to thinking on DashScope), and a
  downscale of images above 1,048,576 pixels (the exp0 judge server cap, also
  used by the exp1 selector). Requests that got no answer (429, 5xx, timeouts,
  dropped connections) are sent again; these are transport retries, never an
  extra vote. Authentication or billing errors stop the whole run.
* A failed call blocks the ledger. Native code that swallows the error and
  returns a fallback score is then rejected by the worker, so a transport
  failure can never be recorded as a model judgement.
"""
from __future__ import annotations

import base64
import binascii
import copy
import io
import json
import math
import random
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .common import (append_jsonl, canonical, file_lock, read_json, sha256_bytes, sha256_file, utc,
                     write_json, write_json_gz)

JUDGE_BASE = "http://exp1-judge.invalid/v1"
DEFAULT_JUDGE = {
    "provider": "dashscope",
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "model": "qwen3.8-flash",
    "key_file": "/home/chs/.config/dashscope/scoring_exp1_api_key",
    "extra_body": {"enable_thinking": False},
    "max_pixels": 1_048_576,
    "connect_timeout": 20,
    "read_timeout": 600,
    "max_attempts": 10,
    "backoff_base": 5.0,
    "backoff_cap": 120.0,
    "min_interval": 0.0,
}
FATAL_HTTP = {401, 402, 403}
FATAL_CODES = {"arrearage", "invalid_api_key", "invalidapikey", "accessdenied", "accessdenied.unpurchased",
               "unauthorized", "insufficient_quota", "billing", "account_overdue"}
MODERATION_MARKERS = ("data_inspection_failed", "datainspectionfailed", "inappropriate", "content_filter",
                      "green net")


class JudgeError(RuntimeError):
    kind = "transport"


class TransportExhausted(JudgeError):
    kind = "transport_exhausted"


class FatalAPIError(JudgeError):
    kind = "fatal_api"


class ProviderRefused(JudgeError):
    kind = "provider_refused"


class RequestRejected(JudgeError):
    kind = "request_rejected"


class LedgerBlocked(JudgeError):
    kind = "ledger_blocked"


def _error_code(body):
    if not isinstance(body, dict):
        return "", ""
    error = body.get("error") if isinstance(body.get("error"), dict) else body
    code = str(error.get("code") or error.get("type") or "")
    message = str(error.get("message") or "")
    return code, message


def _decode_data_url(url):
    if not isinstance(url, str) or not url.startswith("data:") or ";base64," not in url:
        return None, None
    header, data = url.split(",", 1)
    mime = header[5:].split(";")[0] or "application/octet-stream"
    try:
        return mime, base64.b64decode(data, validate=False)
    except (binascii.Error, ValueError):
        return None, None


def _image_parts(payload):
    """Yield (container, key) for every image URL in chat or responses payloads."""
    messages = payload.get("messages") if isinstance(payload, dict) else None
    for message in messages if isinstance(messages, list) else []:
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else []:
            if isinstance(part, dict) and part.get("type") == "image_url":
                holder = part.get("image_url")
                if isinstance(holder, dict):
                    yield holder, "url"
                else:
                    yield part, "image_url"
    items = payload.get("input") if isinstance(payload, dict) else None
    for message in items if isinstance(items, list) else []:
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else []:
            if isinstance(part, dict) and part.get("type") == "input_image":
                yield part, "image_url"


def externalize(payload, blob_root):
    """Copy of payload with image data URLs replaced by content-addressed blob refs."""
    value = copy.deepcopy(payload)
    for holder, key in _image_parts(value):
        mime, data = _decode_data_url(holder.get(key))
        if data is None:
            continue
        digest = sha256_bytes(data)
        path = Path(blob_root) / digest[:2] / digest
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + f".{time.time_ns()}.tmp")
            temp.write_bytes(data)
            temp.replace(path)
        holder[key] = f"blob:{mime}:sha256:{digest}:{len(data)}"
    return value


def _downscale(data, max_pixels):
    """Same rule as the exp1 selector: LANCZOS, only above the pixel cap, PNG out."""
    from PIL import Image

    image = Image.open(io.BytesIO(data))
    width, height = image.size
    if width * height <= max_pixels:
        return None
    image = image.convert("RGB")
    scale = math.sqrt(max_pixels / (width * height))
    new_width = min(max_pixels, max(1, int(width * scale)))
    new_height = min(max_pixels // new_width, max(1, int(height * scale)))
    image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue(), (width, height), (new_width, new_height)


class JudgeClient:
    def __init__(self, config: dict, run_root):
        self.config = {**DEFAULT_JUDGE, **(config or {})}
        self.run_root = Path(run_root)
        self.stop_file = self.run_root / "control" / "FATAL_API"
        self.pace_file = self.run_root / "control" / "judge-pace.json"
        self._session = None
        self._key = None
        self._local = threading.local()

    # -- preparation -------------------------------------------------
    def prepare(self, path, payload):
        backend = copy.deepcopy(payload)
        adaptations = []
        backend["model"] = self.config["model"]
        for key, value in (self.config.get("extra_body") or {}).items():
            if key not in backend:
                backend[key] = value
                adaptations.append({"set": key, "value": value})
        for holder, key in _image_parts(backend):
            mime, data = _decode_data_url(holder.get(key))
            if data is None:
                raise RequestRejected(f"Image is not a base64 data URL: {str(holder.get(key))[:80]}")
            scaled = _downscale(data, int(self.config["max_pixels"]))
            if scaled is not None:
                new, original, size = scaled
                holder[key] = "data:image/png;base64," + base64.b64encode(new).decode()
                adaptations.append({"downscaled": sha256_bytes(data), "from": original, "to": size,
                                    "rule": "lanczos-only-above-max-pixels"})
        return backend, adaptations

    # -- sending -----------------------------------------------------
    def _api_key(self):
        if self._key is None:
            key = Path(self.config["key_file"]).read_text().strip()
            if not key:
                raise FatalAPIError("Judge API key file is empty")
            self._key = key
        return self._key

    def _http(self):
        import requests

        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.trust_env = False  # domestic endpoint; never route through download proxies
            self._local.session = session
        return session

    def _pace(self):
        interval = float(self.config.get("min_interval") or 0)
        if interval <= 0:
            return
        with file_lock(self.pace_file.with_suffix(".lock")):
            last = 0.0
            if self.pace_file.exists():
                try:
                    last = float(read_json(self.pace_file)["last"])
                except (ValueError, KeyError, OSError):
                    last = 0.0
            wait = last + interval - time.time()
            if wait > 0:
                time.sleep(wait)
            write_json(self.pace_file, {"last": time.time()})

    def _backoff(self, attempt, retry_after=None):
        if retry_after:
            try:
                return min(float(retry_after), float(self.config["backoff_cap"]))
            except ValueError:
                pass
        base = float(self.config["backoff_base"]) * (2 ** (attempt - 1))
        return min(float(self.config["backoff_cap"]), base) * random.uniform(0.8, 1.2)

    def send(self, path, backend, attempts: list):
        import requests

        url = self.config["base_url"].rstrip("/") + path
        timeout = (float(self.config["connect_timeout"]), float(self.config["read_timeout"]))
        for number in range(1, int(self.config["max_attempts"]) + 1):
            if self.stop_file.exists():
                raise FatalAPIError(f"Run stopped by {self.stop_file}")
            self._pace()
            record = {"attempt": number, "started_utc": utc()}
            start = time.monotonic()
            try:
                response = self._http().post(url, json=backend, timeout=timeout, headers={
                    "Authorization": f"Bearer {self._api_key()}", "Content-Type": "application/json"})
            except (requests.ConnectionError, requests.Timeout) as exc:
                record.update(outcome="no_response", error=f"{type(exc).__name__}: {exc}"[:500],
                              seconds=round(time.monotonic() - start, 3))
                attempts.append(record)
                time.sleep(self._backoff(number))
                continue
            record.update(http_status=response.status_code, seconds=round(time.monotonic() - start, 3),
                          request_id=response.headers.get("x-request-id"))
            try:
                body = response.json()
            except ValueError:
                body = None
            if response.status_code == 200 and isinstance(body, dict) and ("choices" in body or "output" in body):
                record["outcome"] = "answered"
                attempts.append(record)
                return body
            code, message = _error_code(body)
            record.update(error_code=code, error_message=message[:500])
            lowered = (code + " " + message).lower()
            if response.status_code == 200:
                record["outcome"] = "malformed_200"
            elif response.status_code == 429 or response.status_code >= 500:
                record["outcome"] = "retryable_http"
            elif response.status_code in FATAL_HTTP or code.lower() in FATAL_CODES:
                record["outcome"] = "fatal"
                attempts.append(record)
                write_json(self.stop_file, {"time": utc(), "status": response.status_code, "code": code,
                                            "message": message[:500]})
                raise FatalAPIError(f"HTTP {response.status_code} {code}")
            elif any(marker in lowered for marker in MODERATION_MARKERS):
                record["outcome"] = "provider_refused"
                attempts.append(record)
                raise ProviderRefused(f"{code}: {message[:200]}")
            else:
                record["outcome"] = "rejected"
                attempts.append(record)
                raise RequestRejected(f"HTTP {response.status_code} {code}: {message[:300]}")
            attempts.append(record)
            time.sleep(self._backoff(number, response.headers.get("Retry-After")))
        raise TransportExhausted(f"No answer after {self.config['max_attempts']} attempts")


def response_text(path, body):
    if path.endswith("/responses"):
        return "".join(part.get("text", "") for item in body.get("output", []) or []
                       for part in (item.get("content") or []) if part.get("type") == "output_text")
    try:
        return body["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError):
        return ""


def finish_reason(path, body):
    if path.endswith("/responses"):
        status = body.get("status")
        reason = (body.get("incomplete_details") or {}).get("reason")
        return "length" if reason == "max_output_tokens" else status
    try:
        return body["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError):
        return None


class Ledger:
    """Ordered, resumable record of one task stage's native judge requests."""

    def __init__(self, root, client: JudgeClient, blob_root):
        self.root = Path(root)
        self.client = client
        self.blob_root = Path(blob_root)
        self.lock = threading.Lock()
        self.used = set()
        self.failure = None
        self.events = []
        self.root.mkdir(parents=True, exist_ok=True)
        self.existing = []
        for receipt in sorted(self.root.glob("*/receipt.json")):
            self.existing.append((receipt.parent, read_json(receipt)))
        self.next_number = max([int(folder.name) for folder, _ in self.existing] + [0]) + 1

    @staticmethod
    def identity(path, payload):
        return sha256_bytes((path + "\n" + canonical(payload)).encode("utf-8"))

    def call(self, path, payload):
        if self.failure is not None:
            raise LedgerBlocked(f"Earlier judge call failed: {self.failure}")
        identity = self.identity(path, payload)
        with self.lock:
            unanswered = []
            for folder, receipt in self.existing:
                if folder.name in self.used or receipt.get("identity") != identity:
                    continue
                if (folder / "response.json").exists():
                    self.used.add(folder.name)
                    response = read_json(folder / "response.json")
                    append_jsonl(self.root / "replay-events.jsonl", {
                        "time": utc(), "identity": identity, "replayed": folder.name,
                        "response_sha256": sha256_file(folder / "response.json")})
                    self.events.append({"replayed": folder.name})
                    return response
                unanswered.append(folder.name)
                self.used.add(folder.name)
            folder = self.root / f"{self.next_number:05d}"
            self.next_number += 1
            self.used.add(folder.name)
        folder.mkdir(parents=True)
        receipt = {"identity": identity, "path": path, "started_utc": utc(), "earlier_unanswered": unanswered}
        write_json_gz(folder / "native-request.json.gz", externalize(payload, self.blob_root))
        write_json(folder / "receipt.json", receipt)
        attempts = []
        try:
            backend, adaptations = self.client.prepare(path, payload)
            write_json_gz(folder / "backend-request.json.gz", externalize(backend, self.blob_root))
            receipt["adaptations"] = adaptations
            body = self.client.send(path, backend, attempts)
        except JudgeError as exc:
            self.failure = f"{exc.kind}: {exc}"
            write_json(folder / "attempts.json", attempts)
            write_json(folder / "failure.json", {"kind": exc.kind, "error": str(exc), "time": utc()})
            receipt.update(failed_utc=utc(), failure=exc.kind)
            write_json(folder / "receipt.json", receipt)
            raise
        write_json(folder / "attempts.json", attempts)
        write_json(folder / "response.json", body)
        receipt.update(completed_utc=utc(), response_sha256=sha256_file(folder / "response.json"),
                       attempts=len(attempts), finish_reason=finish_reason(path, body),
                       usage=body.get("usage"), request_id=attempts[-1].get("request_id") if attempts else None)
        write_json(folder / "receipt.json", receipt)
        self.events.append({"sent": folder.name, "attempts": len(attempts)})
        return body

    def summary(self):
        receipts = [read_json(p) for p in sorted(self.root.glob("*/receipt.json"))]
        answered = [r for r in receipts if r.get("response_sha256")]
        retries = {}
        for attempts_file in self.root.glob("*/attempts.json"):
            for attempt in read_json(attempts_file):
                if attempt.get("outcome") != "answered":
                    retries[attempt.get("outcome")] = retries.get(attempt.get("outcome"), 0) + 1
        return {
            "requests_recorded": len(receipts), "answered": len(answered),
            "unanswered_or_failed": len(receipts) - len(answered),
            "replayed_this_run": sum(1 for e in self.events if "replayed" in e),
            "sent_this_run": sum(1 for e in self.events if "sent" in e),
            "non_answer_attempts": retries,
            "finish_reasons": {k: sum(1 for r in answered if r.get("finish_reason") == k)
                               for k in sorted({str(r.get("finish_reason")) for r in answered})},
            "failure": self.failure,
        }


def _response_object(url, body, status=200):
    import requests

    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode("utf-8")
    response.headers["Content-Type"] = "application/json"
    response.encoding = "utf-8"
    response.url = url
    response.request = requests.Request("POST", url).prepare()
    return response


@contextmanager
def route_requests(routes):
    """Route ``requests`` calls whose URL starts with a prefix to a handler.

    ``routes`` maps URL prefix -> handler(url, payload) returning a JSON body.
    A handler exception becomes ``requests.ConnectionError`` for the caller; the
    failure itself is already held by the handler's ledger or failure list.
    """
    import requests
    from requests.sessions import Session

    original = Session.request
    state = threading.local()

    def request(self, method, url, *args, **kwargs):
        # Calls made by a handler itself (e.g. the detector proxy forwarding to the real service)
        # go straight to the network; only native code is routed.
        if not getattr(state, "inside", False):
            for prefix, handler in routes.items():
                if str(url).startswith(prefix):
                    payload = kwargs.get("json")
                    if payload is None and kwargs.get("data") is not None:
                        data = kwargs["data"]
                        payload = json.loads(data.decode() if isinstance(data, bytes) else data)
                    state.inside = True
                    try:
                        return _response_object(url, handler(str(url), payload))
                    except Exception as exc:  # surfaced through the ledger / failure list
                        raise requests.ConnectionError(f"Routed call failed: {exc}") from exc
                    finally:
                        state.inside = False
        return original(self, method, url, *args, **kwargs)

    Session.request = request
    try:
        yield
    finally:
        Session.request = original


def judge_route(ledger):
    def handler(url, payload):
        return ledger.call(url[len(JUDGE_BASE):] if url.startswith(JUDGE_BASE) else "/chat/completions", payload)
    return {JUDGE_BASE: handler}


@contextmanager
def openai_proxy(ledger):
    """Loopback endpoint for native code that uses the OpenAI SDK (base_url=<yield>)."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            path = self.path[3:] if self.path.startswith("/v1/") else self.path
            try:
                body, status = ledger.call(path, payload), 200
            except Exception as exc:  # held by the ledger
                body, status = {"error": {"message": str(exc), "type": "exp1_judge_transport"}}, 503
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            try:
                self.wfile.write(raw)
            except BrokenPipeError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
