"""Validity loop, archive and reuse of the exp1 selector against a scripted HTTP stub."""
import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from PIL import Image

from lance_mice.exp1 import selector as focus

VALID = {"history": {"needed": False, "kinds": [], "reason": "r"}, "instructions": [], "edit_scope": "local",
         "regions": [{"image_id": "I0", "box": [10, 20, 300, 400], "reason": "r"}]}


class Response:
    def __init__(self, status, body=None, finish="stop", content=None):
        self.status_code = status
        self.headers = {"x-siliconcloud-trace-id": "t"}
        payload = body if body is not None else {
            "model": focus.MODEL, "id": "x",
            "choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": content,
                                                              "reasoning_content": "thinking"}}],
            "usage": {"completion_tokens": 10}}
        self.content = json.dumps(payload).encode()

    def json(self):
        return json.loads(self.content)


class Stub:
    def __init__(self, responses):
        self.responses, self.sent = list(responses), []
        self.urls = []

    def post(self, url, data, **kwargs):
        self.urls.append(url)
        self.sent.append(json.loads(data))
        return self.responses.pop(0)


class SelectorLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        key = self.root / "key"
        key.write_text("sk-test\n")
        os.chmod(key, 0o600)
        self.selector = focus.Selector(self.root / "store", key, concurrency=2)
        self.image = Image.new("RGB", (64, 48), (200, 10, 10))
        sleep = mock.patch.object(focus.time, "sleep", lambda s: None)
        sleep.start()
        self.addCleanup(sleep.stop)
        self.addCleanup(self.tmp.cleanup)

    def use(self, responses):
        stub = Stub(responses)
        self.selector._http = lambda: stub
        return stub

    def test_correction_truncation_and_rate_limit(self):
        stub = self.use([
            Response(429, body={"message": "busy"}),
            Response(200, finish="length", content='{"history":'),
            Response(200, content='{"history": {"needed": true, "kinds": [], "reason": ""}, "instructions": [], '
                                  '"edit_scope": "local", "regions": []}'),
            Response(200, content=json.dumps(VALID, ensure_ascii=False)),
        ])
        result = self.selector.select("mse/x", ["Remove it."], [self.image])
        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["selection"], VALID)
        self.assertEqual([a["status"] for a in result["attempt_summary"]],
                         ["rate_limited", "truncated", "invalid", "valid"])
        self.assertEqual([a["kind"] for a in result["attempt_summary"]],
                         ["initial", "retry", "retry_finish", "correction"])
        # The correction re-asks inside the same conversation, without thinking text.
        last = stub.sent[-1]["messages"]
        self.assertEqual([m["role"] for m in last], ["system", "user", "assistant", "user"])
        self.assertNotIn("thinking", last[2]["content"])
        self.assertEqual(stub.sent[0]["seed"], focus.attempt_seed("mse/x", 1, 1))
        self.assertEqual(stub.sent[0]["thinking_budget"], 16384)
        # Archived requests reference PNGs by hash; the bytes are stored once.
        directory = self.selector.directory(result["fingerprint"])
        archived = json.loads((directory / "attempt-001" / "request.json").read_text())
        ref = archived["messages"][1]["content"][1]["image_url"]["url"]
        self.assertTrue(ref.startswith("sha256:"))
        self.assertTrue((self.root / "store" / "images" / (ref[7:] + ".png")).exists())

    def test_reuse_by_identity_without_new_requests(self):
        self.use([Response(200, content=json.dumps(VALID))])
        first = self.selector.select("mse/x", ["Remove it."], [self.image])
        stub = self.use([])
        second = self.selector.select("mse/x", ["Remove it."], [self.image.copy()])
        self.assertTrue(second["reused"])
        self.assertEqual(second["selection"], first["selection"])
        self.assertEqual(stub.sent, [])

    def test_dashscope_transport_keeps_existing_answers_and_payload(self):
        old = self.use([Response(200, content=json.dumps(VALID))])
        first = self.selector.select("mse/old", ["Remove it."], [self.image])
        migrated = focus.Selector(self.selector.store, provider="dashscope")
        response = Response(200, content=json.dumps(VALID))
        body = response.json()
        body["model"] = "qwen3.8-27b"
        response.content = json.dumps(body).encode()
        stub = Stub([response])
        migrated._http = lambda: stub
        reused = migrated.select("mse/old", ["Remove it."], [self.image])
        self.assertTrue(reused["reused"])
        self.assertEqual(reused["fingerprint"], first["fingerprint"])
        self.assertEqual(reused["api_provider"], "siliconflow")
        self.assertEqual(stub.sent, [])

        new = migrated.select("mse/new", ["Remove it."], [self.image])
        self.assertEqual(new["api_provider"], "dashscope")
        self.assertEqual(stub.urls, ["https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"])
        expected = dict(old.sent[0], model="qwen3.8-27b", seed=focus.attempt_seed("mse/new", 1, 1))
        self.assertEqual(stub.sent, [expected])
        check = json.loads((migrated.directory(new["fingerprint"]) / "attempt-001/check.json").read_text())
        self.assertEqual(check["api_provider"], "dashscope")
        self.assertEqual(check["model"], "qwen3.8-27b")

    def test_exhaustion_pauses_and_retry_paused_continues_numbering(self):
        bad = '{"history": {"needed": false, "kinds": [], "reason": ""}}'
        self.use([Response(200, content=bad) for _ in range(16)])
        result = self.selector.select("mse/x", ["Remove it."], [self.image])
        self.assertEqual((result["status"], result["reason"]), ("paused", "validity_exhausted"))
        self.assertEqual(len(result["attempt_summary"]), 16)
        stub = self.use([])
        self.assertEqual(self.selector.select("mse/x", ["Remove it."], [self.image])["status"], "paused")
        self.assertEqual(stub.sent, [])
        self.use([Response(200, content=json.dumps(VALID))])
        again = self.selector.select("mse/x", ["Remove it."], [self.image], retry_paused=True)
        self.assertEqual((again["status"], again["adopted_attempt"]), ("valid", 17))

    def test_auth_failure_is_fatal(self):
        self.use([Response(401, body={"message": "invalid key"})])
        with self.assertRaises(focus.FatalAPIError):
            self.selector.select("mse/x", ["Remove it."], [self.image])

    def test_fatal_response_stops_waiting_requests(self):
        waiting, release = threading.Event(), threading.Event()

        def pace():
            if threading.current_thread() is not threading.main_thread():
                waiting.set()
                if not release.wait(5):
                    raise AssertionError("Waiting request was not released")

        self.selector.before_request = pace
        stub = self.use([Response(402, body={"message": "insufficient balance"})])
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(self.selector.select, "mse/waiting", ["Remove it."], [self.image])
            try:
                self.assertTrue(waiting.wait(5))
                with self.assertRaisesRegex(focus.FatalAPIError, "HTTP 402"):
                    self.selector.select("mse/fatal", ["Remove it."], [self.image])
            finally:
                release.set()
            with self.assertRaisesRegex(focus.FatalAPIError, "HTTP 402"):
                pending.result(timeout=5)
        self.assertEqual(len(stub.sent), 1)
        self.assertEqual(self.selector.counters["requests"], 1)
        checks = list(self.selector.store.glob("*/*/attempt-*/check.json"))
        self.assertEqual(len(checks), 1)
        self.assertEqual(json.loads(checks[0].read_text())["status"], "fatal")
        self.assertEqual(len(list(self.selector.store.glob("*/*/attempt-*"))), 1)

    def test_missing_key_is_fatal(self):
        selector = focus.Selector(self.root / "store2", self.root / "absent")
        with self.assertRaises(focus.FatalAPIError):
            selector._api_key()


if __name__ == "__main__":
    unittest.main()
