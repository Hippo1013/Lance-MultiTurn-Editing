"""Offline tests for exp1 scoring transport, parsing and aggregation (no network, no GPU)."""
from __future__ import annotations

import base64
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from lance_mice.exp1_scoring import judge, sources, summary
from lance_mice.exp1_scoring.common import load_functions, read_json


class FakeBackend:
    """Scripted DashScope stand-in: each POST pops the next (status, body, headers)."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        backend = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                backend.requests.append({"path": self.path, "body": json.loads(self.rfile.read(length)),
                                         "auth": self.headers.get("Authorization")})
                status, body, headers = backend.script.pop(0) if backend.script else (200, chat("ok"), {})
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("x-request-id", f"req-{len(backend.requests)}")
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/compatible-mode/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def chat(text, finish="stop"):
    return {"object": "chat.completion", "choices": [{"message": {"role": "assistant", "content": text},
                                                      "finish_reason": finish}], "usage": {"total_tokens": 3}}


def png_url(width, height):
    from PIL import Image

    stream = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


class TransportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "key").write_text("sk-test\n")

    def tearDown(self):
        self.temp.cleanup()

    def client(self, backend, **extra):
        config = {"base_url": backend.url, "key_file": str(self.root / "key"), "backoff_base": 0.01,
                  "backoff_cap": 0.02, "max_attempts": 4, **extra}
        return judge.JudgeClient(config, self.root / "run")

    def ledger(self, client, name="requests"):
        return judge.Ledger(self.root / "run" / name, client, self.root / "run" / "blobs")

    def test_retry_then_answer_with_thinking_disabled_and_model_set(self):
        backend = FakeBackend([(429, {"error": {"code": "Throttling"}}, {}), (503, {}, {}), (200, chat("yes"), {})])
        try:
            ledger = self.ledger(self.client(backend))
            body = ledger.call("/chat/completions", {"model": "native", "messages": [], "temperature": 0.6})
            self.assertEqual(judge.response_text("/chat/completions", body), "yes")
            self.assertEqual(len(backend.requests), 3)
            sent = backend.requests[-1]["body"]
            self.assertEqual(sent["model"], "qwen3.8-flash")
            self.assertIs(sent["enable_thinking"], False)
            self.assertEqual(sent["temperature"], 0.6)
            self.assertEqual(backend.requests[-1]["auth"], "Bearer sk-test")
            attempts = read_json(next((self.root / "run/requests").glob("*/attempts.json")))
            self.assertEqual([a["outcome"] for a in attempts], ["retryable_http", "retryable_http", "answered"])
        finally:
            backend.close()

    def test_replay_on_resume_preserves_order_of_identical_requests(self):
        backend = FakeBackend([(200, chat("first"), {}), (200, chat("second"), {})])
        try:
            client = self.client(backend)
            payload = {"messages": [{"role": "user", "content": "same"}]}
            ledger = self.ledger(client)
            self.assertEqual(judge.response_text("/chat/completions", ledger.call("/chat/completions", payload)), "first")
            self.assertEqual(judge.response_text("/chat/completions", ledger.call("/chat/completions", payload)), "second")
            resumed = self.ledger(client)
            self.assertEqual(judge.response_text("/chat/completions", resumed.call("/chat/completions", payload)), "first")
            self.assertEqual(judge.response_text("/chat/completions", resumed.call("/chat/completions", payload)), "second")
            self.assertEqual(len(backend.requests), 2)
            self.assertEqual(resumed.summary()["replayed_this_run"], 2)
        finally:
            backend.close()

    def test_fatal_auth_stops_run_and_blocks_ledger(self):
        backend = FakeBackend([(401, {"error": {"code": "invalid_api_key", "message": "bad"}}, {})])
        try:
            client = self.client(backend)
            ledger = self.ledger(client)
            with self.assertRaises(judge.FatalAPIError):
                ledger.call("/chat/completions", {"messages": []})
            self.assertTrue((self.root / "run/control/FATAL_API").exists())
            with self.assertRaises(judge.LedgerBlocked):
                ledger.call("/chat/completions", {"messages": [1]})
            with self.assertRaises(judge.FatalAPIError):
                self.ledger(client, "other").call("/chat/completions", {"messages": [2]})
            self.assertEqual(len(backend.requests), 1)
        finally:
            backend.close()

    def test_moderation_is_refusal_not_retry(self):
        backend = FakeBackend([(400, {"error": {"code": "data_inspection_failed", "message": "Input data may contain inappropriate content."}}, {})])
        try:
            with self.assertRaises(judge.ProviderRefused):
                self.ledger(self.client(backend)).call("/chat/completions", {"messages": []})
            self.assertEqual(len(backend.requests), 1)
        finally:
            backend.close()

    def test_exhausted_and_unanswered_request_is_resent_on_resume(self):
        backend = FakeBackend([(500, {}, {})] * 4 + [(200, chat("late"), {})])
        try:
            client = self.client(backend)
            ledger = self.ledger(client)
            with self.assertRaises(judge.TransportExhausted):
                ledger.call("/chat/completions", {"messages": ["x"]})
            resumed = self.ledger(client)
            body = resumed.call("/chat/completions", {"messages": ["x"]})
            self.assertEqual(judge.response_text("/chat/completions", body), "late")
            receipt = read_json(self.root / "run/requests/00002/receipt.json")
            self.assertEqual(receipt["earlier_unanswered"], ["00001"])
        finally:
            backend.close()

    def test_large_images_downscaled_and_blobs_externalized(self):
        backend = FakeBackend([(200, chat("ok"), {})])
        try:
            ledger = self.ledger(self.client(backend))
            payload = {"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": png_url(2048, 1024)}},
                {"type": "image_url", "image_url": {"url": png_url(64, 48)}}]}]}
            ledger.call("/chat/completions", payload)
            from PIL import Image

            sent = backend.requests[0]["body"]["messages"][0]["content"]
            big = Image.open(io.BytesIO(base64.b64decode(sent[0]["image_url"]["url"].split(",", 1)[1])))
            self.assertLessEqual(big.size[0] * big.size[1], 1_048_576)
            self.assertEqual(sent[1]["image_url"]["url"], payload["messages"][0]["content"][1]["image_url"]["url"])
            from lance_mice.exp1_scoring.common import read_json_gz

            native = read_json_gz(self.root / "run/requests/00001/native-request.json.gz")
            self.assertTrue(native["messages"][0]["content"][0]["image_url"]["url"].startswith("blob:image/png:sha256:"))
            receipt = read_json(self.root / "run/requests/00001/receipt.json")
            self.assertEqual(receipt["adaptations"][-1]["rule"], "lanczos-only-above-max-pixels")
        finally:
            backend.close()

    def test_routed_requests_and_openai_proxy(self):
        import requests

        backend = FakeBackend([(200, chat("routed"), {}), (200, {"object": "response", "status": "completed",
                                                                  "output": [{"type": "message", "content": [
                                                                      {"type": "output_text", "text": " {\"a\": 1}"}]}]}, {})])
        try:
            ledger = self.ledger(self.client(backend))
            with judge.route_requests(judge.judge_route(ledger)):
                response = requests.post(judge.JUDGE_BASE + "/chat/completions", json={"messages": []}, timeout=1)
                self.assertEqual(response.json()["choices"][0]["message"]["content"], "routed")
            self.assertEqual(backend.requests[0]["path"], "/compatible-mode/v1/chat/completions")
            try:
                import openai
            except ImportError:
                return
            with judge.openai_proxy(ledger) as base:
                client = openai.OpenAI(api_key="x", base_url=base, max_retries=0)
                result = client.responses.create(model="x", input=[{"type": "message", "role": "user",
                                                                     "content": [{"type": "input_text", "text": "hi"}]}])
                self.assertEqual(result.output_text, ' {"a": 1}')
            self.assertEqual(backend.requests[1]["path"], "/compatible-mode/v1/responses")
            self.assertIs(backend.requests[1]["body"]["enable_thinking"], False)
        finally:
            backend.close()

    def test_handler_calls_are_not_rerouted(self):
        import requests

        backend = FakeBackend([(200, {"success": True, "boxes": []}, {})])
        try:
            calls = []

            def handler(url, payload):
                calls.append(url)
                return requests.post(url, json=payload, timeout=5).json()  # same prefix: must hit the network

            with judge.route_requests({backend.url: handler}):
                body = requests.post(backend.url + "/detect", json={"objects": ["cup"]}, timeout=5).json()
            self.assertEqual(body, {"success": True, "boxes": []})
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(backend.requests), 1)
        finally:
            backend.close()

    def test_routed_failure_is_held_by_ledger(self):
        import requests

        backend = FakeBackend([(401, {"error": {"code": "invalid_api_key"}}, {})])
        try:
            ledger = self.ledger(self.client(backend))
            with judge.route_requests(judge.judge_route(ledger)):
                with self.assertRaises(requests.ConnectionError):
                    requests.post(judge.JUDGE_BASE + "/chat/completions", json={"messages": []}, timeout=1)
            self.assertIn("fatal_api", ledger.failure)
        finally:
            backend.close()


class ParsingTest(unittest.TestCase):
    def test_true_false(self):
        self.assertIs(sources.parse_true_false("True"), True)
        self.assertIs(sources.parse_true_false(" **False**."), False)
        self.assertIs(sources.parse_true_false("true, because"), True)
        self.assertIsNone(sources.parse_true_false("The answer is true"))
        self.assertIsNone(sources.parse_true_false(""))

    def test_occur_if(self):
        self.assertEqual(sources.parse_occur_if('{"final_compliance": 2, "final_reason": "x"}')[0], 2)
        self.assertEqual(sources.parse_occur_if('```json\n{"final_compliance": 3}\n```')[0], 3)
        self.assertIsNone(sources.parse_occur_if('{"final_compliance": 4}')[0])
        self.assertIsNone(sources.parse_occur_if('{"final_compliance": true}')[0])
        self.assertIsNone(sources.parse_occur_if('no json')[0])

    def test_occur_prompt_is_figure_11(self):
        self.assertTrue(sources.OCCUR_IF_PROMPT.startswith("You are an image-editing instruction-following evaluator."))
        self.assertIn("Use the following 0-3 score:", sources.OCCUR_IF_PROMPT)
        self.assertTrue(sources.OCCUR_IF_PROMPT.endswith("Return only valid JSON. Do not wrap it in markdown."))


class SummaryTest(unittest.TestCase):
    def test_mse_vector_counts_consecutive_successes(self):
        result = {"turns": {"1": {"prompt_following": 8, "consistency": 9, "success": 1},
                            "2": {"prompt_following": 4, "consistency": 9, "success": 0}}}
        vector = summary.mse_vector(result)
        self.assertEqual(vector["consecutive_successes"], 1)
        self.assertEqual(vector["turn3/success"], 0)
        self.assertEqual(vector["turn2/evaluated"], 1)
        group = summary.mse_group({"a": vector, "b": None})
        self.assertEqual(group["rows"][0]["success_rate"], 1)
        self.assertEqual(group["unresolved_sessions"], ["b"])

    def test_omni_weighted_aggregation_and_overall(self):
        rows = [{"LPIPS": .2, "PSNR": 20, "SSIM": .5, "CLIP_I": .9, "FG_LPIPS": .3, "FG_CLIP_I": .8, "BG_LPIPS": .1,
                 "BG_CLIP_I": .95, "_BG_Weight": .75, "_FG_Weight": .25},
                {"LPIPS": .4, "PSNR": 18, "SSIM": .4, "CLIP_I": .7, "FG_LPIPS": .5, "FG_CLIP_I": .6, "BG_LPIPS": .3,
                 "BG_CLIP_I": .85, "_BG_Weight": .25, "_FG_Weight": .75}]
        metrics = summary.omni_aggregate(rows)
        self.assertAlmostEqual(metrics["BG_LPIPS"], .1 * .75 + .3 * .25)
        self.assertAlmostEqual(metrics["FG_LPIPS"], .3 * .25 + .5 * .75)
        self.assertAlmostEqual(metrics["LPIPS"], .3)
        overall = summary.omni_overall(metrics, 0.5)
        expected = (1 - (metrics["LPIPS"] + metrics["FG_LPIPS"] + metrics["BG_LPIPS"]) / 3
                    + (metrics["CLIP_I"] + metrics["FG_CLIP_I"] + metrics["BG_CLIP_I"]) / 3 + 0.5 + metrics["SSIM"]) / 4
        self.assertAlmostEqual(overall, expected)
        self.assertIsNone(summary.omni_overall(metrics, None))

    def test_paired_bootstrap(self):
        vectors = {"base": {"s1": {"x": 1.0}, "s2": {"x": 2.0}, "s3": {"x": 0.0}},
                   "g": {"s1": {"x": 2.0}, "s2": {"x": 2.5}, "s3": {"x": None}}}
        result = summary.paired(vectors, "base", "g")
        self.assertEqual(result["x"]["paired_sessions"], 2)
        self.assertAlmostEqual(result["x"]["mean_difference"], 0.75)
        low, high = result["x"]["bootstrap_95ci"]
        self.assertLessEqual(low, high)


class AddGroupTest(unittest.TestCase):
    def test_add_group_updates_frozen_config(self):
        from lance_mice.exp1_scoring import runner
        from lance_mice.exp1_scoring.common import sha256_file, write_json

        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            write_json(run / "config.json", runner.default_config(run, ["L-base"]))
            write_json(run / "frozen.json", {"config_sha256": sha256_file(run / "config.json")})
            record = runner.add_group(run, "L-vae-a1.2", "lance", "/x/lance_vae_run")
            frozen = read_json(run / "frozen.json")
            self.assertEqual(frozen["config_sha256"], sha256_file(run / "config.json"))
            self.assertEqual(frozen["config_history"][0]["added_group"], "L-vae-a1.2")
            self.assertEqual(read_json(run / "config.json")["groups"]["L-vae-a1.2"]["run"], "/x/lance_vae_run")
            self.assertEqual(record["model"], "lance")
            with self.assertRaises(RuntimeError):
                runner.add_group(run, "L-vae-a1.2", "lance", "/x")


class QABankTest(unittest.TestCase):
    def test_qa_bank_uses_its_generation_model_and_supports_legacy_config(self):
        from lance_mice.exp1_scoring import runner
        from lance_mice.exp1_scoring.common import write_json

        with tempfile.TemporaryDirectory() as tmp:
            for legacy in (False, True):
                with self.subTest(legacy=legacy):
                    run = Path(tmp) / ("legacy" if legacy else "current")
                    config = runner.default_config(run)
                    self.assertEqual(config["judge"]["model"], "qwen3.8-flash")
                    if legacy:
                        del config["omni_qa_generation_model"]
                        config["judge"]["model"] = "qwen3.8-27b"
                    write_json(run / "config.json", config)
                    write_json(run / "sessions.json", {"sessions": [
                        {"dataset": "omni", "session_id": "omni/example", "turns": 1,
                         "instructions": ["Add a star."]},
                    ]})

                    with patch.object(sources, "omni_qa_generate", return_value=[
                        {"question": "Is there a star?", "correct_answer": "yes"},
                    ]) as generate:
                        outcome = runner.qa_bank(run)
                        self.assertEqual(outcome, {"status": "frozen", "entries": 1})
                        ctx = generate.call_args.args[0]
                        self.assertEqual(ctx.config["judge"]["model"], "qwen3.8-27b")
                        request, _ = ctx.ledger.client.prepare("/chat/completions", {"model": "upstream"})
                        self.assertEqual(request["model"], "qwen3.8-27b")
                        self.assertEqual(read_json(run / "qa-bank" / "bank.json")["model"], "qwen3.8-27b")
                        self.assertEqual(runner.qa_bank(run), outcome)
                        generate.assert_called_once()
                    self.assertEqual(read_json(run / "config.json"), config)


class LoaderTest(unittest.TestCase):
    def test_load_functions_reports_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "m.py"
            path.write_text("X = 1\n\ndef f():\n    return X\n\nprint('cli side effect')\n")
            module = load_functions(path, {}, names=("f",), assignments=("X",), identity_path=Path(temp) / "id.json")
            self.assertEqual(module.f(), 1)
            self.assertIn("f", read_json(Path(temp) / "id.json")["definitions"])
            with self.assertRaises(RuntimeError):
                load_functions(path, {}, names=("missing",))


if __name__ == "__main__":
    unittest.main()
