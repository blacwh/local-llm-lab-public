"""Synthetic endpoint streams and mocked resource checks for Chapter 03.5."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.scripts import deepseek_diagnostic as diagnostic
from benchmarks.scripts import quality_evaluation


CONFIG = Path(__file__).resolve().parents[1] / "benchmarks/configs/deepseek-diagnostic.json"


class DiagnosticStreamTests(unittest.TestCase):
    def observe(self, endpoint, body, status=200):
        response = io.BytesIO(body)
        response.status = status
        raw = io.BytesIO()
        with (
            patch.object(diagnostic.http.client, "HTTPConnection") as connection,
            patch.object(diagnostic.time, "perf_counter", side_effect=range(30)),
        ):
            connection.return_value.getresponse.return_value = response
            record = diagnostic.observe_stream(endpoint, {"think": False}, 5, raw)
            self.assertEqual(connection.return_value.request.call_args.args[:2], ("POST", endpoint))
        self.assertEqual(raw.getvalue(), body)
        return record

    def test_chat_and_generate_separate_thinking_and_visible_timing(self):
        for endpoint in (diagnostic.CHAT, diagnostic.bench.GENERATE_PATH):
            field = "content" if endpoint == diagnostic.CHAT else "response"
            chunks = [{"thinking": "native"}, {field: "<thi"}, {field: "nk>raw</think>"},
                      {field: "391."}]
            if endpoint == diagnostic.CHAT:
                chunks = [{"message": chunk} for chunk in chunks]
            chunks.append({"done": True, "eval_count": 14, "prompt_eval_cached_count": 2,
                           "prompt_eval_count": 10})
            body = b"".join(json.dumps(record).encode() + b"\n" for record in chunks)
            record = self.observe(endpoint, body)
            self.assertEqual(record["client"]["response_text"], "391.")
            self.assertEqual(record["client"]["thinking_text"], "native")
            self.assertEqual(record["client"]["inline_thinking_text"], "raw")
            self.assertTrue(record["client"]["raw_thinking_tags_present"])
            self.assertTrue(record["client"]["native_thinking_field_present"])
            self.assertEqual(record["client"]["ttfc_seconds"], 4)
            self.assertEqual(record["client"]["end_to_end_seconds"], 5)
            self.assertEqual(record["server"]["prompt_eval_cached_count"], 2)

    def test_http_and_incomplete_failures_retain_raw_body(self):
        rejected = self.observe(diagnostic.CHAT, b'{"error":"think is unsupported"}', status=400)
        self.assertEqual(rejected["http_status"], 400)
        self.assertTrue(rejected["thinking_control_rejected"])
        partial = self.observe(diagnostic.CHAT, b'{"message":{"thinking":"hidden"}}\n')
        self.assertEqual(partial["status"], "failed")
        self.assertEqual(partial["client"]["response_text"], "")
        self.assertIsNone(partial["client"]["end_to_end_seconds"])

    def test_only_unambiguous_answers_are_automatically_scored(self):
        self.assertEqual(diagnostic.arithmetic_result("17 multiplied by 23 is 391.", True), "correct")
        self.assertEqual(diagnostic.arithmetic_result("390", True), "incorrect")
        self.assertEqual(diagnostic.arithmetic_result("391 is not the answer", True), "needs_manual_review")
        self.assertEqual(diagnostic.arithmetic_result("", True), "no_visible_answer")
        self.assertEqual(diagnostic.arithmetic_result("391", False), "incomplete_stream")


class DiagnosticPlanTests(unittest.TestCase):
    def test_fixed_payloads_and_reused_practical_prompt(self):
        config = diagnostic.load_config(CONFIG)
        records = diagnostic.plan_requests(config)
        self.assertEqual([row["id"] for row in records], ["A1", "A2", "A3", "A4", "B"])
        for row in records[:4]:
            request = row["request"]
            self.assertEqual(request["options"], {"num_ctx": 4096, "num_predict": 2048,
                                                   "temperature": 0, "seed": 42})
            if row["endpoint"] == diagnostic.CHAT:
                self.assertNotIn("prompt", request)
                self.assertEqual(request["messages"], [{"role": "user", "content": diagnostic.QUESTION}])
            else:
                self.assertNotIn("messages", request)
                self.assertEqual(request["prompt"], diagnostic.QUESTION)
            self.assertNotIn("format", request)
            self.assertNotIn("system", request)
            self.assertNotIn("think", request["options"])
        self.assertIs(records[0]["request"]["think"], False)
        self.assertIs(records[1]["request"]["think"], False)
        self.assertNotIn("think", records[2]["request"])
        self.assertIs(records[3]["request"]["think"], True)
        practical = records[4]["request"]
        original = quality_evaluation.load_config(CONFIG.with_name("quality-evaluation.json"))
        self.assertEqual(practical["messages"], [{"role": "user", "content": original["prompts"][0]}])
        self.assertEqual(practical["options"]["num_ctx"], 8192)
        self.assertEqual(practical["options"]["num_predict"], 4096)


class DiagnosticRunTests(unittest.TestCase):
    def simulate(self, *, authorized=True, error_case=None, bad_context=False):
        calls, lifecycle = [], []
        model = diagnostic.MODEL
        digest = model["id_prefix"] + "0" * 52
        show = {"template": "fixture template", "parameters": "fixture parameters",
                "capabilities": ["thinking"], "thinking": {"values": [True, False]}}

        def snapshot(request, *, before):
            return {
                "installed_model": {"value": {"digest": digest,
                                              "details": {"quantization_level": model["quantization"]}}},
                "loaded_model": {"name": model["tag"], "id": model["id_prefix"],
                                 "context": 1024 if bad_context else request["options"]["num_ctx"],
                                 "processor": "100% GPU"},
                "ollama_version": {"value": "fixture"}, "ollama_ps": {"error": None, "loaded_entry_count": 1},
                "gpu_devices": {"value": [{"used_vram_mib": 9000, "total_vram_mib": 16311}]},
                "host_memory": {"value": {"available_ram_mib": 10000}},
            }

        def unload(request, runtime, allow, operation, **kwargs):
            self.assertTrue(allow)
            self.assertEqual(request["model"], model["tag"])
            self.assertEqual(runtime["expected_model_digest"], digest)
            lifecycle.append(request)
            state = snapshot(request, before=True)
            state["loaded_model"] = None
            state["gpu_devices"]["value"][0]["used_vram_mib"] = 4000
            return state

        def stream(endpoint, request, timeout, raw):
            calls.append(request)
            raw.write(b'{"fixture":true}\n')
            is_error = len(calls) == error_case
            return {
                "status": "failed" if is_error else "completed",
                "error": "synthetic HTTP rejection" if is_error else None,
                "client": {"response_text": "" if is_error else "391."}, "server": {},
            }

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(diagnostic.bench, "resource_snapshot", side_effect=snapshot),
            patch.object(diagnostic.bench, "context_unloaded", side_effect=unload),
            patch.object(diagnostic.bench, "metadata_api", return_value=show) as metadata,
            patch.object(diagnostic, "observe_stream", side_effect=stream),
        ):
            path = Path(directory)
            report = diagnostic.run_diagnostic(path, CONFIG, allow_model_unload=authorized)
            if authorized:
                metadata.assert_called_once_with("/api/show", {"model": model["tag"]})
                self.assertEqual(json.loads((path / "model-show.json").read_text()), show)
            else:
                metadata.assert_not_called()
            self.assertEqual(len(list(path.glob("*-stream.ndjson"))), len(calls))
            return report, calls, lifecycle

    def test_five_independent_cases_preserve_rejection_and_continue_without_retry(self):
        report, calls, lifecycle = self.simulate(error_case=4)
        self.assertEqual(report["status"], "completed_with_request_errors")
        self.assertEqual([row["status"] for row in report["requests"]],
                         ["completed", "failed", "completed", "completed", "completed"])
        self.assertEqual(len(calls), 10)
        self.assertTrue(all("think" not in request and request["prompt"] == "" for request in calls[::2]))
        self.assertEqual(len(lifecycle), 10)

    def test_resource_failure_stops_before_diagnostic_request(self):
        report, calls, lifecycle = self.simulate(bad_context=True)
        self.assertEqual(report["status"], "failed")
        self.assertIn("Requested context 4096", report["error"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(lifecycle), 2)

    def test_requires_explicit_unload_authorization(self):
        report, calls, lifecycle = self.simulate(authorized=False)
        self.assertIn("--allow-model-unload", report["error"])
        self.assertFalse(calls)
        self.assertFalse(lifecycle)
