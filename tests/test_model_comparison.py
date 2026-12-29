"""Mocked Chapter 03.3 protocol and synthetic stream tests."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.scripts import benchmark, model_comparison


CONFIG = Path(__file__).resolve().parents[1] / "benchmarks/configs/model-comparison.json"


class ThinkingStreamTests(unittest.TestCase):
    def test_visible_ttfc_ignores_native_and_inline_reasoning(self):
        records = [
            {"thinking": "native"},
            {"response": "<thi"}, {"response": "nk>inline</th"}, {"response": "ink>"},
            {"response": " "}, {"response": "visible"}, {"done": True, "eval_count": 16},
        ]
        body = b"".join(json.dumps(row).encode() + b"\n" for row in records)
        response = io.BytesIO(body)
        response.status = 200
        output = io.BytesIO()
        with (
            patch.object(benchmark.http.client, "HTTPConnection") as connection,
            patch.object(benchmark.time, "perf_counter", side_effect=range(8)),
        ):
            connection.return_value.getresponse.return_value = response
            result = benchmark.measure({"think": False}, 2, output, capture_thinking=True)
        self.assertEqual(output.getvalue(), body)
        self.assertEqual(result["client"]["ttfc_seconds"], 6)
        self.assertEqual(result["client"]["response_text"], " visible")
        self.assertEqual(result["client"]["thinking_text"], "native")
        self.assertEqual(result["client"]["inline_thinking_text"], "inline")
        self.assertEqual(result["server"]["eval_count"], 16)
        self.assertTrue(result["client"]["thinking_observed"])

    def test_thinking_only_result_has_no_visible_ttfc(self):
        visible, hidden, first, tagged = benchmark.split_thinking(["<think>reasoning"], [1])
        self.assertEqual((visible, hidden, first, tagged), ("", "reasoning", None, True))
        visible, hidden, first, tagged = benchmark.split_thinking(["hidden", "</think>yes"], [1, 2])
        self.assertEqual((visible, hidden, first, tagged), ("yes", "hidden", 2, True))

    def test_http_rejection_distinguishes_thinking_from_unrelated_errors(self):
        for message, expected in (("model does not support disabling thinking", True),
                                  ("invalid context", False)):
            response = io.BytesIO(json.dumps({"error": message}).encode())
            response.status = 400
            with patch.object(benchmark.http.client, "HTTPConnection") as connection:
                connection.return_value.getresponse.return_value = response
                record = benchmark.measure({"think": False}, 2, io.BytesIO(), capture_thinking=True)
            self.assertEqual(record["think_option_rejected"], expected)


class ModelComparisonTests(unittest.TestCase):
    def simulate(self, *, authorized=True, reject_warmup=False, fail_measure=False,
                 mixed=False, initial_other=False, wrong_identity=False):
        installed = {
            x["tag"]: {
                "name": x["tag"], "digest": x["id_prefix"] + "0" * 52, "size_bytes": 100,
                "details": {"quantization_level": x["quantization"]},
            } for x in model_comparison.MODELS
        }
        if wrong_identity:
            installed[model_comparison.MODELS[0]["tag"]]["digest"] = "0" * 64
        resident = "unrelated:latest" if initial_other else None
        elapsed = 0.0
        calls, stops = [], []

        def sleep(delay):
            nonlocal elapsed
            elapsed += delay

        def gpu(timeout=5):
            return [{"index": 0, "used_vram_mib": 11000 if resident else 4000, "total_vram_mib": 16311}]

        def snapshot(request, *, before):
            model = installed[request["model"]]
            return {
                "installed_model": {"value": model},
                "ollama_ps": {"error": None, "loaded_entry_count": int(resident is not None)},
                "loaded_model": {
                    "name": resident, "id": model["digest"][:12], "context": 4096,
                    "processor": "50%/50% CPU/GPU" if mixed else "100% GPU",
                } if resident == request["model"] else None,
                "gpu_devices": {"value": gpu()},
                "host_memory": {"value": {"available_ram_mib": 10000}},
            }

        def command(args, **kwargs):
            nonlocal resident
            self.assertEqual(args, ["ollama", "stop", resident])
            self.assertEqual(kwargs["env"]["OLLAMA_HOST"], benchmark.OLLAMA_ADDRESS)
            stops.append(resident)
            resident = None

        def measure(request, timeout, raw, *, capture_thinking):
            nonlocal resident
            self.assertTrue(capture_thinking)
            calls.append(request)
            rejected = reject_warmup and len(calls) == 1
            error = rejected or (fail_measure and len(calls) == 2)
            raw.write(b'{"synthetic":true}\n')
            if not rejected:
                resident = request["model"]
            return {
                "status": "failed" if error else "completed",
                "error": "synthetic failure" if error else None, "think_option_rejected": rejected,
                "server": benchmark.server_metrics(None if error else {
                    "prompt_eval_count": 100, "eval_count": 120, "done_reason": "stop",
                    "eval_duration": 2_000_000_000, "prompt_eval_duration": 100_000_000,
                }),
                "client": {"ttfc_seconds": 0.1, "end_to_end_seconds": 2.2, "thinking_observed": True},
            }

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(benchmark, "installed_model", side_effect=installed.__getitem__),
            patch.object(benchmark, "resource_snapshot", side_effect=snapshot),
            patch.object(benchmark, "gpu_snapshot", side_effect=gpu),
            patch.object(benchmark, "command_output", side_effect=command),
            patch.object(benchmark, "measure", side_effect=measure),
            patch.object(model_comparison, "thinking_capabilities", return_value={"thinking_controls": None}),
            patch.object(benchmark.time, "monotonic", side_effect=lambda: elapsed),
            patch.object(benchmark.time, "sleep", side_effect=sleep),
        ):
            path = Path(directory)
            report = model_comparison.run_comparison(path, CONFIG, allow_model_unload=authorized)
            self.assertEqual(json.loads((path / "results.json").read_text()), report)
            with (path / "summary.csv").open(newline="") as stream:
                summary = list(csv.DictReader(stream))
            self.assertEqual(len(list(path.glob("*-stream.ndjson"))), len(calls))
            return report, calls, stops, summary

    def test_matched_order_and_separate_resources(self):
        report, calls, stops, summary = self.simulate()
        self.assertEqual(report["status"], "completed")
        self.assertEqual(len(calls), 12)
        self.assertEqual(stops, [x["tag"] for x in model_comparison.MODELS])
        config = model_comparison.load_config(CONFIG)
        for index, item in enumerate(report["models"]):
            self.assertEqual([r["prompt"] for r in calls[index * 4 + 1:index * 4 + 4]], config["prompts"])
            self.assertEqual(item["incremental_vram_mib"], 7000)
            self.assertEqual(item["package_size_bytes"], 100)
            self.assertEqual(item["requests"][1]["thinking_behavior"], "thinking_observed_despite_think_false")
            self.assertTrue(item["requests"][1]["early_output_stop"])
        cached = [row for row in summary if row["metric"] == "uncached_prefill_tokens_per_second"]
        self.assertTrue(all(row["missing_count"] == "3" for row in cached))

    def test_only_rejected_warmup_gets_one_retry(self):
        report, calls, _, _ = self.simulate(reject_warmup=True)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(len(calls), 13)
        self.assertIs(calls[0]["think"], False)
        self.assertTrue(all("think" not in call for call in calls[1:5]))
        self.assertIs(calls[5]["think"], False)
        self.assertEqual(report["models"][0]["requests"][0]["thinking_behavior"], "think_false_rejected")

    def test_stops_without_unload_authorization_or_when_identity_or_residency_invalid(self):
        for options in ({"authorized": False}, {"initial_other": True}, {"wrong_identity": True}):
            with self.subTest(options=options):
                report, calls, stops, _ = self.simulate(**options)
                self.assertEqual(report["status"], "failed")
                self.assertEqual(calls, [])
                self.assertEqual(stops, [])

    def test_invalid_placement_and_measured_failure_stop_and_clean_up(self):
        for options, expected in (({"mixed": True}, 1), ({"fail_measure": True}, 2)):
            with self.subTest(options=options):
                report, calls, stops, _ = self.simulate(**options)
                self.assertEqual(report["status"], "failed")
                self.assertEqual(len(calls), expected)
                self.assertEqual(stops, [model_comparison.MODELS[0]["tag"]])
                self.assertEqual(report["models"][1]["status"], "not_reached")
