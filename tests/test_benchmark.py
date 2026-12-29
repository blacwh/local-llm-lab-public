"""Synthetic unit-test inputs only. No Ollama, network or GPU is used."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.scripts import benchmark

PILOT_CONFIG = Path(__file__).resolve().parents[1] / "benchmarks/configs/pilot.json"
# Synthetic statistics chosen to make the arithmetic easy to verify.
FINAL = {
    "done": True,
    "response": "",
    "done_reason": "stop",
    "total_duration": 4_000_000_000,
    "load_duration": 500_000_000,
    "prompt_eval_count": 18,
    "prompt_eval_cached_count": 6,
    "prompt_eval_duration": 2_000_000_000,
    "eval_count": 7,
    "eval_duration": 1_000_000_000,
    "additional_server_field": "preserved",
}


def ndjson(*records):
    return b"".join(json.dumps(record).encode() + b"\n" for record in records)


class StreamTests(unittest.TestCase):
    def measure(self, body, times, status=200):
        raw = io.BytesIO()
        response = io.BytesIO(body)
        response.status = status
        with (
            patch.object(benchmark.http.client, "HTTPConnection") as connection,
            patch.object(benchmark.time, "perf_counter", side_effect=times),
        ):
            connection.return_value.getresponse.return_value = response
            record = benchmark.measure({"stream": True}, 5, raw)
            connection.assert_called_once_with("127.0.0.1", 11434, timeout=5)
            self.assertEqual(
                connection.return_value.request.call_args.args[:2],
                ("POST", "/api/generate"),
            )
        return record, raw.getvalue()

    def test_stream_timing_text_and_server_statistics(self):
        body = ndjson(
            {"response": "", "thinking": "synthetic thinking"},
            {"response": "A test"},
            {"response": " response"},
            FINAL,
        )
        record, raw = self.measure(body, [10, 10.25, 11, 11.5, 14])
        self.assertEqual(raw, body)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["client"]["response_text"], "A test response")
        self.assertEqual(record["client"]["request_start_monotonic_seconds"], 10)
        self.assertEqual(record["client"]["first_content_monotonic_seconds"], 11)
        self.assertEqual(record["client"]["ttfc_seconds"], 1)
        self.assertEqual(record["client"]["stream_complete_monotonic_seconds"], 14)
        self.assertEqual(record["client"]["end_to_end_seconds"], 4)
        self.assertEqual(record["server"]["final_response"], FINAL)
        self.assertEqual(record["server"]["eval_count"], 7)
        self.assertEqual(record["server"]["done_reason"], "stop")
        self.assertEqual(record["server"]["durations_ns"]["load_duration"], 500_000_000)
        self.assertEqual(record["server"]["durations_seconds"]["load_duration"], 0.5)
        self.assertEqual(record["server"]["decode_tokens_per_second"], 7)
        self.assertEqual(record["server"]["uncached_prompt_tokens"], 12)
        self.assertEqual(record["server"]["uncached_prefill_tokens_per_second"], 6)

    def test_no_content_leaves_ttfc_unavailable(self):
        record, _ = self.measure(ndjson(FINAL), [10, 12])
        self.assertIsNone(record["client"]["ttfc_seconds"])
        self.assertEqual(record["client"]["end_to_end_seconds"], 2)

    def test_incomplete_and_malformed_keep_observations(self):
        prefix = ndjson({"response": "partial"})
        for tail, times, error in (
            (b"", [10, 11], "missing done=true"),
            (b"{malformed\n", [10, 11, 12], "Invalid NDJSON"),
            (b"\xff\n", [10, 11, 12], "Invalid NDJSON"),
        ):
            with self.subTest(tail=tail):
                record, raw = self.measure(prefix + tail, times)
                self.assertEqual(record["status"], "failed")
                self.assertIn(error, record["error"])
                self.assertEqual(raw, prefix + tail)
                self.assertEqual(record["client"]["response_text"], "partial")
                self.assertEqual(record["client"]["ttfc_seconds"], 1)
                self.assertIsNone(record["client"]["end_to_end_seconds"])
                self.assertIsNone(record["server"]["final_response"])

    def test_http_error(self):
        record, raw = self.measure(b"synthetic HTTP error", [10], status=503)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["http_status"], 503)
        self.assertEqual(raw, b"")
        self.assertIsNone(record["client"]["end_to_end_seconds"])

    def test_interruption(self):
        with patch.object(benchmark.http.client, "HTTPConnection") as connection:
            connection.return_value.getresponse.side_effect = KeyboardInterrupt
            record = benchmark.measure({"stream": True}, 5, io.BytesIO())
        self.assertEqual(record["status"], "interrupted")
        self.assertIsNone(record["client"]["end_to_end_seconds"])


class MetricTests(unittest.TestCase):
    def test_reported_zero_cache(self):
        metrics = benchmark.server_metrics({**FINAL, "prompt_eval_cached_count": 0})
        self.assertEqual(metrics["uncached_prompt_tokens"], 18)
        self.assertEqual(metrics["uncached_prefill_tokens_per_second"], 9)

    def test_missing_cache(self):
        final = FINAL.copy()
        del final["prompt_eval_cached_count"]
        metrics = benchmark.server_metrics(final)
        self.assertIsNone(metrics["prompt_eval_cached_count"])
        self.assertIsNone(metrics["uncached_prefill_tokens_per_second"])
        self.assertNotIn("prompt_eval_cached_count", metrics["final_response"])

    def test_inconsistent_cache(self):
        metrics = benchmark.server_metrics({**FINAL, "prompt_eval_cached_count": 19})
        self.assertIsNone(metrics["uncached_prefill_tokens_per_second"])

    def test_zero_durations(self):
        metrics = benchmark.server_metrics({**FINAL, "eval_duration": 0, "prompt_eval_duration": 0})
        self.assertEqual(metrics["durations_seconds"]["eval_duration"], 0)
        self.assertIsNone(metrics["decode_tokens_per_second"])
        self.assertIsNone(metrics["uncached_prefill_tokens_per_second"])


class SnapshotTests(unittest.TestCase):
    def test_snapshots_parse_placement_and_vram(self):
        outputs = {
            "ollama": (
                "NAME    ID    SIZE    PROCESSOR    CONTEXT    RUNNER    UNTIL\n"
                "qwen3.5:9b    abc01234    1 GB    100% GPU    4096    runner    5 min\n"
            ),
            "nvidia-smi": "0, Synthetic GPU, synthetic driver, 20, 100\n",
        }

        def command(args, **kwargs):
            return outputs[args[0]]

        request = benchmark.load_config(PILOT_CONFIG)["request"]
        with (
            patch.object(benchmark, "command_output", side_effect=command),
            patch.object(benchmark, "metadata_api", side_effect=[
                {"version": "test"}, {"models": [{"name": "qwen3.5:9b", "digest": "abc01234abcd"}]},
            ]),
        ):
            snapshot = benchmark.snapshot(request, before=True)
        self.assertEqual(snapshot["loaded_model"]["processor"], "100% GPU")
        self.assertEqual(snapshot["loaded_model"]["context"], 4096)
        self.assertEqual(snapshot["installed_model"]["value"]["digest"], "abc01234abcd")
        self.assertEqual(snapshot["gpu_devices"]["value"][0]["used_vram_mib"], 20)

    def test_command_failure_is_an_observation(self):
        with patch.object(benchmark.subprocess, "run", side_effect=FileNotFoundError):
            observation = benchmark.observe(benchmark.loaded_models)
        self.assertIsNone(observation["value"])
        self.assertIn("FileNotFoundError", observation["error"])


class PilotTests(unittest.TestCase):
    def run_with_snapshots(self, states):
        snapshots = [
            {"loaded_model": {"name": "qwen3.5:9b"} if loaded else None,
             "ollama_ps": {"error": error}}
            for loaded, error in states
        ]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(benchmark, "snapshot", side_effect=snapshots) as snapshot,
            patch.object(benchmark, "measure", return_value={"status": "completed", "error": None}) as measure,
        ):
            path = Path(directory)
            report = benchmark.run_pilot(path, PILOT_CONFIG)
            self.assertEqual(json.loads((path / "results.json").read_text()), report)
            self.assertTrue((path / "summary.txt").exists())
            return report, snapshot, measure

    def test_cold_and_warm_use_the_same_payload(self):
        report, snapshot, measure = self.run_with_snapshots(
            [(False, None), (True, None), (True, None), (True, None)]
        )
        self.assertEqual(report["status"], "completed")
        self.assertEqual([entry["phase"] for entry in report["requests"]], list(benchmark.PHASES))
        self.assertEqual([call.kwargs["before"] for call in snapshot.call_args_list], [True, False] * 2)
        self.assertEqual(measure.call_count, 2)
        self.assertEqual(measure.call_args_list[0].args[:2], measure.call_args_list[1].args[:2])

    def test_preloaded_model_or_failed_ps_blocks_cold_request(self):
        for state, message in (
            ((True, None), "Unload qwen3.5:9b manually"),
            ((False, "synthetic ps failure"), "Cannot verify"),
        ):
            with self.subTest(state=state):
                report, _, measure = self.run_with_snapshots([state])
                measure.assert_not_called()
                self.assertEqual(report["status"], "failed")
                self.assertIn(message, report["error"])

    def test_unloaded_model_blocks_warm_request(self):
        report, _, measure = self.run_with_snapshots(
            [(False, None), (True, None), (False, None)]
        )
        self.assertEqual(measure.call_count, 1)
        self.assertEqual(report["status"], "failed")
        self.assertIn("Warm precondition failed", report["error"])


class ControlledTests(unittest.TestCase):
    def simulate(self, *, allow_unload=False, initial_tag=None, stop_effective=True,
                 fail_at=None, lose_warm_residency=False, ps_error=False,
                 cache_counts=(0, 1, 6), vram_releases=True):
        config_path = PILOT_CONFIG.with_name("cold-warm.json")
        loaded_tag = initial_tag
        calls = []
        clock = FakeClock()

        def gpu(timeout=5):
            return [{"index": 0, "used_vram_mib": 400 if loaded_tag or not vram_releases else 40}]

        def snapshot(request, *, before):
            return {
                "loaded_model": {"name": loaded_tag} if loaded_tag else None,
                "ollama_ps": {"error": "synthetic ps failure" if ps_error else None,
                              "loaded_entry_count": int(bool(loaded_tag))},
                "installed_model": {"value": {"digest": "synthetic"}},
                "gpu_devices": {"value": gpu()},
            }

        def measure(request, timeout, raw):
            nonlocal loaded_tag
            calls.append(request)
            raw.write(ndjson(FINAL))
            loaded_tag = None if lose_warm_residency else request["model"]
            base = {"client": {"ttfc_seconds": 1, "end_to_end_seconds": 4}}
            if fail_at == len(calls):
                return {**base, "status": "failed", "error": "synthetic transport failure"}
            position = (len(calls) - 1) % 3
            final = {**FINAL, "prompt_eval_cached_count": cache_counts[position]}
            return {**base, "status": "completed", "error": None,
                    "server": benchmark.server_metrics(final)}

        def stop(args, *, env, timeout):
            nonlocal loaded_tag
            self.assertEqual(args, ["ollama", "stop", "qwen3.5:9b"])
            self.assertEqual(env["OLLAMA_HOST"], "127.0.0.1:11434")
            if stop_effective:
                loaded_tag = None

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(benchmark, "snapshot", side_effect=snapshot),
            patch.object(benchmark, "measure", side_effect=measure),
            patch.object(benchmark, "command_output", side_effect=stop) as command,
            patch.object(benchmark, "gpu_snapshot", side_effect=gpu),
            patch.object(benchmark.time, "monotonic", clock.monotonic),
            patch.object(benchmark.time, "sleep", clock.sleep),
        ):
            path = Path(directory)
            report = benchmark.run_benchmark(path, config_path, allow_model_unload=allow_unload)
            self.assertEqual(report, json.loads((path / "results.json").read_text()))
            summary = json.loads((path / "phase-summary.json").read_text())
            config = json.loads((path / "config.json").read_text())
            self.assertEqual(len(list(path.glob("*-stream.ndjson"))), len(calls))
            self.assertIn("ollama stop qwen3.5:9b", (path / "summary.txt").read_text())
            return report, summary, config, calls, command.call_count

    def test_all_five_blocks_alternate_and_repeat_exactly(self):
        report, summary, config, calls, stops = self.simulate(allow_unload=True)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(stops, 4)
        self.assertEqual(len(calls), 15)
        for offset in range(0, 15, 3):
            records = report["requests"][offset:offset + 3]
            trial = offset // 3 + 1
            assignments = "ABB" if trial % 2 else "BAA"
            self.assertEqual([row["trial"] for row in records], [trial] * 3)
            self.assertEqual([row["phase"] for row in records], list(benchmark.CONTROLLED_PHASES))
            self.assertEqual([row["prompt_id"] for row in records], list(assignments))
            self.assertEqual([row["request"]["prompt"] for row in records],
                             [config["prompts"][identifier] for identifier in assignments])
            self.assertEqual(calls[offset:offset + 3], [row["request"] for row in records])
            self.assertEqual(calls[offset + 1], calls[offset + 2])
            self.assertIsNone(records[0]["before"]["loaded_model"])
            self.assertEqual(records[0]["device_vram_delta_mib"], 360)
            baseline = records[0]["lifecycle"]["vram_baseline"]
            self.assertEqual(baseline["status"], "verified" if offset else "no_unload_observed")
            self.assertEqual(records[1]["cache"]["status"], "reuse_observed")
            self.assertIsNone(records[1]["cache"]["matches_phase_expectation"])
            self.assertTrue(records[2]["cache"]["matches_phase_expectation"])
            self.assertAlmostEqual(records[2]["cache"]["hit_ratio_change_from_warm_fresh"], 5 / 18)
        self.assertEqual(summary["warm_cached"]["successful"], 5)
        self.assertEqual(summary["warm_cached"]["metrics"]["eval_count"]["mean"], 7)

    def test_cache_validation_uses_observations_even_when_unexpected(self):
        report, summary, _, _, _ = self.simulate(
            allow_unload=True, cache_counts=(1, None, 0)
        )
        cold, fresh, repeat = report["requests"][:3]
        self.assertFalse(cold["cache"]["matches_phase_expectation"])
        self.assertEqual(fresh["cache"]["status"], "unavailable")
        self.assertFalse(repeat["cache"]["matches_phase_expectation"])
        self.assertIsNone(repeat["cache"]["hit_ratio_change_from_warm_fresh"])
        self.assertEqual(summary["warm_cached"]["successful"], 5)
        self.assertEqual(summary["warm_fresh"]["metrics"]["cache_hit_ratio"]["missing"], 5)

    def test_without_opt_in_stops_before_second_cold_request(self):
        report, summary, config, calls, stops = self.simulate()
        self.assertEqual(report["status"], "failed")
        self.assertFalse(config["allow_model_unload"])
        self.assertEqual(len(calls), 3)
        self.assertEqual(stops, 0)
        self.assertEqual(summary["cold_fresh"]["precondition_failed"], 1)
        self.assertEqual(summary["cold_fresh"]["not_reached"], 3)

    def test_unload_only_exact_tag_and_verify_outcome(self):
        for tag, effective, ps_error, expected_stops in (
            ("other:alias", True, False, 0),
            ("qwen3.5:9b", False, False, 1),
            ("qwen3.5:9b", True, True, 0),
        ):
            with self.subTest(tag=tag, effective=effective, ps_error=ps_error):
                report, summary, _, calls, stops = self.simulate(
                    allow_unload=True, initial_tag=tag, stop_effective=effective, ps_error=ps_error
                )
                self.assertEqual(stops, expected_stops)
                self.assertEqual(calls, [])
                self.assertEqual(summary["cold_fresh"]["failed"], 0)
                self.assertEqual(report["requests"][0]["lifecycle"]["status"], "failed")

    def test_missing_warm_residency_prevents_generation(self):
        report, summary, _, calls, stops = self.simulate(
            allow_unload=True, lose_warm_residency=True
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(stops, 0)
        self.assertEqual(report["requests"][1]["status"], "precondition_failed")
        self.assertEqual(summary["warm_fresh"]["precondition_failed"], 1)

    def test_failed_measurement_is_preserved_and_never_retried(self):
        report, summary, _, calls, stops = self.simulate(allow_unload=True, fail_at=2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(stops, 0)
        self.assertEqual(report["requests"][1]["status"], "failed")
        self.assertIn("after", report["requests"][1])
        self.assertEqual(summary["warm_fresh"]["failed"], 1)
        self.assertEqual(summary["warm_fresh"]["metrics"]["ttfc_seconds"]["valid"], 0)

    def test_unverified_memory_still_allows_measurement_without_a_vram_delta(self):
        report, summary, _, calls, _ = self.simulate(allow_unload=True, vram_releases=False)
        self.assertEqual(len(calls), 15)
        second_cold = report["requests"][3]
        self.assertEqual(second_cold["lifecycle"]["vram_baseline"]["status"], "unverified")
        self.assertIsNone(second_cold["device_vram_delta_mib"])
        self.assertEqual(summary["cold_fresh"]["metrics"]["device_vram_delta_mib"]["missing"], 4)


class ControlledMetricTests(unittest.TestCase):
    def test_cache_ratio_and_unavailable_counts(self):
        for prompt, cached, status, ratio in (
            (20, 5, "reuse_observed", 0.25),
            (20, 0, "no_reuse_observed", 0),
            (0, 0, "no_reuse_observed", None),
            (20, None, "unavailable", None),
            (20, 21, "invalid_counts", None),
        ):
            with self.subTest(prompt=prompt, cached=cached):
                self.assertEqual(
                    benchmark.cache_observation({"prompt_eval_count": prompt,
                                                 "prompt_eval_cached_count": cached}),
                    {"status": status, "hit_ratio": ratio},
                )

    def test_statistics_keep_unusual_samples_and_count_missing_values(self):
        rows = [{"phase": "cold_fresh", "status": "completed",
                 "client": {"ttfc_seconds": value}}
                for value in (1.0, 1.0, 10.0, None)]
        rows[0]["device_vram_delta_mib"] = -2
        metrics = benchmark.phase_statistics(rows)["cold_fresh"]["metrics"]
        self.assertEqual(metrics["ttfc_seconds"], {
            "valid": 3, "missing": 1, "mean": 4.0, "median": 1.0,
            "sample_stddev": 27 ** 0.5, "min": 1.0, "max": 10.0,
        })
        self.assertIsNone(metrics["device_vram_delta_mib"]["sample_stddev"])
        self.assertIsNone(metrics["load_seconds"]["mean"])

    def test_vram_delta_requires_matching_device_indices(self):
        before = {"gpu_devices": {"value": [{"index": 1, "used_vram_mib": 100}]}}
        after = {"gpu_devices": {"value": [{"index": 0, "used_vram_mib": 110}]}}
        self.assertIsNone(benchmark.device_vram_delta(before, after))


class FakeClock:
    def __init__(self):
        self.now = 0

    def monotonic(self):
        return self.now

    def sleep(self, delay):
        self.now += delay


class StabilizationTests(unittest.TestCase):
    def simulate(self, values, *, timeout=3, reference=1200):
        clock = FakeClock()
        settings = benchmark.vram_settings({"timeout_seconds": timeout})
        snapshot = {"gpu_devices": {"value": [{"index": 0, "used_vram_mib": reference}]}}
        result = {}
        with (
            patch.object(benchmark.time, "monotonic", clock.monotonic),
            patch.object(benchmark.time, "sleep", clock.sleep),
            patch.object(benchmark, "gpu_snapshot",
                         side_effect=[[{"index": 0, "used_vram_mib": value}] for value in values]) as probe,
        ):
            benchmark.wait_for_vram_release(snapshot, settings, result)
            self.assertTrue(all(0 < call.args[0] <= timeout for call in probe.call_args_list))
        return result

    def test_requires_release_and_three_stable_samples(self):
        result = self.simulate([1200, 1180, 700, 702, 710])
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["duration_seconds"], 2)
        self.assertEqual([sample["release_mib"] for sample in result["samples"]],
                         [0, 20, 500, 498, 490])

    def test_no_meaningful_reduction_times_out(self):
        result = self.simulate([1200, 1180, 1180, 1180], timeout=2)
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["duration_seconds"], 2)
        self.assertEqual(len(result["samples"]), 4)

    def test_unstable_and_missing_readings_do_not_establish_baseline(self):
        result = self.simulate([600, 700, None, 600, 600, 700])
        self.assertEqual(result["status"], "unverified")
        self.assertIsNone(result["samples"][2]["release_mib"])

    def test_cannot_verify_release_without_loaded_reference(self):
        result = self.simulate([600] * 6, reference=None)
        self.assertEqual(result["reason"], "missing_loaded_reference")


class ScalingTests(unittest.TestCase):
    def config(self, axis):
        return benchmark.load_config(PILOT_CONFIG.with_name(f"{axis}-scaling.json"))

    def test_pilot_and_formal_schedules_with_distinct_reproducible_prompts(self):
        for axis in ("input", "output"):
            with self.subTest(axis=axis):
                config = self.config(axis)
                pilot = benchmark.scaling_plan(config, "pilot")
                formal = benchmark.scaling_plan(config, "formal")
                self.assertEqual(pilot, benchmark.scaling_plan(config, "pilot"))
                self.assertEqual(formal, benchmark.scaling_plan(config, "formal"))
                self.assertEqual(pilot[0]["kind"], "warmup")
                self.assertEqual(formal[0]["output_token_cap"], 1)
                self.assertEqual({row["kind"] for row in pilot[1:]}, {"calibration"})
                self.assertEqual({row["kind"] for row in formal[1:]}, {"measurement"})
                self.assertEqual(len(pilot), 6)
                self.assertEqual(len(formal), 26)
                for block in range(1, 6):
                    levels = [row["level"] for row in formal if row["block"] == block]
                    self.assertEqual(sorted(levels), config["levels"])
                prompts = [row["request"]["prompt"] for row in formal]
                self.assertEqual(len({prompt.split()[0] for prompt in prompts}), 26)
                self.assertFalse(set(prompts) & {row["request"]["prompt"] for row in pilot})

    def test_input_and_output_settings(self):
        for axis, levels in (
            ("input", [128, 512, 1024, 2048, 3072]),
            ("output", [32, 64, 128, 256, 512]),
        ):
            with self.subTest(axis=axis):
                config = self.config(axis)
                records = benchmark.scaling_plan(config, "pilot")[1:]
                self.assertEqual(sorted(record["level"] for record in records), levels)
                for record in records:
                    self.assertEqual(record["target_input_tokens"], record["level"] if axis == "input" else 512)
                    self.assertEqual(record["output_token_cap"], 128 if axis == "input" else record["level"])
                    self.assertEqual(record["request"]["options"]["num_ctx"], 4096)
                    self.assertEqual(record["request"]["options"]["seed"], 42)
                    self.assertEqual(record["request"]["prompt"].count("retry budget"),
                                     record["synthetic_record_count"])

    def test_cache_threshold_early_output_observed_axes_and_missing_data(self):
        for axis in ("input", "output"):
            config = self.config(axis)
            entry = benchmark.scaling_plan(config, "pilot")[1]
            for cached, expected in ((5, False), (6, True), (None, None)):
                final = {**FINAL, "prompt_eval_count": 100, "prompt_eval_cached_count": cached}
                result = benchmark.scaling_observations(
                    {**entry, "server": benchmark.server_metrics(final)}, config
                )
                self.assertIs(result["cache_contaminated"], expected)
                self.assertTrue(result["early_output_stop"])
                self.assertEqual(result["observed_axis_tokens"], 100 if axis == "input" else 7)
            missing = benchmark.scaling_observations(entry, config)
            self.assertIsNone(missing["early_output_stop"])
            self.assertIsNone(missing["observed_axis_tokens"])

    def simulate(self, *, mode=None, wrong_context=False, fail_at=None):
        config_path = PILOT_CONFIG.with_name("output-scaling.json")
        placed = {"name": "qwen3.5:9b", "processor": "100% GPU", "context": 4096}
        calls = []

        def snapshot(request, *, before):
            model = placed if calls else None
            if wrong_context and len(calls) == 1 and before:
                model = {**placed, "context": 2048}
            return {"loaded_model": model, "ollama_ps": {"error": None}}

        def measure(request, timeout, raw):
            calls.append(request)
            raw.write(ndjson(FINAL))
            if fail_at == len(calls):
                return {"status": "failed", "error": "synthetic incomplete stream"}
            final = {**FINAL, "prompt_eval_count": 100}
            return {"status": "completed", "error": None, "server": benchmark.server_metrics(final)}

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(benchmark, "snapshot", side_effect=snapshot),
            patch.object(benchmark, "measure", side_effect=measure),
        ):
            path = Path(directory)
            report = benchmark.run_benchmark(path, config_path, mode=mode)
            groups = json.loads((path / "group-summary.json").read_text())
            plan = json.loads((path / "request-plan.json").read_text())
            self.assertEqual(len(list(path.glob("*-stream.ndjson"))), len(calls))
            self.assertEqual(json.loads((path / "results.json").read_text()), report)
            return report, groups, plan, calls

    def test_runner_defaults_to_calibration_and_preserves_flagged_observations(self):
        report, groups, plan, calls = self.simulate()
        self.assertEqual(report["mode"], "pilot")
        self.assertEqual(report["status"], "completed")
        self.assertEqual(calls, [entry["request"] for entry in plan])
        self.assertEqual(len(calls), 6)
        for group in groups.values():
            self.assertEqual(group["successful"], 1)
            self.assertEqual(group["early_output_stops"], 1)
            self.assertEqual(group["cache_contaminated"], 1)
            self.assertEqual(group["metrics"]["eval_count"]["median"], 7)
            self.assertEqual(group["metrics"]["ttfc_seconds"]["missing"], 1)

    def test_formal_runner_keeps_warmup_out_of_group_counts(self):
        report, groups, _, calls = self.simulate(mode="formal")
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["requests"][0]["kind"], "warmup")
        self.assertEqual(len(calls), 26)
        self.assertTrue(all(group["planned"] == group["successful"] == 5 for group in groups.values()))

    def test_runner_stops_on_precondition_or_stream_failure(self):
        for options, expected_status, expected_requests in (
            ({"wrong_context": True}, "precondition_failed", 1),
            ({"fail_at": 2}, "failed", 2),
        ):
            with self.subTest(options=options):
                report, groups, _, calls = self.simulate(**options)
                self.assertEqual(report["status"], "failed")
                self.assertEqual(report["requests"][-1]["status"], expected_status)
                self.assertEqual(len(calls), expected_requests)
                self.assertEqual(sum(group["not_reached"] for group in groups.values()), 4)


if __name__ == "__main__":
    unittest.main()
