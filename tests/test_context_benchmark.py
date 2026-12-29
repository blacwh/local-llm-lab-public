"""Synthetic Chapter 02.4 observations. No real server, shell command or GPU."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.scripts import benchmark


CONFIG = Path(__file__).resolve().parents[1] / "benchmarks/configs/context-scaling.json"
UTILIZATION_CONFIG = CONFIG.with_name("long-context-utilization.json")


class ContextPlanTests(unittest.TestCase):
    def test_ascending_pilot_and_explicit_context_in_each_phase(self):
        config = benchmark.load_config(CONFIG)
        levels = benchmark.select_context_levels(config, "pilot", 8192, None)
        plan = benchmark.context_plan(config, "pilot", levels)
        self.assertEqual(plan, benchmark.context_plan(config, "pilot", levels))
        self.assertEqual([trial["requested_context"] for trial in plan], [2048, 4096, 8192])
        for trial in plan:
            cold, warm, measured = trial["requests"]
            self.assertEqual([row["request"]["options"]["num_ctx"] for row in trial["requests"]],
                             [trial["requested_context"]] * 3)
            self.assertEqual(cold["request"]["prompt"], "")
            self.assertEqual(warm["request"]["options"]["num_predict"], 64)
            self.assertEqual(measured["request"]["options"]["num_predict"], 128)
            self.assertEqual(measured["request"]["prompt"].count("retry budget"), 24)
            self.assertNotEqual(warm["request"]["prompt"].split()[0],
                                measured["request"]["prompt"].split()[0])

    def test_formal_requires_explicit_supported_levels(self):
        config = benchmark.load_config(CONFIG)
        selected = benchmark.select_context_levels(config, "formal", 8192, [8192, 2048])
        plan = benchmark.context_plan(config, "formal", selected)
        self.assertEqual([row["requested_context"] for row in plan], [2048] * 3 + [8192] * 3)
        for maximum, levels in ((None, None), (4096, [8192]), (None, [65536]), (None, [2048, 2048])):
            with self.subTest(maximum=maximum, levels=levels):
                with self.assertRaises(benchmark.BenchmarkError):
                    benchmark.select_context_levels(config, "formal", maximum, levels)


class ContextRunnerTests(unittest.TestCase):
    def simulate(self, *, initial_context=None, authorize=True, max_context=4096,
                 observed_context=None, placement="100% GPU", idle_used=10000,
                 unloaded_used=4000, available_ram=8000, unrelated=False,
                 bad_digest=False, unsettled=False, timeout_at=None, warmed_used=None,
                 utilization=False, formal_levels=None, truncate_at=None, drop_before=None,
                 mode=None):
        path_config = UTILIZATION_CONFIG if utilization else CONFIG
        config = benchmark.load_config(path_config)
        digest = config["expected_model_digest"]
        calls, stops = [], []
        state = {"context": initial_context, "after_stop": False}
        elapsed = 0.0

        def sleep(seconds):
            nonlocal elapsed
            elapsed += seconds

        def gpu(_timeout=5):
            used = idle_used if state["context"] or (unsettled and state["after_stop"]) else unloaded_used
            if warmed_used is not None and state["context"] and len(calls) >= 2:
                used = warmed_used
            return [{"index": 0, "used_vram_mib": used, "total_vram_mib": 16311}]

        def snapshot(request, *, before):
            if before and len(calls) == drop_before:
                state["context"] = None
            context = state["context"]
            loaded = ({"name": request["model"], "id": digest[:12], "context": context,
                       "processor": placement} if context is not None else None)
            return {
                "installed_model": {"value": {"digest": "wrong" if bad_digest else digest,
                                              "details": {"quantization_level": "Q4_K_M"}}},
                "ollama_ps": {"error": None, "loaded_entry_count": int(loaded is not None) + int(unrelated)},
                "loaded_model": loaded, "gpu_devices": {"value": gpu()},
            }

        def command(args, *, env, timeout):
            self.assertEqual(env["OLLAMA_HOST"], "127.0.0.1:11434")
            stops.append(args)
            state.update(context=None, after_stop=True)

        def measure(request, timeout, raw):
            calls.append(request)
            state["context"] = observed_context or request["options"]["num_ctx"]
            if len(calls) == timeout_at:
                raw.write(b'{"response":"partial"}\n')
                return {"status": "failed", "error": "Generate transport failed (TimeoutError)"}
            input_tokens = (71 + 20 * request["prompt"].count("retry budget")) if request["prompt"] else 0
            if truncate_at == len(calls):
                input_tokens = 10
            final = {"done": True, "done_reason": "load" if not request["prompt"] else "length",
                     "prompt_eval_count": input_tokens,
                     "prompt_eval_cached_count": 0, "eval_count": request["options"]["num_predict"]
                     if request["prompt"] else 0, "load_duration": 1_000_000_000,
                     "prompt_eval_duration": 1_000_000_000}
            raw.write((json.dumps(final) + "\n").encode())
            return {"status": "completed", "error": None, "server": benchmark.server_metrics(final)}

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(benchmark, "snapshot", side_effect=snapshot),
            patch.object(benchmark, "host_memory", return_value={
                "available_ram_mib": available_ram, "total_ram_mib": 19800, "total_swap_mib": 4096,
            }),
            patch.object(benchmark, "gpu_snapshot", side_effect=gpu),
            patch.object(benchmark, "gpu_telemetry", side_effect=gpu),
            patch.object(benchmark, "command_output", side_effect=command),
            patch.object(benchmark, "measure", side_effect=measure),
            patch.object(benchmark.time, "sleep", side_effect=sleep),
            patch.object(benchmark.time, "monotonic", side_effect=lambda: elapsed),
        ):
            path = Path(directory)
            result = benchmark.run_benchmark(
                path, path_config, allow_model_unload=authorize,
                max_context=None if utilization else max_context, levels=formal_levels,
                mode=mode or ("formal" if formal_levels else None),
            )
            self.assertEqual(json.loads((path / "results.json").read_text()), result)
            group = json.loads((path / ("group-summary.json" if utilization else "context-summary.json")).read_text())
            if utilization:
                comparison = json.loads((path / "prefill-comparison.json").read_text())
                self.assertEqual(comparison["baseline"], benchmark.PREFILL_BASELINE)
            raw = {file.name: file.read_bytes() for file in path.glob("*.ndjson")}
            telemetry = [json.loads(line) for line in (path / "gpu-telemetry.jsonl").read_text().splitlines()]
            return result, group, raw, telemetry, calls, stops

    def test_independent_trials_and_raw_artifacts(self):
        report, groups, raw, telemetry, calls, stops = self.simulate(initial_context=4096)
        self.assertEqual(report["status"], "completed")
        self.assertEqual([row["options"]["num_ctx"] for row in calls], [2048] * 3 + [4096] * 3)
        self.assertEqual(stops, [["ollama", "stop", "qwen3.5:9b"]] * 3)
        self.assertEqual(groups["2048"]["trial_resources"][0]["incremental_vram_mib"], 6000)
        self.assertEqual(groups["2048"]["measurements"]["successful"], 1)
        self.assertEqual(groups["2048"]["warmup"]["successful"], 1)
        self.assertEqual(groups["2048"]["cold_load"]["metrics"]["load_seconds"]["median"], 1)
        for trial in report["trials"]:
            self.assertEqual(trial["prepare"]["vram_baseline"]["status"], "verified")
            self.assertEqual(trial["cleanup"]["vram_baseline"]["status"], "verified")
            for record in trial["requests"]:
                terminal = json.loads(raw[record["raw_stream"]])
                self.assertEqual(terminal, record["server"]["final_response"])
        self.assertTrue(telemetry)
        self.assertTrue(all("request_id" in row and "observed_at" in row for row in telemetry))

    def test_no_unload_without_authorization(self):
        for initial, expected_calls in ((4096, 0), (None, 3)):
            with self.subTest(initial=initial):
                report, _, _, _, calls, stops = self.simulate(initial_context=initial, authorize=False)
                self.assertEqual(len(calls), expected_calls)
                self.assertEqual(stops, [])
                self.assertIn("already loaded", report["stop_reason"])

    def test_identity_and_resource_guards_stop_escalation(self):
        cases = (
            ({"bad_digest": True}, "digest", 0),
            ({"unrelated": True}, "unrelated", 0),
            ({"available_ram": 2000}, "RAM guard", 0),
            ({"unloaded_used": 9000}, "VRAM guard", 0),
            ({"idle_used": 15000}, "VRAM guard", 1),
            ({"warmed_used": 15000}, "VRAM guard", 2),
            ({"observed_context": 4096}, "observed 4096", 1),
            ({"placement": "44%/56% CPU/GPU"}, "All-GPU placement", 1),
            ({"initial_context": 4096, "unsettled": True}, "unverified", 0),
        )
        for options, reason, request_count in cases:
            with self.subTest(options=options):
                report, groups, _, _, calls, stops = self.simulate(**options)
                self.assertEqual(report["status"], "failed")
                self.assertIn(reason, report["stop_reason"])
                self.assertEqual(len(report["trials"]), 1)
                self.assertEqual(groups["2048"]["measurements"]["successful"], 0)
                self.assertEqual(len(calls), request_count)
                if options.get("placement"):
                    states = groups["2048"]["trial_resources"][0]["observed_loaded_states"]
                    self.assertEqual(states[0]["loaded_model"]["processor"], options["placement"])
                    self.assertEqual(len(stops), 1)

    def test_timeout_retains_partial_stream_and_cleans_up(self):
        report, groups, raw, _, calls, stops = self.simulate(timeout_at=3)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(stops), 1)
        entry = report["trials"][0]["requests"][-1]
        self.assertEqual(raw[entry["raw_stream"]], b'{"response":"partial"}\n')
        self.assertIn("TimeoutError", report["stop_reason"])
        self.assertEqual(groups["2048"]["measurements"]["failed"], 1)

    def test_utilization_runs_one_load_and_one_cleanup(self):
        report, groups, raw, telemetry, calls, stops = self.simulate(utilization=True)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(len(report["trials"]), 1)
        trial = report["trials"][0]
        self.assertIn("loaded_idle_before_warmup", trial)
        self.assertIn("loaded_idle", trial)
        self.assertEqual(len(calls), 8)
        self.assertEqual(len(raw), 8)
        self.assertEqual(len(stops), 1)
        self.assertTrue(all(request["options"]["num_ctx"] == 32768 for request in calls))
        self.assertTrue(all(group["successful"] == 1 for group in groups.values()))
        self.assertTrue(trial["requests"][-1]["prefill_comparison"]["extrapolation"])
        self.assertTrue(any(row["phase"] == "calibration" for row in telemetry))

    def test_utilization_formal_subset_has_three_blocks_without_reload(self):
        report, groups, _, _, calls, stops = self.simulate(
            utilization=True, formal_levels=[512, 4096]
        )
        self.assertEqual(report["status"], "completed")
        self.assertEqual(len(calls), 8)
        self.assertEqual(len(stops), 1)
        self.assertTrue(all(group["successful"] == 3 for group in groups.values()))
        self.assertEqual(set(groups), {"512", "4096"})

    def test_diagnostic_is_a_separate_single_resident_block_with_observed_memory(self):
        report, groups, raw, _, calls, stops = self.simulate(utilization=True, mode="diagnostic")
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["mode"], "diagnostic")
        self.assertEqual(report["diagnostic_environment"]["classification"], "supplemental_diagnostic")
        self.assertEqual(report["diagnostic_environment"]["current_environment"]["id"], "B")
        self.assertEqual(report["environment"]["host_memory"]["value"]["total_ram_mib"], 19800)
        self.assertEqual(len(calls), 8)
        self.assertEqual(len(raw), 8)
        self.assertEqual(len(stops), 1)
        self.assertEqual(len(groups), 6)
        self.assertTrue(all(group["successful"] == group["planned"] == 1 for group in groups.values()))

    def test_diagnostic_keeps_the_available_ram_guard(self):
        report, _, _, _, calls, _ = self.simulate(
            utilization=True, mode="diagnostic", available_ram=4095
        )
        self.assertEqual(calls, [])
        self.assertIn("Host RAM guard", report["stop_reason"])

    def test_utilization_stops_on_truncation_residency_change_or_resource_pressure(self):
        for options, status, reason, calls_expected in (
            ({"truncate_at": 4}, "validation_failed", "truncation", 4),
            ({"drop_before": 3}, "precondition_failed", "unexpectedly unloaded", 3),
            ({"warmed_used": 15000}, "validation_failed", "VRAM guard", 2),
            ({"timeout_at": 3}, "failed", "TimeoutError", 3),
        ):
            with self.subTest(options=options):
                report, _, _, _, calls, _ = self.simulate(utilization=True, **options)
                self.assertEqual(report["status"], "failed")
                self.assertIn(reason, report["stop_reason"])
                self.assertEqual(len(calls), calls_expected)
                self.assertEqual(report["trials"][0]["requests"][-1]["status"], status)


class UtilizationPlanTests(unittest.TestCase):
    def test_calibration_reduces_prompt_before_scheduling_if_headroom_requires_it(self):
        config = benchmark.load_config(UTILIZATION_CONFIG)
        config["minimum_context_headroom_tokens"] = 8192
        pilot = benchmark.utilization_plan(config, "pilot", config["levels"])[0]["requests"]
        self.assertEqual([row["level"] for row in pilot[2:]], config["levels"])
        largest = pilot[-1]
        self.assertEqual(largest["calibration_adjustment"], "record_count_reduced_for_headroom")
        self.assertLess(largest["synthetic_record_count"], largest["estimated_record_count_before_budget"])
        self.assertGreaterEqual(largest["nominal_headroom_tokens"], 8192)
        self.assertEqual(largest["request"]["prompt"].count("retry budget"), largest["synthetic_record_count"])

    def test_formal_schedule_has_distinct_openings_and_is_reproducible(self):
        config = benchmark.load_config(UTILIZATION_CONFIG)
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.select_utilization_levels(config, "formal", None)
        levels = benchmark.select_utilization_levels(config, "formal", config["levels"])
        plan = benchmark.utilization_plan(config, "formal", levels)
        self.assertEqual(plan, benchmark.utilization_plan(config, "formal", levels))
        rows = plan[0]["requests"][2:]
        self.assertEqual(len(rows), 18)
        self.assertEqual(len({row["request"]["prompt"].split()[0] for row in rows}), 18)
        self.assertNotEqual([row["level"] for row in rows[:6]], levels)
        for block in range(1, 4):
            self.assertEqual(sorted(row["level"] for row in rows if row["block"] == block), levels)

    def test_prediction_uses_actual_input_and_fixed_coefficients(self):
        for tokens, beyond in ((3271, False), (3272, True)):
            server = {"prompt_eval_count": tokens, "durations_seconds": {"prompt_eval_duration": 2.0}}
            model = benchmark.prefill_comparison(server)
            prediction = 0.07465285 + 0.00032124029 * tokens
            self.assertEqual(model["predicted_prefill_seconds"], prediction)
            self.assertEqual(model["signed_residual_seconds"], 2.0 - prediction)
            self.assertEqual(model["absolute_error_seconds"], abs(2.0 - prediction))
            self.assertEqual(model["relative_error"], abs(2.0 - prediction) / 2.0)
            self.assertIs(model["extrapolation"], beyond)
        self.assertIsNone(benchmark.prefill_comparison({})["predicted_prefill_seconds"])


class MonitorTests(unittest.TestCase):
    def test_runtime_memory_distinguishes_total_from_available(self):
        with patch.object(Path, "read_text", return_value=(
            "MemTotal:       20491264 kB\nMemAvailable:    8125440 kB\n"
            "SwapTotal:       4194304 kB\nSwapFree:        3145728 kB\n"
        )):
            memory = benchmark.host_memory()
        self.assertEqual(memory["total_ram_mib"], 20011)
        self.assertEqual(memory["available_ram_mib"], 7935)
        self.assertEqual(memory["total_swap_mib"], 4096)
        self.assertEqual(memory["free_swap_mib"], 3072)

    def test_null_for_unavailable_fields(self):
        csv = "0, 4096, 16311, N/A, [Not Supported], 51, 23.45, -, 800\n"
        with patch.object(benchmark, "command_output", return_value=csv):
            result = benchmark.gpu_telemetry()[0]
        self.assertEqual(result["used_vram_mib"], 4096)
        self.assertEqual(result["power_w"], 23.45)
        self.assertIsNone(result["gpu_utilization_percent"])
        self.assertIsNone(result["memory_utilization_percent"])
        self.assertIsNone(result["graphics_clock_mhz"])

    def test_worker_joins_on_normal_error_and_interrupted_exit(self):
        for failure in (None, TimeoutError, KeyboardInterrupt):
            with self.subTest(failure=failure):
                ready = threading.Event()

                def sample():
                    ready.set()
                    return [{"used_vram_mib": 42}]

                monitor = benchmark.GpuMonitor(0.3)
                with patch.object(benchmark, "gpu_telemetry", side_effect=sample):
                    if failure is None:
                        with monitor:
                            self.assertTrue(ready.wait(1))
                    else:
                        with self.assertRaises(failure):
                            with monitor:
                                self.assertTrue(ready.wait(1))
                                raise failure()
                self.assertFalse(monitor.worker.is_alive())
                self.assertEqual(monitor.samples[0]["value"][0]["used_vram_mib"], 42)
