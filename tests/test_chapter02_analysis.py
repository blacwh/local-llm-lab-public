"""Synthetic arithmetic fixtures and read-only replay checks for Chapter 02."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.scripts import analyze_chapter02 as analysis


class StatisticsTests(unittest.TestCase):
    def test_ordinary_least_squares_preserves_provenance(self):
        rows = [
            {"x": x, "y": y, "run_id": "synthetic", "request_id": str(x)}
            for x, y in ((1, 3), (2, 5), (3, 7))
        ]
        fit = analysis.regression(rows, "x", "y")
        self.assertEqual((fit["slope"], fit["intercept"], fit["r_squared"]), (2, 1, 1))
        self.assertEqual((fit["sample_count"], fit["x_min"], fit["x_max"]), (3, 1, 3))
        self.assertEqual(fit["source_run_ids"], ["synthetic"])
        self.assertEqual(fit["request_ids"], ["1", "2", "3"])
        with self.assertRaises(ValueError):
            analysis.regression([rows[0], rows[0]], "x", "y")

    def test_sample_statistics_with_missing_or_zero_mean(self):
        values = analysis.stats([10, 20, None, 30])
        self.assertEqual(values["sample_stddev"], 10)
        self.assertEqual(values["coefficient_of_variation"], 0.5)
        self.assertEqual(values["missing"], 1)
        self.assertIsNone(analysis.stats([0, 0])["coefficient_of_variation"])
        self.assertIsNone(analysis.stats([4])["sample_stddev"])

    def test_decimal_and_binary_weight_units(self):
        self.assertEqual(analysis.bytes_to_gb(10**9), 1)
        self.assertEqual(analysis.bytes_to_gib(2**30), 1)
        result = analysis.hardware_comparison([{"decode_tokens_per_second": 60}])
        self.assertEqual(result["theoretical_bandwidth_gb_per_second"], 448)
        self.assertAlmostEqual(result["weight_streaming_proxy_tokens_per_second"], 79.58630583448345)
        self.assertFalse(result["projector_included"])

    def test_controlled_sample_eligibility_and_separation(self):
        row = {"dataset": "utilization_formal", "status": "completed", "kind": "measurement",
               "integrity_issues": [], "block": 1, "cache_contaminated": False}
        for changes, expected in (
            ({}, "primary"), ({"kind": "warmup"}, "warmup"), ({"block": 3}, "unbalanced_block"),
            ({"status": "validation_failed"}, "validation_failed"),
            ({"cache_contaminated": True}, "contaminated"), ({"integrity_issues": ["bad"]}, "integrity_failed"),
            ({"dataset": "utilization_diagnostic"}, "supplemental"),
        ):
            self.assertEqual(analysis.sample_class({**row, **changes}, {1, 2}), expected)

    def test_residual_denominators_and_extrapolation(self):
        row = dict.fromkeys(("dataset", "run_id", "request_id", "block", "level", "status",
                             "sample_class", "cache_contaminated", "requested_context"))
        row.update(input_tokens=3272, prefill_seconds=2)
        result = analysis.residual(row)
        predicted = 0.07465285 + 0.00032124029 * 3272
        self.assertTrue(result["extrapolation_above_range"])
        self.assertEqual(result["relative_signed_deviation_vs_prediction"], (2 - predicted) / predicted)
        self.assertEqual(result["relative_absolute_error_vs_observed"], abs(2 - predicted) / 2)


class EnergyTests(unittest.TestCase):
    row = {"run_id": "synthetic", "request_id": "test", "kind": "measurement", "sample_class": "primary",
           "request_started_at": "2026-01-01T00:00:01+09:00", "end_to_end_seconds": 3, "output_tokens": 10}

    def sample(self, time, power):
        return {"observed_at": f"2026-01-01T00:00:{time}+09:00", "value": [{"power_w": power}]}

    def test_uses_irregular_intervals_and_no_boundary_extrapolation(self):
        result = analysis.integrate_energy(self.row, [
            self.sample("00.900", 200), self.sample("01.200", 10), self.sample("01.700", 30),
            self.sample("03.200", 50), self.sample("04.100", 200),
        ])
        self.assertEqual(result["energy_j"], 70)
        self.assertEqual(result["energy_j_per_output_token"], 7)
        self.assertEqual(result["sample_count"], 3)
        self.assertAlmostEqual(result["coverage_fraction"], 2 / 3)
        self.assertEqual(result["coverage_status"], "partial")

    def test_missing_power_breaks_integration(self):
        result = analysis.integrate_energy(self.row, [
            self.sample("01.100", 100), self.sample("02.100", None),
            self.sample("03.100", 100),
        ])
        self.assertEqual(result["missing_power_samples"], 1)
        self.assertIsNone(result["energy_j"])
        self.assertEqual(result["coverage_fraction"], 0)
        empty = analysis.integrate_energy(self.row, [])
        self.assertEqual(empty["coverage_status"], "missing_telemetry")
        self.assertIsNone(empty["energy_j"])

    def test_cold_load_energy_has_no_per_token_value(self):
        result = analysis.integrate_energy({**self.row, "kind": "cold_load", "output_tokens": 0}, [
            self.sample("01.100", 100), self.sample("02.100", 100),
        ])
        self.assertEqual(result["energy_j"], 100)
        self.assertIsNone(result["energy_j_per_output_token"])


class ArtifactReplayTests(unittest.TestCase):
    def test_replay_uses_the_pinned_runs_and_keeps_the_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self.assertEqual(analysis.run(output), 0)
            fits = json.loads((output / "models.json").read_text())["fits"]
            for key, count, expected in (("prefill", 25, 0.9966831451698842),
                                         ("decode", 25, 0.9996056625173003),
                                         ("incremental_vram", 15, 0.9914350738244432)):
                self.assertEqual(fits[key]["sample_count"], count)
                self.assertAlmostEqual(fits[key]["r_squared"], expected)
            with (output / "requests.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 172)
            formal = [r for r in rows if r["dataset"] == "utilization_formal"]
            self.assertEqual(sum(r["sample_class"] == "primary" for r in formal), 12)
            self.assertEqual([r["request_id"] for r in formal if r["status"] == "validation_failed"], ["3-8192"])
            self.assertEqual(sum(r["sample_class"] == "supplemental" for r in rows), 6)
            self.assertEqual(json.loads((output / "anomalous-16k.json").read_text())["telemetry_count"], 47)

    def test_rejects_historical_output_directories(self):
        with self.assertRaises(ValueError):
            analysis.run(analysis.RESULTS / "should-not-be-created")
