"""Reproduce Chapter 02 statistics from saved artifacts, without inference."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks/results"
DEFAULT_OUTPUT = ROOT / "benchmarks/analysis/chapter02"
DIGEST = "56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90"
SOURCES = {
    "cold_warm_pilot": ("20261226T130809+0900-7dtdao6z", "cold versus warm potentially cached", None, 2, 2),
    "cold_warm": ("20261226T132359+0900-787f_9_w", "controlled cold warm fresh and cached", None, 15, 15),
    "input_pilot": ("20261226T140337+0900-1slorytb", "input length scaling", "pilot", 6, 5),
    "output_pilot": ("20261226T140715+0900-rjr_lvih", "output length scaling", "pilot", 6, 5),
    "input_formal": ("20261226T142021+0900-7dx19130", "input length scaling", "formal", 26, 25),
    "output_formal": ("20261226T142212+0900-rvpnjlkg", "output length scaling", "formal", 26, 25),
    "allocation_pilot": ("20261226T145153+0900-93vadtbu", "context allocation scaling", "pilot", 15, 5),
    "allocation_formal": ("20261226T150302+0900-j8kddhna", "context allocation scaling", "formal", 45, 15),
    "utilization_pilot": ("20261226T152331+0900-ux_axkar", "long context utilization", "pilot", 8, 6),
    "utilization_formal": ("20261226T152837+0900-mmy_ewl5", "long context utilization", "formal", 15, 12),
    "utilization_diagnostic": ("20261226T155147+0900-k53jj5f_", "long context utilization", "diagnostic", 8, 6),
}
LONG_LEVELS = {512, 2048, 4096, 8192, 16384, 24576}
EXPECTED_LEVELS = {
    "input length scaling": {128, 512, 1024, 2048, 3072},
    "output length scaling": {32, 64, 128, 256, 512},
    "context allocation scaling": {2048, 4096, 8192, 16384, 32768},
    "long context utilization": LONG_LEVELS,
}
ANOMALY = (SOURCES["utilization_pilot"][0], "1-16384")
BASELINE = {"intercept_seconds": 0.07465285, "slope_seconds_per_token": 0.00032124029,
            "configured_context": 4096, "minimum_input_tokens": 150, "maximum_input_tokens": 3271,
            "source_run_id": SOURCES["input_formal"][0]}
MSI = "https://www.msi.com/Graphics-Card/GeForce-RTX-5060-Ti-16G-GAMING-OC/Specification"
NSIGHT = "https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts"
WEIGHT_SOURCE = "docs/environment/model-inspection-2026-12-25.txt"
METRICS = (
    "ttfc_seconds", "end_to_end_seconds", "load_seconds", "prefill_seconds", "decode_seconds",
    "total_seconds", "decode_tokens_per_second", "uncached_prefill_tokens_per_second",
    "input_tokens", "cached_tokens", "uncached_tokens", "output_tokens", "loaded_idle_vram_mib",
    "loaded_idle_free_vram_mib", "incremental_vram_mib", "sampled_peak_vram_mib",
    "request_vram_delta_mib",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def stats(values):
    valid = [value for value in values if number(value)]
    mean = statistics.mean(valid) if valid else None
    deviation = statistics.stdev(valid) if len(valid) >= 2 else None
    return {
        "count": len(valid), "missing": len(values) - len(valid),
        "median": statistics.median(valid) if valid else None, "mean": mean,
        "sample_stddev": deviation, "min": min(valid, default=None), "max": max(valid, default=None),
        "coefficient_of_variation": deviation / mean if deviation is not None and mean > 0 else None,
    }


def regression(rows, x_field, y_field):
    x = [row[x_field] for row in rows]
    y = [row[y_field] for row in rows]
    if len(x) < 2 or any(not number(value) for value in x + y) or min(x) == max(x):
        raise ValueError(f"Invalid regression inputs for {x_field} and {y_field}")
    slope, intercept = statistics.linear_regression(x, y)
    return {
        "x_field": x_field, "y_field": y_field, "slope": slope, "intercept": intercept,
        "r_squared": statistics.correlation(x, y) ** 2 if min(y) != max(y) else None,
        "sample_count": len(rows), "x_min": min(x), "x_max": max(x), "y_min": min(y), "y_max": max(y),
        "source_run_ids": sorted({row["run_id"] for row in rows}),
        "request_ids": [row["request_id"] for row in rows],
    }


def sample_class(row, balanced_blocks):
    if row["status"] != "completed":
        return row["status"]
    if row["integrity_issues"]:
        return "integrity_failed"
    if row["kind"] in ("warmup", "cold_load"):
        return row["kind"]
    if row["dataset"] == "utilization_formal" and row["block"] not in balanced_blocks:
        return "unbalanced_block"
    if row["cache_contaminated"] is True:
        return "contaminated"
    if row["dataset"] == "utilization_diagnostic":
        return "supplemental"
    if row["dataset"].endswith("_pilot"):
        return "pilot"
    return "primary"


def gpu_memory(snapshot):
    devices = snapshot.get("gpu_devices", {}).get("value") or []
    if len(devices) != 1:
        return None, None
    device = devices[0]
    used, total = device.get("used_vram_mib"), device.get("total_vram_mib")
    return used, total - used if number(used) and number(total) else None


def lifecycle_state(record, end):
    snapshot = record.get(end, {})
    return snapshot.get("loaded_model") or {}


def verify_record(path, config, record, trial, stream_name, duration, seconds, plan_entry):
    issues = []
    request = record.get("request", config["request"])
    options = request.get("options", {})
    cap = record.get("output_token_cap", config["request"]["options"]["num_predict"])
    context = trial.get("requested_context", config["request"]["options"]["num_ctx"])
    expected_cap = 128
    if record.get("kind") == "warmup":
        expected_cap = 64 if "id" in trial else 1
    elif config["experiment"] == "output length scaling":
        expected_cap = record.get("level")
    if (
        request.get("model") != "qwen3.5:9b" or request.get("stream") is not True
        or request.get("think") is not False or request.get("keep_alive") != "5m"
        or options != {"num_ctx": context, "num_predict": expected_cap, "temperature": 0, "seed": 42}
        or cap != expected_cap
    ):
        issues.append("unexpected_request_configuration")
    if plan_entry is not None and plan_entry["request"] != request:
        issues.append("request_plan_mismatch")
    for edge in ("before", "after"):
        snapshot = record.get(edge) or {}
        installed = snapshot.get("installed_model", {}).get("value") or {}
        if installed.get("digest") != DIGEST or installed.get("details", {}).get("quantization_level") != "Q4_K_M":
            issues.append(f"{edge}_model_identity_unverified")
        if snapshot.get("ollama_ps", {}).get("error") or "ollama_ps" not in snapshot:
            issues.append(f"{edge}_residency_unverified")
        cold = record.get("phase", "").startswith("cold") or record.get("kind") == "cold_load"
        if edge == "before" and cold:
            if snapshot.get("loaded_model") is not None:
                issues.append("cold_model_already_loaded")
        elif edge != "before" or record.get("kind") != "warmup" or snapshot.get("loaded_model"):
            loaded = snapshot.get("loaded_model") or {}
            if loaded.get("context") != context or loaded.get("processor") != "100% GPU":
                issues.append(f"{edge}_context_or_placement_mismatch")
    if "id" in trial and trial.get("prepare", {}).get("status") != "verified":
        issues.append("unverified_trial_preparation")
    if record.get("phase") == "cold_fresh" and record.get("lifecycle", {}).get("status") != "verified_unloaded":
        issues.append("unverified_cold_warm_lifecycle")
    if config["experiment"] == "context allocation scaling" and trial.get("cleanup", {}).get("status") != "verified":
        issues.append("unverified_allocation_trial_cleanup")
    if config["experiment"] == "context allocation scaling":
        if any(trial.get(phase, {}).get("vram_baseline", {}).get("status") != "verified"
               for phase in ("prepare", "cleanup")):
            issues.append("unverified_allocation_vram_baseline")
        unloaded = gpu_memory(trial.get("unloaded_baseline", {}))[0]
        idle = gpu_memory(trial.get("loaded_idle", {}))[0]
        if not number(unloaded) or not number(idle) or trial.get("incremental_vram_mib") != idle - unloaded:
            issues.append("allocation_vram_delta_mismatch")
    server = record.get("server", {})
    final = server.get("final_response")
    if stream_name:
        if Path(stream_name).name != stream_name:
            issues.append("invalid_raw_stream_path")
        else:
            try:
                stream = read_jsonl(path / stream_name)
                if final is not None and (not stream or stream[-1] != final):
                    issues.append("raw_final_mismatch")
                response = "".join(item.get("response", "") for item in stream)
                if response != record.get("client", {}).get("response_text"):
                    issues.append("raw_text_mismatch")
            except (OSError, ValueError, TypeError, AttributeError):
                issues.append("raw_stream_unreadable")
    elif record["status"] == "completed":
        issues.append("missing_raw_stream")
    if record["status"] == "completed" and (
        not final or final.get("done") is not True or record.get("http_status") != 200
        or not number(duration) or duration <= 0
    ):
        issues.append("incomplete_success_record")
    if final:
        for field in ("eval_count", "prompt_eval_count", "prompt_eval_cached_count", "done_reason"):
            if server.get(field) != final.get(field):
                issues.append(f"{field}_final_mismatch")
        for field in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"):
            ns = final.get(field)
            converted = ns / 1_000_000_000 if number(ns) and ns >= 0 else None
            if server.get("durations_ns", {}).get(field) != ns or seconds.get(field) != converted:
                issues.append(f"{field}_conversion_mismatch")
    return issues


def normalize(path, dataset, config, record, trial, plan):
    server = record.get("server", {})
    client = record.get("client", {})
    seconds = server.get("durations_seconds", {})
    kind = record.get("kind", "measurement")
    request_id = record.get("id") or Path(record["raw_stream"]).stem
    context = trial.get("requested_context", config["request"]["options"]["num_ctx"])
    level = record.get("level", context if trial and dataset.startswith("allocation_") else record.get("phase"))
    measured = kind in ("measurement", "calibration")
    loaded_idle, free_idle = gpu_memory(trial.get("loaded_idle", {})) if measured else (None, None)
    output = server.get("eval_count")
    input_tokens = server.get("prompt_eval_count")
    cached = server.get("prompt_eval_cached_count")
    uncached = input_tokens - cached if (
        number(input_tokens) and number(cached) and 0 <= cached <= input_tokens
    ) else None
    prefill, decode = seconds.get("prompt_eval_duration"), seconds.get("eval_duration")
    raw = record.get("raw_stream")
    issues = verify_record(path, config, record, trial, raw, client.get("end_to_end_seconds"),
                           seconds, plan.get(request_id))
    return {
        "dataset": dataset, "run_id": path.name, "request_id": request_id, "trial_id": trial.get("id"),
        "block": record.get("block", record.get("trial")), "level": level, "kind": kind,
        "phase": record.get("phase", kind), "status": record["status"], "error": record.get("error"),
        "raw_stream": raw, "request_started_at": client.get("request_started_at"),
        "requested_context": context,
        "observed_context_before": lifecycle_state(record, "before").get("context"),
        "observed_context_after": lifecycle_state(record, "after").get("context"),
        "placement_before": lifecycle_state(record, "before").get("processor"),
        "placement_after": lifecycle_state(record, "after").get("processor"),
        "target_input_tokens": record.get("target_input_tokens"), "input_tokens": input_tokens,
        "cached_tokens": cached, "uncached_tokens": uncached, "output_tokens": output,
        "output_cap": record.get("output_token_cap", config["request"]["options"]["num_predict"]),
        "done_reason": server.get("done_reason"), "cache_contaminated": record.get("cache_contaminated"),
        "early_output_stop": record.get("early_output_stop"),
        "suspected_input_truncation": record.get("suspected_input_truncation"),
        "ttfc_seconds": client.get("ttfc_seconds"), "end_to_end_seconds": client.get("end_to_end_seconds"),
        "total_seconds": seconds.get("total_duration"), "load_seconds": seconds.get("load_duration"),
        "prefill_seconds": prefill, "decode_seconds": decode,
        "decode_tokens_per_second": output / decode if number(output) and number(decode) and decode > 0 else None,
        "uncached_prefill_tokens_per_second": uncached / prefill if (
            uncached is not None and number(prefill) and prefill > 0
        ) else None,
        "unloaded_vram_mib": gpu_memory(trial.get("unloaded_baseline", {}))[0] if measured else None,
        "loaded_idle_vram_mib": loaded_idle, "loaded_idle_free_vram_mib": free_idle,
        "incremental_vram_mib": trial.get("incremental_vram_mib") if measured else None,
        "request_vram_delta_mib": record.get("device_vram_delta_mib"),
        "sampled_peak_vram_mib": record.get("sampled_peak_vram_mib"),
        "prepare_status": trial.get("prepare", {}).get("status"),
        "cleanup_status": trial.get("cleanup", {}).get("status"),
        "integrity_issues": issues,
    }


def integrate_energy(row, samples):
    start = row.get("request_started_at")
    duration = row.get("end_to_end_seconds")
    output = row.get("output_tokens")
    result = {
        "run_id": row["run_id"], "request_id": row["request_id"], "kind": row["kind"],
        "sample_class": row["sample_class"], "output_tokens": output, "client_duration_seconds": duration,
        "source_samples": len(samples), "sample_count": 0, "missing_power_samples": 0,
        "first_power_sample_at": None, "last_power_sample_at": None,
        "covered_seconds": None, "coverage_fraction": None, "energy_j": None,
        "energy_j_per_output_token": None, "coverage_status": "missing_request_window",
    }
    if not start or not number(duration) or duration <= 0:
        return result
    start = datetime.fromisoformat(start)
    end = start + timedelta(seconds=duration)
    points = []
    for sample in samples:
        when = datetime.fromisoformat(sample["observed_at"])
        if start <= when <= end:
            devices = sample["value"] or []
            power = devices[0].get("power_w") if len(devices) == 1 else None
            points.append((when, power if number(power) and power >= 0 else None))
    points.sort(key=lambda item: item[0])
    result["sample_count"] = sum(power is not None for _, power in points)
    result["missing_power_samples"] = len(points) - result["sample_count"]
    timed = [when for when, power in points if power is not None]
    if timed:
        result["first_power_sample_at"] = timed[0].isoformat()
        result["last_power_sample_at"] = timed[-1].isoformat()
    energy = covered = 0.0
    for (left, p), (right, q) in zip(points, points[1:]):
        interval = (right - left).total_seconds()
        if p is not None and q is not None and interval > 0:
            energy += interval * (p + q) / 2
            covered += interval
    result["covered_seconds"] = covered
    result["coverage_fraction"] = covered / duration
    result["coverage_status"] = "insufficient_power_samples" if samples else "missing_telemetry"
    if covered > 0:
        result["coverage_status"] = "complete" if math.isclose(covered, duration, abs_tol=1e-6) else "partial"
        result["energy_j"] = energy
        if number(output) and output > 0:
            result["energy_j_per_output_token"] = energy / output
    return result


def bytes_to_gb(value):
    return value / 10**9


def bytes_to_gib(value):
    return value / 2**30


def hardware_comparison(rows):
    weights = 5_629_109_120
    bandwidth = 28 * 128 / 8
    proxy = bandwidth * 10**9 / weights
    observed = [row["decode_tokens_per_second"] for row in rows]
    return {
        "gpu_specification": "GeForce RTX 5060 Ti 16GB GDDR7", "memory_transfer_gbps": 28,
        "memory_bus_bits": 128, "nominal_graphics_power_w": 180,
        "theoretical_bandwidth_gb_per_second": bandwidth, "primary_gguf_bytes": weights,
        "primary_gguf_gb": bytes_to_gb(weights), "primary_gguf_gib": bytes_to_gib(weights),
        "projector_included": False, "weight_streaming_proxy_tokens_per_second": proxy,
        "decode_source_run_id": SOURCES["output_formal"][0],
        "measured_decode_tokens_per_second": stats(observed),
        "median_decode_to_proxy_ratio": statistics.median(observed) / proxy,
        "specification_source": MSI, "roofline_source": NSIGHT, "weight_source": WEIGHT_SOURCE,
        "interpretation": "Illustrative decimal bandwidth divided by GGUF bytes per token; "
                          "no DRAM traffic or operation counts were measured.",
    }


def flat_plan(path):
    if not path.exists():
        return {}
    plan = read_json(path)
    entries = [record for entry in plan for record in entry.get("requests", [entry])]
    return {entry["id"]: entry for entry in entries}


def residual(row):
    actual = row["prefill_seconds"]
    count = row["input_tokens"]
    predicted = BASELINE["intercept_seconds"] + BASELINE["slope_seconds_per_token"] * count if number(count) else None
    difference = actual - predicted if number(actual) and predicted is not None else None
    return {
        **{key: row[key] for key in ("dataset", "run_id", "request_id", "block", "level", "status",
                                    "sample_class", "cache_contaminated", "input_tokens", "requested_context")},
        "baseline_context": BASELINE["configured_context"],
        "extrapolation_above_range": count > BASELINE["maximum_input_tokens"] if number(count) else None,
        "actual_prefill_seconds": actual, "predicted_prefill_seconds": predicted,
        "signed_residual_seconds": difference,
        "absolute_error_seconds": abs(difference) if difference is not None else None,
        "relative_signed_deviation_vs_prediction": difference / predicted if difference is not None and predicted > 0 else None,
        "relative_absolute_error_vs_observed": abs(difference) / actual if difference is not None and actual > 0 else None,
    }


def memory_observation(rows, dataset, run_id, request_id, phase, observation, snapshot):
    probe = snapshot.get("host_memory", {})
    values = probe.get("value") or {}
    rows.append({
        "dataset": dataset, "run_id": run_id, "request_id": request_id, "phase": phase,
        "observation": observation, "timestamp": probe.get("observed_at") or snapshot.get("captured_at"),
        "total_ram_mib": values.get("total_ram_mib"), "available_ram_mib": values.get("available_ram_mib"),
        "total_swap_mib": values.get("total_swap_mib"), "free_swap_mib": values.get("free_swap_mib"),
        "error": probe.get("error"),
    })


def collect_run(dataset, source, memory_rows):
    run_id, experiment, mode, expected_rows, expected_successful = source
    path = RESULTS / run_id
    config = read_json(path / "config.json")
    report = read_json(path / "results.json")
    plan = flat_plan(path / "request-plan.json")
    run_issues = []
    if (
        config.get("experiment") != experiment or config.get("mode") != mode
        or report.get("experiment", experiment) != experiment or report.get("mode", mode) != mode
        or config.get("endpoint") != "http://127.0.0.1:11434/api/generate"
        or config.get("concurrent_requests", 1) != 1
        or config.get("expected_model_digest", DIGEST) != DIGEST
        or (mode == "diagnostic" and report.get("diagnostic_environment", {}).get("classification")
            != "supplemental_diagnostic")
    ):
        run_issues.append("experiment_identity_or_configuration_mismatch")
    expected_context = 32768 if dataset.startswith("utilization_") else 4096
    if config.get("request", {}).get("options", {}).get("num_ctx") != expected_context:
        run_issues.append("unexpected_base_context")
    if experiment in EXPECTED_LEVELS and set(config.get("levels", [])) != EXPECTED_LEVELS[experiment]:
        run_issues.append("unexpected_configured_levels")
    expected_status = "failed" if dataset == "utilization_formal" else "completed"
    if report["status"] != expected_status:
        run_issues.append("unexpected_run_status")
    trials = report.get("trials") or [{"requests": report["requests"]}]
    rows = []
    for trial in trials:
        for record in trial["requests"]:
            row = normalize(path, dataset, config, record, trial, plan)
            rows.append(row)
            if dataset in ("utilization_formal", "utilization_diagnostic"):
                for edge in ("before", "after"):
                    if edge in record:
                        memory_observation(memory_rows, dataset, run_id, row["request_id"],
                                           row["phase"], edge, record[edge])
        if dataset in ("utilization_formal", "utilization_diagnostic"):
            for label in ("unloaded_baseline", "loaded_idle_before_warmup", "loaded_idle"):
                if label in trial:
                    memory_observation(memory_rows, dataset, run_id, None, "lifecycle", label, trial[label])
            for label in ("prepare", "cleanup"):
                operation = trial.get(label, {})
                for stage in ("initial_snapshot", "immediate_post_stop_snapshot", "final_snapshot"):
                    if stage in operation:
                        memory_observation(memory_rows, dataset, run_id, None, label, stage, operation[stage])
    successful = [row for row in rows if row["kind"] in ("measurement", "calibration")
                  and row["status"] == "completed"]
    if len(rows) != expected_rows or len(successful) != expected_successful:
        run_issues.append("unexpected_request_count")
    if experiment in EXPECTED_LEVELS:
        expected_per_level = expected_successful // len(EXPECTED_LEVELS[experiment])
        if Counter(row["level"] for row in successful) != {
            level: expected_per_level for level in EXPECTED_LEVELS[experiment]
        }:
            run_issues.append("unexpected_successful_requests_per_level")
    ids = {row["request_id"] for row in rows}
    if len(ids) != len(rows):
        run_issues.append("duplicate_request_ids")
    if plan and (ids - plan.keys() or (report["status"] == "completed" and plan.keys() != ids)):
        run_issues.append("request_plan_membership_mismatch")
    telemetry_path = path / "gpu-telemetry.jsonl"
    telemetry = read_jsonl(telemetry_path) if telemetry_path.exists() else []
    if {sample["request_id"] for sample in telemetry} - ids:
        run_issues.append("unmatched_telemetry_request")
    blocks = defaultdict(list)
    if dataset == "utilization_formal":
        for row in successful:
            if not row["integrity_issues"] and not row["cache_contaminated"]:
                blocks[row["block"]].append(row["level"])
    balanced = {block for block, levels in blocks.items() if len(levels) == 6 and set(levels) == LONG_LEVELS}
    if dataset == "utilization_formal" and balanced != {1, 2}:
        run_issues.append("unexpected_balanced_blocks")
    for row in rows:
        row["integrity_issues"].extend(run_issues)
        row["sample_class"] = sample_class(row, balanced)
        row["is_reviewed_anomaly"] = (run_id, row["request_id"]) == ANOMALY
    audit = {
        "dataset": dataset, "run_id": run_id, "experiment": experiment, "mode": mode,
        "source_directory": f"benchmarks/results/{run_id}/", "status": report["status"],
        "stop_reason": report.get("stop_reason") or report.get("error"),
        "environment": report.get("environment"), "diagnostic_environment": report.get("diagnostic_environment"),
        "request_count": len(rows), "expected_request_count": expected_rows,
        "expected_successful_measurement_count": expected_successful,
        "sample_classes": dict(Counter(row["sample_class"] for row in rows)),
        "run_issues": run_issues, "balanced_blocks": sorted(balanced),
        "requests_with_integrity_issues": [row["request_id"] for row in rows if row["integrity_issues"]],
        "missing_values": {metric: sum(row[metric] is None for row in rows) for metric in METRICS},
        "telemetry_samples": len(telemetry),
        "lifecycle": [{key: trial.get(key) for key in ("id", "status", "error")} | {
            "prepare_status": trial.get("prepare", {}).get("status"),
            "cleanup_status": trial.get("cleanup", {}).get("status"),
            "cleanup_error": trial.get("cleanup", {}).get("error"),
        } for trial in trials if "id" in trial],
    }
    return rows, telemetry, audit


def group_statistics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["kind"], row["level"], row["sample_class"]].append(row)
    return [
        {"dataset": dataset, "kind": kind, "level": level, "sample_class": classification,
         "request_count": len(group), "metric": metric, **stats([row[metric] for row in group])}
        for (dataset, kind, level, classification), group in groups.items() for metric in METRICS
    ]


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({
            key: json.dumps(value) if isinstance(value, (list, dict)) else value
            for key, value in row.items()
        } for row in rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(output):
    output = output.resolve()
    if any(output.is_relative_to(source) for source in (RESULTS, ROOT / "docs/environment")):
        raise ValueError("The analysis directory must be outside source artifact directories")
    rows, audit, energy, telemetry_rows, memory_rows = [], [], [], [], []
    for dataset, source in SOURCES.items():
        group, telemetry, run_audit = collect_run(dataset, source, memory_rows)
        rows.extend(group)
        audit.append(run_audit)
        samples = defaultdict(list)
        for sample in telemetry:
            samples[sample["request_id"]].append(sample)
            shared = {key: value for key, value in sample.items() if key != "value"}
            for device in sample["value"] or [{}]:
                telemetry_rows.append({"dataset": dataset, "run_id": source[0], **shared, **device})
        energy.extend(integrate_energy(row, samples[row["request_id"]]) for row in group)
    primary = defaultdict(list)
    for row in rows:
        if row["sample_class"] == "primary":
            primary[row["dataset"]].append(row)
    fits = {}
    for name, dataset, x, y in (
        ("prefill", "input_formal", "input_tokens", "prefill_seconds"),
        ("decode", "output_formal", "output_tokens", "decode_seconds"),
        ("incremental_vram", "allocation_formal", "requested_context", "incremental_vram_mib"),
    ):
        group = primary[dataset]
        expected = SOURCES[dataset][-1]
        if len(group) != expected or any(not number(row[x]) or not number(row[y]) for row in group):
            fits[name] = {"error": "Exact formal source failed eligibility or metric checks",
                          "expected_count": expected, "eligible_count": len(group),
                          "source_run_ids": [SOURCES[dataset][0]]}
        else:
            fits[name] = regression(group, x, y)
    comparisons = [residual(row) for row in rows if row["dataset"].startswith("utilization_")
                   and row["kind"] in ("measurement", "calibration")]
    anomalies = [row for row in rows if row["is_reviewed_anomaly"]]
    anomaly_telemetry = [sample for sample in telemetry_rows
                         if (sample["run_id"], sample["request_id"]) == ANOMALY]
    eligible_output = [row for row in primary["output_formal"] if number(row["decode_tokens_per_second"])]
    integrity_failed = any(run["run_issues"] or run["requests_with_integrity_issues"] for run in audit)
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "requests": rows, "group-statistics": group_statistics(rows),
        "prefill-residuals": comparisons, "host-memory": memory_rows, "gpu-telemetry": telemetry_rows,
        "request-energy": energy, "anomalous-16k-telemetry": anomaly_telemetry,
    }
    for name in (*tables, "integrity", "models", "hardware", "anomalous-16k"):
        for suffix in (".csv", ".json"):
            if (output / (name + suffix)).is_symlink():
                raise ValueError("Analysis output files must not be symbolic links")
    for name, table in tables.items():
        write_csv(output / f"{name}.csv", table)
    write_json(output / "integrity.json", {"sources": audit})
    write_json(output / "models.json", {"fits": fits, "immutable_prefill_baseline": BASELINE})
    write_json(output / "hardware.json", hardware_comparison(eligible_output) if eligible_output else {
        "error": "No eligible formal decode throughput measurements",
    })
    write_json(output / "anomalous-16k.json", {
        "observations": anomalies, "telemetry_count": len(anomaly_telemetry),
        "interpretation": "Reviewed slow long-context pilot observation; cause undetermined.",
    })
    print(f"Wrote {len(rows)} request records from {len(audit)} runs to {output}")
    return int(integrity_failed or any("error" in fit for fit in fits.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        return run(args.output_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Offline analysis failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
