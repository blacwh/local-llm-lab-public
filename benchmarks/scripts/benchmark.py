"""Run a sequential Ollama benchmark with model lifecycle checks."""

import argparse
import bisect
import csv
import http.client
import json
import math
import os
import platform
import random
import re
import shlex
import statistics
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

HOST = "127.0.0.1"
PORT = 11434
OLLAMA_ADDRESS = f"{HOST}:{PORT}"
GENERATE_PATH = "/api/generate"
RESULTS = Path(__file__).resolve().parents[1] / "results"
PHASES = ("cold_model_unloaded", "warm_model_loaded_potentially_cached")
CONTROLLED_EXPERIMENT = "controlled cold warm fresh and cached"
CONTROLLED_PHASES = ("cold_fresh", "warm_fresh", "warm_cached")
CONTROLLED_TRIALS = 5
INPUT_SCALING = "input length scaling"
OUTPUT_SCALING = "output length scaling"
CONTEXT_SCALING = "context allocation scaling"
CONTEXT_LEVELS = (2048, 4096, 8192, 16384, 32768)
LONG_UTILIZATION = "long context utilization"
UTILIZATION_LEVELS = (512, 2048, 4096, 8192, 16384, 24576)
UTILIZATION_DIAGNOSTIC = {
    "experiment": "Chapter 02.4 Experiment C",
    "classification": "supplemental_diagnostic",
    "comparison_run": "benchmarks/results/20261226T152837+0900-mmy_ewl5/results.json",
    "previous_environment": {"id": "A", "configured_wsl_memory_gb": 16, "configured_wsl_swap_gb": 4},
    "current_environment": {"id": "B", "configured_wsl_memory_gb": 20, "configured_wsl_swap_gb": 4},
    "configuration_source": "operator_report",
    "wsl_restarted": True,
}
PREFILL_BASELINE = {
    "intercept_seconds": 0.07465285,
    "seconds_per_input_token": 0.00032124029,
    "configured_context": 4096,
    "maximum_observed_input_tokens": 3271,
    "source": "benchmarks/results/20261226T142021+0900-7dx19130/results.json",
}
CONTEXT_GUARD_FIELDS = (
    "minimum_unloaded_free_vram_mib", "minimum_loaded_free_vram_mib",
    "minimum_available_ram_mib",
)
TELEMETRY_FIELDS = {
    "index": "index", "memory.used": "used_vram_mib", "memory.total": "total_vram_mib",
    "utilization.gpu": "gpu_utilization_percent",
    "utilization.memory": "memory_utilization_percent",
    "temperature.gpu": "temperature_c", "power.draw": "power_w",
    "clocks.gr": "graphics_clock_mhz", "clocks.mem": "memory_clock_mhz",
}
SCALING_LEVELS = {
    INPUT_SCALING: (128, 512, 1024, 2048, 3072),
    OUTPUT_SCALING: (32, 64, 128, 256, 512),
}
VRAM_DEFAULTS = {
    "interval_seconds": 0.5,
    "timeout_seconds": 10,
    "stable_samples": 3,
    "tolerance_mib": 64,
    "minimum_release_mib": 256,
}
DURATION_FIELDS = (
    "total_duration", "load_duration", "prompt_eval_duration", "eval_duration"
)
GPU_QUERY = (
    "nvidia-smi", "--query-gpu=index,name,driver_version,memory.used,memory.total",
    "--format=csv,noheader,nounits",
)


class BenchmarkError(Exception):
    """An expected failure with a message safe to save in the run record."""


def timestamp():
    return datetime.now().astimezone().isoformat()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_config(path):
    try:
        config = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise BenchmarkError(f"Could not read configuration ({type(error).__name__})") from error
    if not isinstance(config, dict):
        raise BenchmarkError("Expected a configuration object")
    experiment = config.get("experiment")
    controlled = experiment == CONTROLLED_EXPERIMENT
    scaling = experiment in (INPUT_SCALING, OUTPUT_SCALING)
    utilization = experiment == LONG_UTILIZATION
    context = experiment == CONTEXT_SCALING or utilization
    fixed = controlled or scaling or context
    fields = {"experiment", "request_timeout_seconds", "request"}
    if controlled:
        fields.update({"trial_count", "concurrent_requests", "prompts"})
        if "vram_stabilization" in config:
            fields.add("vram_stabilization")
    if scaling:
        fields.update({
            "concurrent_requests", "cache_contamination_threshold", "order_seed",
            "prompt_seed", "records_by_target", "levels",
        })
    if context:
        fields.update({
            "concurrent_requests", "cache_contamination_threshold", "prompt_seed",
            "records_by_target", "levels", "expected_model_digest", "resource_guards",
            "telemetry_interval_seconds", "vram_stabilization",
        })
    if utilization:
        fields.update({"order_seed", "minimum_context_headroom_tokens"})
    if set(config) != fields:
        raise BenchmarkError("Unexpected or missing configuration fields")
    request = config["request"]
    timeout = config["request_timeout_seconds"]
    request_fields = {"model", "stream", "think", "keep_alive", "options"}
    if not fixed:
        request_fields.add("prompt")
    if (
        (not fixed and experiment != "cold versus warm potentially cached")
        or type(timeout) is not int or timeout <= 0
        or not isinstance(request, dict)
        or set(request) != request_fields
    ):
        raise BenchmarkError("Invalid benchmark configuration")
    options = request["options"]
    if (
        not isinstance(request["model"], str)
        or not re.fullmatch(r"[a-zA-Z0-9_.-]+:[a-zA-Z0-9_.-]+", request["model"])
        or (not fixed and (
            not isinstance(request["prompt"], str) or not request["prompt"].strip()
        ))
        or request["stream"] is not True or type(request["think"]) is not bool
        or not isinstance(request["keep_alive"], str)
        or not re.fullmatch(r"[1-9][0-9]*[smh]", request["keep_alive"])
        or not isinstance(options, dict)
        or set(options) != {"num_ctx", "num_predict", "temperature", "seed"}
        or type(options["num_ctx"]) is not int or options["num_ctx"] <= 0
        or type(options["num_predict"]) is not int or options["num_predict"] <= 0
        or type(options["seed"]) is not int
        or type(options["temperature"]) not in (int, float)
        or not 0 <= options["temperature"] < float("inf")
    ):
        raise BenchmarkError("Invalid generation settings")
    if fixed:
        context_capacity = 32768 if utilization else 4096
        if (
            type(config["concurrent_requests"]) is not int or config["concurrent_requests"] != 1
            or request["model"] != "qwen3.5:9b" or request["think"]
            or request["keep_alive"] != "5m"
            or options != {"num_ctx": context_capacity, "num_predict": 128, "temperature": 0, "seed": 42}
        ):
            raise BenchmarkError("Invalid fixed experiment settings")
    if controlled:
        prompts = config["prompts"]
        if (
            type(config["trial_count"]) is not int or config["trial_count"] != CONTROLLED_TRIALS
            or not isinstance(prompts, dict) or set(prompts) != {"A", "B"}
            or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts.values())
            or prompts["A"] == prompts["B"]
        ):
            raise BenchmarkError("Invalid controlled lifecycle settings")
        vram_settings(config.get("vram_stabilization", {}))
    if scaling:
        validate_scaling_config(config)
    if context:
        validate_context_config(config)
    return config


def vram_settings(overrides):
    if not isinstance(overrides, dict) or overrides.keys() - VRAM_DEFAULTS.keys():
        raise BenchmarkError("Invalid VRAM stabilization fields")
    settings = {**VRAM_DEFAULTS, **overrides}
    interval = settings["interval_seconds"]
    timeout = settings["timeout_seconds"]
    count = settings["stable_samples"]
    tolerance = settings["tolerance_mib"]
    release = settings["minimum_release_mib"]
    if (
        type(interval) not in (int, float) or not 0 < interval <= 5
        or type(timeout) not in (int, float) or not 0 < timeout <= 60
        or type(count) is not int or count < 3 or (count - 1) * interval >= timeout
        or type(tolerance) is not int or tolerance < 0
        or type(release) is not int or release <= tolerance
    ):
        raise BenchmarkError("Invalid VRAM stabilization settings")
    return settings


def nonnegative_integer(value):
    return type(value) is int and value >= 0


def server_metrics(final):
    stats = final or {}
    durations = {
        field: stats.get(field) for field in DURATION_FIELDS
    }
    seconds = {
        field: value / 1_000_000_000 if nonnegative_integer(value) else None
        for field, value in durations.items()
    }
    prompt = stats.get("prompt_eval_count")
    cached = stats.get("prompt_eval_cached_count")
    output = stats.get("eval_count")
    uncached = None
    if nonnegative_integer(prompt) and nonnegative_integer(cached) and cached <= prompt:
        uncached = prompt - cached
    decode_seconds = seconds["eval_duration"]
    prefill_seconds = seconds["prompt_eval_duration"]
    return {
        "final_response": final,
        "durations_ns": durations,
        "durations_seconds": seconds,
        "eval_count": output,
        "done_reason": stats.get("done_reason"),
        "prompt_eval_count": prompt,
        "prompt_eval_cached_count": cached,
        "uncached_prompt_tokens": uncached,
        "decode_tokens_per_second": (
            output / decode_seconds if nonnegative_integer(output) and decode_seconds else None
        ),
        "uncached_prefill_tokens_per_second": (
            uncached / prefill_seconds if uncached is not None and prefill_seconds else None
        ),
    }


def decode_record(line):
    def reject_constant(_):
        raise ValueError("Nonstandard JSON constant")

    record = json.loads(line.decode("utf-8"), parse_constant=reject_constant)
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object")
    return record


def thinking_rejected(message):
    return isinstance(message, str) and bool(re.search(r"\bthink(?:ing)?\b", message, re.I)) and bool(
        re.search(r"unsupported|not support|cannot (?:disable|be disabled)|invalid", message, re.I)
    )


def split_thinking(chunks, arrivals):
    """Separate inline thinking tags, even if a tag spans streamed chunks."""
    text = "".join(chunks)
    ends = []
    for chunk in chunks:
        ends.append((ends[-1] if ends else 0) + len(chunk))
    markers = list(re.finditer(r"</?think>", text, re.I))
    hidden = bool(markers and markers[0].group().startswith("</"))
    visible, reasoning = [], []
    first = None
    start = 0
    for marker in [*markers, None]:
        end = marker.start() if marker else len(text)
        part = text[start:end]
        if hidden:
            reasoning.append(part)
        else:
            visible.append(part)
            content = re.search(r"\S", part)
            if first is None and content:
                first = arrivals[bisect.bisect_right(ends, start + content.start())]
        if marker:
            hidden = not marker.group().startswith("</")
            start = marker.end()
    return "".join(visible), "".join(reasoning), first, bool(markers)


def measure(request, timeout, raw, *, capture_thinking=False):
    """Keep every consumed body line, including a malformed line, before parsing."""
    payload = json.dumps(request).encode("utf-8")
    connection = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    first = complete = final = http_status = error = None
    chunks = []
    arrivals, thinking = [], []
    rejected_thinking = False
    started_at = timestamp()
    start = time.perf_counter()
    try:
        connection.request("POST", GENERATE_PATH, payload, {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            http_status = response.status
            if http_status != 200:
                if capture_thinking and request.get("think") is False and http_status in (400, 422):
                    try:
                        rejected_thinking = thinking_rejected(decode_record(response.read(4096)).get("error"))
                    except ValueError:
                        pass
                raise BenchmarkError(f"Ollama generate returned HTTP {http_status}")
            for line_number, line in enumerate(response, 1):
                arrived = time.perf_counter()
                raw.write(line)
                if not line.strip():
                    continue
                try:
                    record = decode_record(line)
                except ValueError as exc:
                    raise BenchmarkError(f"Invalid NDJSON at line {line_number}") from exc
                if "error" in record:
                    if capture_thinking and request.get("think") is False:
                        rejected_thinking = thinking_rejected(record["error"])
                    raise BenchmarkError(f"Ollama stream reported an error at line {line_number}")
                if capture_thinking:
                    thought = record.get("thinking", "")
                    if not isinstance(thought, str):
                        raise BenchmarkError(f"Invalid thinking text at line {line_number}")
                    thinking.append(thought)
                content = record.get("response", "")
                if not isinstance(content, str):
                    raise BenchmarkError(f"Invalid response text at line {line_number}")
                if content:
                    chunks.append(content)
                    if capture_thinking:
                        arrivals.append(arrived)
                    if first is None:
                        first = arrived
                if record.get("done") is True:
                    final, complete = record, arrived
                    break
            if final is None:
                raise BenchmarkError("Incomplete stream: missing done=true")
    except BenchmarkError as exc:
        error = str(exc)
    except http.client.IncompleteRead as exc:
        raw.write(exc.partial)
        error = "Incomplete HTTP response body"
    except (OSError, http.client.HTTPException) as exc:
        error = f"Generate transport failed ({type(exc).__name__})"
    except KeyboardInterrupt:
        error = "Interrupted by operator"
    finally:
        connection.close()
    visible = "".join(chunks)
    thinking_result = {}
    if capture_thinking:
        visible, inline, first, tagged = split_thinking(chunks, arrivals)
        thinking_result = {
            "thinking_text": "".join(thinking), "inline_thinking_text": inline,
            "thinking_observed": any(thinking) or tagged,
        }
    return {
        "status": "interrupted" if error == "Interrupted by operator" else (
            "failed" if error else "completed"
        ),
        "error": error,
        "http_status": http_status,
        **({"think_option_rejected": rejected_thinking} if capture_thinking else {}),
        "client": {
            "request_started_at": started_at,
            "request_start_monotonic_seconds": start,
            "first_content_monotonic_seconds": first,
            "stream_complete_monotonic_seconds": complete,
            "ttfc_seconds": first - start if first is not None else None,
            "end_to_end_seconds": complete - start if complete is not None else None,
            "response_text": visible,
            **thinking_result,
        },
        "server": server_metrics(final),
    }


def metadata_api(path, payload=None):
    connection = http.client.HTTPConnection(HOST, PORT, timeout=5)
    try:
        if payload is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, json.dumps(payload).encode("utf-8"),
                               {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise BenchmarkError(f"{path} returned HTTP {response.status}")
            return decode_record(response.read())
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise BenchmarkError(f"{path} failed ({type(exc).__name__})") from exc
    finally:
        connection.close()


def command_output(args, *, env=None, timeout=5):
    try:
        result = subprocess.run(
            args, env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BenchmarkError(f"{args[0]} failed ({type(exc).__name__})") from exc
    if result.returncode:
        raise BenchmarkError(f"{' '.join(args)} exited with code {result.returncode}")
    return result.stdout


def loaded_models():
    # Match the same explicit loopback server as the generation client.
    output = command_output(
        ("ollama", "ps"), env={**os.environ, "OLLAMA_HOST": OLLAMA_ADDRESS}
    )
    rows = [re.split(r"\t+| {2,}", line.strip()) for line in output.splitlines() if line.strip()]
    if not rows or rows[0][:2] != ["NAME", "ID"]:
        raise BenchmarkError("Unrecognized ollama ps header")
    header, *entries = rows
    if any(len(entry) != len(header) for entry in entries):
        raise BenchmarkError("Unrecognized ollama ps row")
    return [dict(zip(header, entry)) for entry in entries]


def gpu_snapshot(timeout=5):
    devices = []
    for row in csv.reader(command_output(GPU_QUERY, timeout=timeout).splitlines(), skipinitialspace=True):
        if len(row) != 5:
            raise BenchmarkError("Unrecognized nvidia-smi CSV row")
        index, name, driver, used, total = (value.strip() for value in row)
        devices.append({
            "index": int(index) if index.isdecimal() else None,
            "name": name,
            "driver_version": driver,
            "used_vram_mib": int(used) if used.isdecimal() else None,
            "total_vram_mib": int(total) if total.isdecimal() else None,
            "unavailable_vram_fields": {
                key: value for key, value in (("used", used), ("total", total))
                if not value.isdecimal()
            },
        })
    if not devices:
        raise BenchmarkError("nvidia-smi reported no devices")
    return devices


def installed_model(model):
    entries = metadata_api("/api/tags").get("models")
    if not isinstance(entries, list):
        raise BenchmarkError("/api/tags did not return a model list")
    for entry in entries:
        if isinstance(entry, dict) and model in (entry.get("name"), entry.get("model")):
            details = entry.get("details")
            if not isinstance(details, dict):
                details = {}
            return {
                "name": model,
                "digest": entry.get("digest"),
                "size_bytes": entry.get("size"),
                "details": {
                    field: details.get(field) for field in (
                        "format", "family", "parameter_size", "quantization_level"
                    )
                },
            }
    raise BenchmarkError("Requested tag absent from /api/tags")


def observe(probe, *args):
    observed_at = timestamp()
    try:
        return {"observed_at": observed_at, "value": probe(*args), "error": None}
    except BenchmarkError as exc:
        return {"observed_at": observed_at, "value": None, "error": str(exc)}


def ollama_version():
    version = metadata_api("/api/version").get("version")
    if not isinstance(version, str) or not version:
        raise BenchmarkError("/api/version did not return a version")
    return version


def snapshot(request, *, before):
    result = {"captured_at": timestamp(), "requested_context": request["options"]["num_ctx"]}
    # Put ollama ps closest to the inference boundary.
    if not before:
        ps = observe(loaded_models)
    result["ollama_version"] = observe(ollama_version)
    model = result["installed_model"] = observe(installed_model, request["model"])
    result["gpu_devices"] = observe(gpu_snapshot)
    if before:
        ps = observe(loaded_models)
    rows = ps.pop("value")
    ps["loaded_entry_count"] = len(rows) if rows is not None else None
    result["ollama_ps"] = ps
    result["loaded_model"] = None
    digest = (model["value"] or {}).get("digest")
    candidates = sorted(rows or [], key=lambda row: row["NAME"] != request["model"])
    for row in candidates:
        # The CLI reports an abbreviated digest. Match tags and known aliases.
        if row["NAME"] == request["model"] or (
            isinstance(digest, str) and row["ID"] and digest.removeprefix("sha256:").startswith(row["ID"])
        ):
            context = row.get("CONTEXT", "")
            result["loaded_model"] = {
                "name": row["NAME"],
                "id": row["ID"],
                "context": int(context) if context.isdecimal() else None,
                "processor": row.get("PROCESSOR"),
            }
            break
    return result


def environment():
    kernel = platform.release()
    try:
        distribution = platform.freedesktop_os_release().get("PRETTY_NAME")
    except OSError:
        distribution = None
    return {
        "system": platform.system(),
        "distribution": distribution,
        "kernel_release": kernel,
        "wsl_kernel_detected": "microsoft" in kernel.lower() if kernel else None,
        "python_version": platform.python_version(),
        "host_memory": observe(host_memory),
    }


def trial_schedule(trial_count):
    for trial in range(1, trial_count + 1):
        cold, warm = ("A", "B") if trial % 2 else ("B", "A")
        for phase, prompt_id in zip(CONTROLLED_PHASES, (cold, warm, warm)):
            yield trial, phase, prompt_id


def check_residency(before, phase, model, *, cold, controlled):
    ps = before["ollama_ps"]
    if ps["error"]:
        raise BenchmarkError(f"Cannot verify {phase}: {ps['error']}")
    loaded = before["loaded_model"]
    if cold:
        if loaded:
            name = loaded["name"]
            raise BenchmarkError(
                f"Cold-start precondition failed. Unload {name} manually when safe, then rerun:\n"
                f"OLLAMA_HOST={OLLAMA_ADDRESS} ollama stop {shlex.quote(name)}"
            )
        installed = (before.get("installed_model", {}).get("value") or {})
        digest = installed.get("digest")
        if controlled and ps["loaded_entry_count"] and not digest:
            raise BenchmarkError("Cannot rule out a loaded alias without the configured model digest")
    elif not loaded or (controlled and loaded["name"] != model):
        raise BenchmarkError("Warm precondition failed: configured model tag is no longer loaded")


def stop_baseline(model, operation):
    args = ["ollama", "stop", model]
    stop = operation["stop"] = {
        "command": args, "ollama_host": OLLAMA_ADDRESS, "started_at": timestamp()
    }
    try:
        command_output(args, env={**os.environ, "OLLAMA_HOST": OLLAMA_ADDRESS}, timeout=30)
    except (BenchmarkError, KeyboardInterrupt) as exc:
        stop["error"] = str(exc) or "Interrupted by operator"
        raise
    else:
        stop["error"] = None
    finally:
        stop["finished_at"] = timestamp()


def controlled_precondition(record, request, allow_model_unload, stabilization):
    model = request["model"]
    phase = record["phase"]
    cold = phase == "cold_fresh"
    before = record["before"] = snapshot(request, before=True)
    if cold:
        operation = record["lifecycle"] = {
            "action": "ensure_unloaded",
            "operator_opt_in": allow_model_unload,
            "configured_model": model,
            "initial_snapshot": before,
            "status": "checking",
        }
        loaded = before["loaded_model"]
        try:
            if not before["ollama_ps"]["error"] and loaded and allow_model_unload:
                if loaded["name"] != model:
                    raise BenchmarkError(
                        "A model with the baseline digest is loaded under a different tag. "
                        "Unload that tag manually when safe, then rerun."
                    )
                stop_baseline(model, operation)
                before = record["before"] = snapshot(request, before=True)
                operation["immediate_post_stop_snapshot"] = before
                check_residency(before, phase, model, cold=True, controlled=True)
                verification = operation["vram_baseline"] = {}
                wait_for_vram_release(operation["initial_snapshot"], stabilization, verification)
                before = record["before"] = snapshot(request, before=True)
                check_residency(before, phase, model, cold=True, controlled=True)
                confirm_vram_sample(before, operation["initial_snapshot"], stabilization, verification)
            else:
                check_residency(before, phase, model, cold=True, controlled=True)
                operation["vram_baseline"] = {"status": "no_unload_observed"}
        except BenchmarkError as exc:
            operation.update(status="failed", error=str(exc))
            raise
        except KeyboardInterrupt:
            operation.update(status="interrupted", error="Interrupted by operator")
            raise
        else:
            operation.update(status="verified_unloaded", error=None)
    else:
        check_residency(before, phase, model, cold=False, controlled=True)


def cache_observation(server):
    total = server.get("prompt_eval_count")
    cached = server.get("prompt_eval_cached_count")
    if total is None or cached is None:
        return {"status": "unavailable", "hit_ratio": None}
    if not nonnegative_integer(total) or not nonnegative_integer(cached) or cached > total:
        return {"status": "invalid_counts", "hit_ratio": None}
    return {
        "status": "reuse_observed" if cached else "no_reuse_observed",
        "hit_ratio": cached / total if total else None,
    }


def gpu_usage(observation):
    values = {}
    for device in observation.get("value") or []:
        index, used = device["index"], device["used_vram_mib"]
        if index is None or not nonnegative_integer(used) or index in values:
            return {}
        values[index] = used
    return values


def wait_for_vram_release(loaded_snapshot, settings, result, *, require_release=True):
    """Require a release and a stable window of complete per-device readings."""
    reference = gpu_usage(loaded_snapshot.get("gpu_devices", {}))
    start = time.monotonic()
    deadline = start + settings["timeout_seconds"]
    samples = []
    window = []
    reason = "timeout_without_stable_release" if require_release else "timeout_without_stable_readings"
    result.update(status="unverified", reason=reason, samples=samples, release_required=require_release)
    try:
        while (remaining := deadline - time.monotonic()) > 0:
            sample_start = time.monotonic()
            observation = observe(gpu_snapshot, min(5, remaining))
            elapsed = time.monotonic() - start
            current = gpu_usage(observation)
            release = (
                sum(reference.values()) - sum(current.values())
                if require_release and reference and current.keys() == reference.keys() else None
            )
            samples.append({
                "elapsed_seconds": elapsed, "gpu_devices": observation, "release_mib": release,
            })
            if require_release:
                acceptable = release is not None and release >= settings["minimum_release_mib"]
            else:
                acceptable = bool(current) and current.keys() == reference.keys()
            if acceptable:
                window.append(current)
                window = window[-settings["stable_samples"]:]
                if (
                    elapsed <= settings["timeout_seconds"]
                    and len(window) == settings["stable_samples"]
                    and all(
                        max(row[index] for row in window) - min(row[index] for row in window)
                        <= settings["tolerance_mib"] for index in current
                    )
                ):
                    result.update(status="verified", reason=None)
                    break
            else:
                window.clear()
            delay = min(deadline, sample_start + settings["interval_seconds"]) - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        if not reference:
            result["reason"] = "missing_loaded_reference" if require_release else "missing_unloaded_reference"
        elif require_release and samples and all(sample["release_mib"] is None for sample in samples):
            result["reason"] = "no_comparable_gpu_samples"
    except KeyboardInterrupt:
        result["reason"] = "interrupted"
        raise
    finally:
        result["duration_seconds"] = time.monotonic() - start


def device_vram_delta(before, after):
    first = gpu_usage(before.get("gpu_devices", {}))
    last = gpu_usage(after.get("gpu_devices", {}))
    if not first or first.keys() != last.keys():
        return None
    return sum(last[index] - used for index, used in first.items())


def confirm_vram_sample(final, initial, settings, verification):
    if verification["status"] != "verified":
        return
    stable = gpu_usage(verification["samples"][-1]["gpu_devices"])
    current = gpu_usage(final["gpu_devices"])
    release = device_vram_delta(final, initial)
    if (
        (verification["release_required"] and (
            release is None or release < settings["minimum_release_mib"]
        ))
        or stable.keys() != current.keys()
        or any(
            abs(current[index] - used) > settings["tolerance_mib"]
            for index, used in stable.items()
        )
    ):
        verification.update(status="unverified", reason="final_snapshot_changed")


def measurement_values(record):
    client = record.get("client", {})
    server = record.get("server", {})
    duration = server.get("durations_seconds", {})
    return {
        "ttfc_seconds": client.get("ttfc_seconds"),
        "end_to_end_seconds": client.get("end_to_end_seconds"),
        "load_seconds": duration.get("load_duration"),
        "prefill_seconds": duration.get("prompt_eval_duration"),
        "decode_seconds": duration.get("eval_duration"),
        "decode_tokens_per_second": server.get("decode_tokens_per_second"),
        "cache_hit_ratio": record.get("cache", {}).get("hit_ratio"),
        "device_vram_delta_mib": record.get("device_vram_delta_mib"),
        **{
            field: server.get(field) if nonnegative_integer(server.get(field)) else None
            for field in ("prompt_eval_count", "prompt_eval_cached_count",
                          "uncached_prompt_tokens", "eval_count")
        },
    }


def summarize_group(records, planned, *, extra_fields=()):
    successful = [record for record in records if record["status"] == "completed"]
    rows = [
        {**measurement_values(record), **{
            field: record.get("server", {}).get(field) for field in extra_fields
        }}
        for record in successful
    ]
    metrics = {}
    for field in (*measurement_values({}), *extra_fields):
        values = [row[field] for row in rows if row[field] is not None]
        count = len(values)
        metrics[field] = {
            "valid": count,
            "missing": len(successful) - count,
            "median": statistics.median(values) if count else None,
            "mean": statistics.mean(values) if count else None,
            "sample_stddev": statistics.stdev(values) if count >= 2 else None,
            "min": min(values) if count else None,
            "max": max(values) if count else None,
        }
    return {
        "planned": planned,
        "successful": len(successful),
        "failed": sum(record["status"] in ("failed", "interrupted") for record in records),
        "precondition_failed": sum(record["status"] == "precondition_failed" for record in records),
        "precondition_interrupted": sum(
            record["status"] == "precondition_interrupted" for record in records
        ),
        "artifact_failed": sum(record["status"] == "artifact_failed" for record in records),
        "not_reached": planned - len(records),
        "metrics": metrics,
    }


def phase_statistics(requests):
    return {
        phase: summarize_group(
            [record for record in requests if record["phase"] == phase], CONTROLLED_TRIALS
        )
        for phase in CONTROLLED_PHASES
    }


def measure_to_file(run_dir, stream_name, record, request, timeout):
    raw_path = run_dir / stream_name
    with raw_path.open("wb") as raw:
        record.update(raw_stream=raw_path.name, status="failed")
        record.update(measure(request, timeout, raw))


def run_benchmark(run_dir, config_path, *, allow_model_unload=False, mode=None,
                  max_context=None, levels=None):
    report = {
        "started_at": timestamp(),
        "status": "failed",
        "error": None,
        "environment": environment(),
        "requests": [],
    }
    cleanup = None
    try:
        config = load_config(config_path)
        if mode == "diagnostic" and config["experiment"] != LONG_UTILIZATION:
            raise BenchmarkError("Diagnostic mode requires the long context utilization configuration")
        if config["experiment"] == CONTEXT_SCALING:
            selected = select_context_levels(config, mode or "pilot", max_context, levels)
        elif config["experiment"] == LONG_UTILIZATION:
            if max_context is not None:
                raise BenchmarkError("Long context utilization has fixed context capacity 32768")
            selected = select_utilization_levels(config, mode or "pilot", levels)
        elif max_context is not None or levels is not None:
            raise BenchmarkError("--max-context and --levels apply to context scaling")
    except BenchmarkError as exc:
        report.update(error=str(exc), finished_at=timestamp())
        write_json(run_dir / "results.json", report)
        write_summary(run_dir / "summary.txt", report, cleanup)
        return report
    if config["experiment"] in SCALING_LEVELS:
        return run_scaling(run_dir, config, mode or "pilot")
    if config["experiment"] == CONTEXT_SCALING:
        config["max_context"] = max_context if max_context is not None else CONTEXT_LEVELS[-1]
        return run_context_scaling(run_dir, config, mode or "pilot", selected, allow_model_unload)
    if config["experiment"] == LONG_UTILIZATION:
        return run_context_scaling(run_dir, config, mode or "pilot", selected, allow_model_unload)
    controlled = config["experiment"] == CONTROLLED_EXPERIMENT
    try:
        if mode is not None:
            raise BenchmarkError("--mode applies to the scaling configurations")
        config.update({
            "endpoint": f"http://{OLLAMA_ADDRESS}{GENERATE_PATH}",
            "sequence": list(CONTROLLED_PHASES if controlled else PHASES),
            "warm_up_requests": 0,
        })
        if controlled:
            config["allow_model_unload"] = allow_model_unload
            stabilization = config["vram_stabilization"] = vram_settings(
                config.get("vram_stabilization", {})
            )
            schedule = trial_schedule(config["trial_count"])
        else:
            schedule = ((None, phase, None) for phase in PHASES)
        write_json(run_dir / "config.json", config)
        model = config["request"]["model"]
        cleanup = (
            "If you are finished using the model and no other client needs it, unload it manually:\n"
            f"OLLAMA_HOST={OLLAMA_ADDRESS} ollama stop {model}"
        )
        for index, (trial, phase, prompt_id) in enumerate(schedule, 1):
            record = {"phase": phase, "status": "checking_precondition"}
            report["requests"].append(record)
            request = config["request"]
            if controlled:
                request = {**request, "prompt": config["prompts"][prompt_id]}
                record.update(trial=trial, prompt_id=prompt_id, request=request)
                controlled_precondition(record, request, allow_model_unload, stabilization)
            else:
                before = record["before"] = snapshot(request, before=True)
                check_residency(before, phase, model, cold=index == 1, controlled=False)

            measure_to_file(run_dir, f"{index:02d}-stream.ndjson", record, request,
                            config["request_timeout_seconds"])
            if controlled:
                cache = record["cache"] = cache_observation(record.get("server", {}))
                cache["matches_phase_expectation"] = (
                    (cache["status"] == "reuse_observed") == (phase == "warm_cached")
                    if phase != "warm_fresh" and cache["hit_ratio"] is not None else None
                )
                if phase == "warm_cached":
                    fresh_ratio = report["requests"][-2]["cache"]["hit_ratio"]
                    ratio = cache["hit_ratio"]
                    cache["hit_ratio_change_from_warm_fresh"] = (
                        ratio - fresh_ratio if ratio is not None and fresh_ratio is not None else None
                    )
            record["after"] = snapshot(request, before=False)
            if controlled:
                baseline = record.get("lifecycle", {}).get("vram_baseline", {})
                record["device_vram_delta_mib"] = (
                    None if baseline.get("status") == "unverified"
                    else device_vram_delta(record["before"], record["after"])
                )
            if record["status"] == "interrupted":
                raise KeyboardInterrupt
            if record["error"]:
                raise BenchmarkError(record["error"])
        report["status"] = "completed"
    except BenchmarkError as exc:
        report["error"] = str(exc)
        if controlled and report["requests"] and report["requests"][-1]["status"] == "checking_precondition":
            report["requests"][-1].update(status="precondition_failed", error=report["error"])
    except OSError as exc:
        report["error"] = f"Could not write run artifacts ({type(exc).__name__})"
        if controlled and report["requests"] and "error" not in report["requests"][-1]:
            report["requests"][-1].update(status="artifact_failed", error=report["error"])
    except KeyboardInterrupt:
        report.update(status="interrupted", error="Interrupted by operator")
    finally:
        if report["requests"] and report["requests"][-1]["status"] == "checking_precondition":
            status = "precondition_interrupted" if controlled else report["status"]
            report["requests"][-1].update(status=status, error=report["error"])
        report["finished_at"] = timestamp()
        write_json(run_dir / "results.json", report)
        if controlled:
            summary = phase_statistics(report["requests"])
            write_json(run_dir / "phase-summary.json", summary)
            write_controlled_summary(run_dir / "summary.txt", report, summary, cleanup)
        else:
            write_summary(run_dir / "summary.txt", report, cleanup)
    return report


def run_pilot(run_dir, config_path):
    return run_benchmark(run_dir, config_path)


def write_summary(path, report, cleanup):
    lines = [
        "Cold versus warm potentially cached pilot",
        "Two planned measurements with the same prompt; uncached prefill is not controlled.",
        f"Started: {report['started_at']}",
        f"Run status: {report['status']}",
    ]
    if report["error"]:
        lines.append(f"Run error: {report['error']}")
    for request in report["requests"]:
        lines.extend(("", f"{request['phase']}: {request['status']}"))
        client = request.get("client", {})
        server = request.get("server", {})
        for label, value in (
            ("TTFC (s)", client.get("ttfc_seconds")),
            ("Client end-to-end (s)", client.get("end_to_end_seconds")),
            ("Server load (s)", server.get("durations_seconds", {}).get("load_duration")),
            ("Output tokens", server.get("eval_count")),
            ("Done reason", server.get("done_reason")),
            ("Decode (tokens/s)", server.get("decode_tokens_per_second")),
            ("Uncached prefill (tokens/s)", server.get("uncached_prefill_tokens_per_second")),
        ):
            lines.append(f"{label}: {value if value is not None else 'unavailable'}")
    if cleanup:
        lines.extend(("", cleanup))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_controlled_summary(path, report, summary, cleanup):
    lines = [
        "Controlled cold, warm fresh, and warm cached benchmark",
        f"Started: {report['started_at']}",
        f"Run status: {report['status']}",
        "Cold refers to model residency. OS file caches are left in place.",
    ]
    if report["error"]:
        lines.append(f"Run error: {report['error']}")
    lines.extend(("", "Per-request status and observed token counts"))
    for record in report["requests"]:
        server = record.get("server", {})
        lines.append(
            f"Trial {record['trial']} {record['phase']} (prompt {record['prompt_id']}): "
            f"{record['status']}; input {server.get('prompt_eval_count')}, "
            f"cached {server.get('prompt_eval_cached_count')}, "
            f"uncached {server.get('uncached_prompt_tokens')}, output {server.get('eval_count')}; "
            f"cache {record.get('cache', {}).get('status', 'unavailable')}, "
            f"matches phase expectation {record.get('cache', {}).get('matches_phase_expectation')}"
        )
        baseline = record.get("lifecycle", {}).get("vram_baseline")
        if baseline:
            detail = f" ({baseline['reason']})" if baseline.get("reason") else ""
            lines.append(f"  VRAM baseline: {baseline['status']}{detail}")
    for phase, group in summary.items():
        counts = ", ".join(f"{key}={value}" for key, value in group.items() if key != "metrics")
        lines.extend(("", f"{phase}: {counts}"))
        lines.append("Metric | Valid | Missing | Median | Mean | Sample SD | Min | Max")
        for field, values in group["metrics"].items():
            formatted = " | ".join(
                f"{value:.6g}" if value is not None else "unavailable"
                for value in values.values()
            )
            lines.append(f"{field} | {formatted}")
    if cleanup:
        lines.extend(("", cleanup))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_scaling_config(config):
    experiment = config["experiment"]
    targets = SCALING_LEVELS[INPUT_SCALING] if experiment == INPUT_SCALING else (512,)
    levels = config["levels"]
    records = config["records_by_target"]
    if (
        not isinstance(levels, list) or any(type(level) is not int for level in levels)
        or tuple(levels) != SCALING_LEVELS[experiment]
        or not isinstance(records, dict) or records.keys() != {str(target) for target in targets}
        or any(type(count) is not int or not 1 <= count <= 170 for count in records.values())
        or type(config["prompt_seed"]) is not int or type(config["order_seed"]) is not int
        or type(config["cache_contamination_threshold"]) not in (int, float)
        or not 0 <= config["cache_contamination_threshold"] <= 1
    ):
        raise BenchmarkError("Invalid scaling experiment settings")


def synthetic_prompt(zone, record_count, rng):
    materials = ("copper", "silver", "bronze", "iron", "steel")
    states = ("ready", "stable", "delayed", "paused", "active")
    records = [
        f"Valve {rng.choice(materials)}: retry budget {rng.randint(10, 99)}; "
        f"latency {rng.randint(10, 99)} ms; status {rng.choice(states)}."
        for _ in range(record_count)
    ]
    return "\n".join([
        f"{zone} control zone. Review these synthetic telemetry records.",
        *records,
        "Write a detailed engineering report that continues through twelve numbered sections. "
        "In each section, develop a separate finding, cite a record, explain a possible failure "
        "mode, and propose tests and remediation steps. Write a full paragraph for each item.",
    ])


def scaling_plan(config, mode):
    repetitions = {"pilot": 1, "formal": 5}[mode]
    order = random.Random(config["order_seed"])
    prompt_rng = random.Random(f"{config['prompt_seed']}:{config['experiment']}:{mode}")
    zones = iter(prompt_rng.sample(
        ("Amber Azure Birch Cedar Coral Delta Elm Fern Flint Frost Granite Hazel "
         "Indigo Iris Jade Jasper Laurel Maple Moss Nova Oak Olive Onyx Pearl "
         "Pine Quartz Reed Rose Ruby Sage Slate Willow").split(),
        1 + repetitions * len(config["levels"]),
    ))
    input_scaling = config["experiment"] == INPUT_SCALING
    levels = [(0, None)]
    for block in range(1, repetitions + 1):
        shuffled = config["levels"].copy()
        order.shuffle(shuffled)
        levels.extend((block, level) for level in shuffled)
    plan = []
    for index, (block, level) in enumerate(levels):
        warmup = index == 0
        target = (128 if input_scaling else 512) if warmup else (level if input_scaling else 512)
        cap = 1 if warmup else (128 if input_scaling else level)
        request = config["request"]
        record_count = config["records_by_target"][str(target)]
        kind = "warmup" if warmup else "calibration" if mode == "pilot" else "measurement"
        plan.append({
            "id": f"{index:02d}", "kind": kind, "block": block, "level": level,
            "target_input_tokens": target, "synthetic_record_count": record_count,
            "output_token_cap": cap,
            "request": {
                **request, "prompt": synthetic_prompt(next(zones), record_count, prompt_rng),
                "options": {**request["options"], "num_predict": cap},
            },
        })
    return plan


def check_scaling_placement(snapshot_data, request, processor=None):
    check_residency(snapshot_data, "scaling", request["model"], cold=False, controlled=True)
    loaded = snapshot_data["loaded_model"]
    actual = loaded.get("processor")
    if loaded.get("context") != request["options"]["num_ctx"]:
        raise BenchmarkError("Could not verify the requested context allocation")
    if not actual or not re.search(r"\b(?:[1-9][0-9]*)% GPU\b", actual):
        raise BenchmarkError("Could not verify NVIDIA GPU placement from ollama ps")
    if processor is not None and actual != processor:
        raise BenchmarkError("Model processor placement changed during the sweep")
    return actual


def scaling_observations(record, config):
    server = record.get("server", {})
    cache = cache_observation(server)
    ratio = cache["hit_ratio"]
    threshold = config["cache_contamination_threshold"]
    input_tokens, output_tokens = server.get("prompt_eval_count"), server.get("eval_count")
    cap = record["output_token_cap"]
    available_context = record["request"]["options"]["num_ctx"]
    near_limit = (
        input_tokens + cap > available_context - 256 if nonnegative_integer(input_tokens) else None
    )
    axis = input_tokens if config["experiment"] == INPUT_SCALING else output_tokens
    return {
        "cache": cache,
        "cache_contaminated": ratio > threshold if ratio is not None else None,
        "early_output_stop": output_tokens < cap if nonnegative_integer(output_tokens) else None,
        "observed_axis_tokens": axis if nonnegative_integer(axis) else None,
        "context_headroom_warning": near_limit,
        "input_truncation_independently_verified_absent": False,
    }


def scaling_summary(config, requests, mode):
    groups = {}
    for level in config["levels"]:
        records = [record for record in requests if record["level"] == level]
        measured = [record for record in records if "raw_stream" in record]
        groups[str(level)] = {
            **summarize_group(records, 1 if mode == "pilot" else 5,
                              extra_fields=("uncached_prefill_tokens_per_second",)),
            "validation_failed": sum(record["status"] == "validation_failed" for record in records),
            "cache_contaminated": sum(record.get("cache_contaminated") is True for record in measured),
            "cache_unknown": sum(record.get("cache_contaminated") is None for record in measured),
            "early_output_stops": sum(record.get("early_output_stop") is True for record in measured),
            "output_count_unknown": sum(record.get("early_output_stop") is None for record in measured),
            "context_headroom_warnings": sum(
                record.get("context_headroom_warning") is True for record in measured
            ),
        }
    return groups


def run_scaling(run_dir, config, mode):
    plan = scaling_plan(config, mode)
    experiment = config["experiment"]
    config.update({
        "endpoint": f"http://{OLLAMA_ADDRESS}{GENERATE_PATH}",
        "mode": mode, "warm_up_requests": 1,
        "planned_sweep_requests": len(plan) - 1,
        "observed_axis_field": (
            "prompt_eval_count" if experiment == INPUT_SCALING else "eval_count"
        ),
    })
    report = {
        "experiment": experiment, "mode": mode, "status": "failed", "error": None,
        "started_at": timestamp(), "environment": environment(), "requests": [],
    }
    processor = None
    record = None
    try:
        write_json(run_dir / "config.json", config)
        write_json(run_dir / "request-plan.json", plan)
        for entry in plan:
            record = {**entry, "status": "checking_precondition"}
            report["requests"].append(record)
            request = record["request"]
            before = record["before"] = snapshot(request, before=True)
            if entry["kind"] != "warmup":
                check_scaling_placement(before, request, processor)
            measure_to_file(run_dir, f"{entry['id']}-stream.ndjson", record, request,
                            config["request_timeout_seconds"])
            record.update(scaling_observations(record, config))
            after = record["after"] = snapshot(request, before=False)
            record["device_vram_delta_mib"] = device_vram_delta(before, after)
            if record["status"] == "interrupted":
                raise KeyboardInterrupt
            if record["error"]:
                raise BenchmarkError(record["error"])
            try:
                processor = check_scaling_placement(after, request, processor)
            except BenchmarkError:
                record["status"] = "validation_failed"
                raise
        report["status"] = "completed"
    except BenchmarkError as exc:
        report["error"] = str(exc)
        if record["status"] == "checking_precondition":
            record["status"] = "precondition_failed"
        record["error"] = report["error"]
    except OSError as exc:
        report["error"] = f"Could not write run artifacts ({type(exc).__name__})"
        if record is not None and record["status"] != "completed":
            record.update(status="artifact_failed", error=report["error"])
    except KeyboardInterrupt:
        report.update(status="interrupted", error="Interrupted by operator")
        if record is not None and record["status"] == "checking_precondition":
            record.update(status="precondition_interrupted", error=report["error"])
    finally:
        report["finished_at"] = timestamp()
        groups = scaling_summary(config, report["requests"], mode)
        write_json(run_dir / "results.json", report)
        write_json(run_dir / "group-summary.json", groups)
        lines = [
            f"{experiment} ({mode})", f"Status: {report['status']}",
            "Prompt targets are estimates; input truncation cannot be independently ruled out.",
        ]
        if report["error"]:
            lines.append(f"Run error: {report['error']}")
        for entry in report["requests"]:
            server = entry.get("server", {})
            lines.append(
                f"{entry['id']} {entry['kind']} {entry['status']}: "
                f"input {server.get('prompt_eval_count')}, cached {server.get('prompt_eval_cached_count')}, "
                f"output {server.get('eval_count')}/{entry['output_token_cap']}, "
                f"done {server.get('done_reason')}, cache flagged {entry.get('cache_contaminated')}"
            )
        for level, group in groups.items():
            counts = ", ".join(f"{field}={value}" for field, value in group.items() if field != "metrics")
            lines.append(f"Level {level}: {counts}")
        lines.extend(("", "Manual cleanup when the model is no longer in use:",
                      f"OLLAMA_HOST={OLLAMA_ADDRESS} ollama stop {config['request']['model']}"))
        (run_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def validate_context_config(config):
    guards = config["resource_guards"]
    digest = config["expected_model_digest"]
    interval = config["telemetry_interval_seconds"]
    threshold = config["cache_contamination_threshold"]
    utilization = config["experiment"] == LONG_UTILIZATION
    levels = UTILIZATION_LEVELS if utilization else CONTEXT_LEVELS
    if (
        config["levels"] != list(levels)
        or config["records_by_target"] != {"512": 24}
        or type(config["prompt_seed"]) is not int
        or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
        or type(interval) not in (int, float) or not 0.2 <= interval <= 0.5
        or type(threshold) not in (int, float) or not 0 <= threshold <= 1
        or not isinstance(guards, dict) or guards.keys() != set(CONTEXT_GUARD_FIELDS)
        or any(type(value) is not int or value <= 0 for value in guards.values())
    ):
        raise BenchmarkError("Invalid context allocation settings")
    vram_settings(config["vram_stabilization"])
    if utilization:
        headroom = config["minimum_context_headroom_tokens"]
        if (
            type(config["order_seed"]) is not int
            or type(headroom) is not int or not 2048 <= headroom <= 16384
            or threshold != 0.05
            or guards["minimum_loaded_free_vram_mib"] < 1536
            or guards["minimum_available_ram_mib"] < 4096
        ):
            raise BenchmarkError("Invalid long context utilization settings")


def select_context_levels(config, mode, max_context, levels):
    allowed = config["levels"]
    if max_context is not None and not allowed[0] <= max_context <= allowed[-1]:
        raise BenchmarkError("--max-context must be between 2048 and 32768")
    maximum = max_context if max_context is not None else allowed[-1]
    if mode == "pilot":
        if levels is not None:
            raise BenchmarkError("Use --max-context to limit the ascending pilot")
        return [level for level in allowed if level <= maximum]
    if (
        not levels or len(set(levels)) != len(levels)
        or any(level not in allowed or level > maximum for level in levels)
    ):
        raise BenchmarkError("Formal mode requires distinct pilot-approved --levels within the maximum")
    return sorted(levels)


def prompt_zones(rng, count):
    return iter(rng.sample(
        ("Amber Azure Birch Cedar Coral Delta Elm Fern Flint Frost Granite Hazel "
         "Indigo Iris Jade Jasper Laurel Maple Moss Nova Oak Olive Onyx Pearl "
         "Pine Quartz Reed Rose Ruby Sage Slate Willow").split(),
        count,
    ))


def context_plan(config, mode, levels):
    repetitions = 1 if mode == "pilot" else 3
    rng = random.Random(f"{config['prompt_seed']}:context:{mode}")
    zones = prompt_zones(rng, len(levels) * repetitions * 2)
    request = config["request"]
    count = config["records_by_target"]["512"]
    plan = []
    for level in levels:
        for repetition in range(1, repetitions + 1):
            trial_id = f"{level}-{repetition}"
            phases = []
            for phase, cap in (("cold_load", 128), ("warmup", 64), ("measurement", 128)):
                phases.append({
                    "id": f"{trial_id}-{phase}", "kind": phase, "output_token_cap": cap,
                    "target_input_tokens": 0 if phase == "cold_load" else 512,
                    "request": {
                        **request,
                        "prompt": "" if phase == "cold_load" else synthetic_prompt(next(zones), count, rng),
                        "options": {**request["options"], "num_ctx": level, "num_predict": cap},
                    },
                })
            plan.append({"id": trial_id, "requested_context": level, "repetition": repetition,
                         "requests": phases})
    return plan


def select_utilization_levels(config, mode, levels):
    if mode in ("pilot", "diagnostic") and levels is None:
        return config["levels"]
    if (
        mode != "formal" or not levels or len(set(levels)) != len(levels)
        or any(level not in config["levels"] for level in levels)
    ):
        raise BenchmarkError("Use all pilot levels or provide distinct pilot-approved input --levels in formal mode")
    return sorted(levels)


def utilization_calibration(target, config):
    """Use the observed 20 tokens/record relationship and a larger budgeting estimate."""
    capacity = config["request"]["options"]["num_ctx"]
    cap = config["request"]["options"]["num_predict"]
    headroom = config["minimum_context_headroom_tokens"]
    proposed = (target - 71 + 10) // 20
    budgeted = (capacity - cap - headroom - 96) // 22
    count = min(proposed, budgeted)
    return {
        "target_input_tokens": target,
        "estimated_record_count_before_budget": proposed,
        "synthetic_record_count": count,
        "estimated_input_tokens": 71 + 20 * count,
        "conservative_estimated_input_tokens": 96 + 22 * count,
        "nominal_headroom_tokens": capacity - cap - (96 + 22 * count),
        "calibration_adjustment": "record_count_reduced_for_headroom" if count < proposed else None,
    }


def utilization_plan(config, mode, levels):
    repetitions = 3 if mode == "formal" else 1
    rng = random.Random(f"{config['prompt_seed']}:utilization:{mode}")
    order = random.Random(config["order_seed"])
    zones = prompt_zones(rng, 1 + repetitions * len(levels))
    request = config["request"]
    entries = [
        {"id": "cold-load", "kind": "cold_load", "output_token_cap": 128,
         "target_input_tokens": 0, "request": {**request, "prompt": ""}},
        {"id": "warmup", "kind": "warmup", "output_token_cap": 64, "target_input_tokens": 512,
         "request": {
             **request, "prompt": synthetic_prompt(next(zones), config["records_by_target"]["512"], rng),
             "options": {**request["options"], "num_predict": 64},
         }},
    ]
    for block in range(1, repetitions + 1):
        schedule = levels.copy()
        if mode != "pilot":
            order.shuffle(schedule)
        for level in schedule:
            calibration = utilization_calibration(level, config)
            entries.append({
                "id": f"{block}-{level}", "block": block,
                "kind": "calibration" if mode == "pilot" else "measurement",
                "level": level, "output_token_cap": 128, **calibration,
                "request": {
                    **request,
                    "prompt": synthetic_prompt(next(zones), calibration["synthetic_record_count"], rng),
                },
            })
    return [{"id": "resident-sweep", "requested_context": request["options"]["num_ctx"],
             "repetition": 1, "requests": entries}]


def prefill_comparison(server):
    count = server.get("prompt_eval_count")
    actual = server.get("durations_seconds", {}).get("prompt_eval_duration")
    known_count = nonnegative_integer(count) and count > 0
    predicted = (
        PREFILL_BASELINE["intercept_seconds"] + PREFILL_BASELINE["seconds_per_input_token"] * count
        if known_count else None
    )
    residual = actual - predicted if actual is not None and predicted is not None else None
    return {
        "actual_input_tokens": count if known_count else None,
        "baseline_context": PREFILL_BASELINE["configured_context"],
        "experiment_context": 32768,
        "extrapolation": count > PREFILL_BASELINE["maximum_observed_input_tokens"] if known_count else None,
        "predicted_prefill_seconds": predicted,
        "actual_prefill_seconds": actual,
        "signed_residual_seconds": residual,
        "absolute_error_seconds": abs(residual) if residual is not None else None,
        "relative_error": abs(residual) / actual if residual is not None and actual > 0 else None,
    }


def utilization_observations(record, config):
    server = record.get("server", {})
    count = server.get("prompt_eval_count")
    estimate = record["estimated_input_tokens"]
    margin = config["minimum_context_headroom_tokens"]
    capacity = record["requested_context"]
    remaining = capacity - count - record["output_token_cap"] if nonnegative_integer(count) else None
    headroom_warning = remaining < margin if remaining is not None else None
    short = count < estimate - max(64, math.ceil(0.05 * estimate)) if remaining is not None else None
    return {
        "observed_axis_tokens": count if remaining is not None else None,
        "observed_context_headroom_tokens": remaining,
        "context_headroom_warning": headroom_warning,
        "input_shortfall_warning": short,
        "suspected_input_truncation": (headroom_warning or short) if remaining is not None else None,
        "prefill_comparison": prefill_comparison(server),
    }


def host_memory():
    fields = {"MemTotal": "total_ram_mib", "MemAvailable": "available_ram_mib", "SwapFree": "free_swap_mib",
              "SwapTotal": "total_swap_mib"}
    result = dict.fromkeys(fields.values())
    try:
        data = Path("/proc/meminfo").read_text(encoding="ascii")
    except (OSError, ValueError) as exc:
        raise BenchmarkError(f"Host memory unavailable ({type(exc).__name__})") from exc
    for line in data.splitlines():
        key, _, value = line.partition(":")
        parts = value.split()
        if key in fields and len(parts) == 2 and parts[0].isdecimal() and parts[1] == "kB":
            result[fields[key]] = int(parts[0]) / 1024
    return result


def resource_snapshot(request, *, before):
    result = snapshot(request, before=before)
    result["host_memory"] = observe(host_memory)
    return result


def check_context_identity(state, config):
    installed = (state["installed_model"]["value"] or {})
    expected = config["expected_model_digest"]
    quantization = config.get("expected_quantization", "Q4_K_M")
    digest = installed.get("digest")
    if (
        not isinstance(digest, str) or digest.removeprefix("sha256:") != expected
        or installed.get("details", {}).get("quantization_level") != quantization
    ):
        raise BenchmarkError(f"Could not verify the installed baseline digest and {quantization} quantization")
    ps = state["ollama_ps"]
    if ps["error"]:
        raise BenchmarkError(f"Cannot verify model residency: {ps['error']}")
    loaded = state["loaded_model"]
    if ps["loaded_entry_count"] != int(loaded is not None):
        raise BenchmarkError("Unexpected unrelated Ollama model residency")
    if loaded:
        model_id = loaded.get("id", "").removeprefix("sha256:")
        if loaded["name"] != config["request"]["model"] or not model_id or not expected.startswith(model_id):
            raise BenchmarkError("Unexpected loaded tag or digest")


def free_vram(state):
    devices = state.get("gpu_devices", {}).get("value") or []
    if len(devices) != 1:
        return None
    device = devices[0]
    used, total = device.get("used_vram_mib"), device.get("total_vram_mib")
    return total - used if nonnegative_integer(used) and nonnegative_integer(total) and total >= used else None


def check_context_resources(state, config, *, loaded):
    guards = config["resource_guards"]
    vram = free_vram(state)
    ram = (state["host_memory"]["value"] or {}).get("available_ram_mib")
    key = "minimum_loaded_free_vram_mib" if loaded else "minimum_unloaded_free_vram_mib"
    if vram is None or vram < guards[key]:
        raise BenchmarkError(f"VRAM guard stopped the sweep ({key}, free MiB: {vram})")
    if ram is None or ram < guards["minimum_available_ram_mib"]:
        raise BenchmarkError(f"Host RAM guard stopped the sweep (available MiB: {ram})")


def verify_context_state(state, config, request):
    check_context_identity(state, config)
    model = state["loaded_model"]
    if model is None:
        raise BenchmarkError("Baseline model is unexpectedly unloaded")
    context = request["options"]["num_ctx"]
    if model["context"] != context:
        raise BenchmarkError(f"Requested context {context}, observed {model['context']}")
    if model["processor"] != "100% GPU":
        raise BenchmarkError(f"All-GPU placement required, observed {model['processor']}")
    check_context_resources(state, config, loaded=True)


def context_unloaded(request, config, authorized, operation, *, previous_loaded=None):
    settings = config["vram_stabilization"]
    model = request["model"]
    initial = operation["initial_snapshot"] = resource_snapshot(request, before=True)
    check_context_identity(initial, config)
    was_loaded = initial["loaded_model"] is not None
    if was_loaded:
        if not authorized:
            raise BenchmarkError("Baseline is already loaded; independent trials require an unloaded model")
        stop_baseline(model, operation)
        immediate = operation["immediate_post_stop_snapshot"] = resource_snapshot(request, before=True)
        check_context_identity(immediate, config)
        if immediate["loaded_model"] is not None:
            raise BenchmarkError("Baseline still loaded after authorized stop")
    reference = initial if was_loaded or previous_loaded is None else previous_loaded
    if reference is not initial:
        operation["release_reference_snapshot"] = reference
    verification = operation["vram_baseline"] = {}
    wait_for_vram_release(reference, settings, verification,
                          require_release=was_loaded or previous_loaded is not None)
    final = operation["final_snapshot"] = resource_snapshot(request, before=True)
    check_context_identity(final, config)
    if final["loaded_model"] is not None:
        raise BenchmarkError("Unexpected model residency while verifying the unloaded baseline")
    confirm_vram_sample(final, reference, settings, verification)
    if verification["status"] != "verified":
        raise BenchmarkError(f"Unloaded VRAM baseline unverified ({verification['reason']})")
    return final


def telemetry_number(value):
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def gpu_telemetry():
    query = ("nvidia-smi", f"--query-gpu={','.join(TELEMETRY_FIELDS)}", "--format=csv,noheader,nounits")
    rows = list(csv.reader(command_output(query, timeout=2).splitlines()))
    if not rows or any(len(row) != len(TELEMETRY_FIELDS) for row in rows):
        raise BenchmarkError("Unrecognized GPU telemetry CSV")
    return [
        {key: telemetry_number(value) for key, value in zip(TELEMETRY_FIELDS.values(), row)}
        for row in rows
    ]


class GpuMonitor:
    """Sample using short-lived commands and join the worker on every phase exit."""

    def __init__(self, interval):
        self.interval = interval
        self.samples = []
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self.collect)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.worker.join()

    def collect(self):
        started = time.monotonic()
        while not self.stop.is_set() and len(self.samples) < 1500:
            elapsed = time.monotonic() - started
            if elapsed >= 600:
                return
            observation = observe(gpu_telemetry)
            if observation["error"] and not self.stop.is_set():
                fallback = observe(gpu_snapshot, 2)
                observation["fallback_error"] = fallback["error"]
                observation["value"] = [
                    {key: device.get(key) for key in TELEMETRY_FIELDS.values()}
                    for device in fallback["value"] or []
                ] or None
            self.samples.append({"phase_elapsed_seconds": elapsed, **observation})
            self.stop.wait(max(0, min(started + 600, started + elapsed + self.interval) - time.monotonic()))


def monitored_context_request(run_dir, telemetry_file, record, timeout, interval):
    monitor = GpuMonitor(interval)
    try:
        with monitor:
            measure_to_file(run_dir, f"{record['id']}-stream.ndjson", record, record["request"], timeout)
    finally:
        used = []
        for sample in monitor.samples:
            row = {"request_id": record["id"], "phase": record["kind"],
                   "requested_context": record["requested_context"], **sample}
            telemetry_file.write(json.dumps(row) + "\n")
            used.extend(
                device["used_vram_mib"] for device in sample["value"] or []
                if device["used_vram_mib"] is not None
            )
        telemetry_file.flush()
        record["gpu_telemetry_request_id"] = record["id"]
        record["gpu_telemetry_samples"] = len(monitor.samples)
        record["sampled_peak_vram_mib"] = max(used, default=None)


def run_context_trial(run_dir, telemetry_file, trial, plan, config, authorized):
    load_request = plan["requests"][0]["request"]
    load_attempted = False
    utilization = config["experiment"] == LONG_UTILIZATION
    try:
        operation = trial["prepare"] = {"authorized": authorized, "status": "checking"}
        try:
            baseline = trial["unloaded_baseline"] = context_unloaded(
                load_request, config, authorized, operation
            )
            operation["status"] = "verified"
        except (BenchmarkError, KeyboardInterrupt) as exc:
            operation.update(status="failed", error=str(exc) or "Interrupted by operator")
            raise
        check_context_resources(baseline, config, loaded=False)
        before = baseline
        for entry in plan["requests"]:
            record = {**entry, "requested_context": plan["requested_context"], "before": before,
                      "status": "not_started"}
            trial["requests"].append(record)
            sweep_request = utilization and "level" in entry
            if sweep_request:
                before = record["before"] = resource_snapshot(record["request"], before=True)
                try:
                    verify_context_state(before, config, record["request"])
                except BenchmarkError as exc:
                    record.update(status="precondition_failed", error=str(exc))
                    raise
            load_attempted = True
            monitored_context_request(run_dir, telemetry_file, record, config["request_timeout_seconds"],
                                      config["telemetry_interval_seconds"])
            if entry["kind"] != "cold_load":
                observations = scaling_observations(record, config)
                observations.pop("observed_axis_tokens")
                record.update(observations)
            if sweep_request:
                record.update(utilization_observations(record, config))
            if record["status"] == "interrupted":
                raise KeyboardInterrupt
            after = record["after"] = resource_snapshot(record["request"], before=False)
            record["device_vram_delta_mib"] = device_vram_delta(before, after)
            if record["error"]:
                raise BenchmarkError(record["error"])
            if entry["kind"] == "warmup":
                # Generation has ended and the runner is resident.
                trial["loaded_idle"] = after
                trial["incremental_vram_mib"] = device_vram_delta(baseline, after)
            if utilization and entry["kind"] == "cold_load":
                trial["loaded_idle_before_warmup"] = after
            try:
                verify_context_state(after, config, record["request"])
                if sweep_request:
                    if record["suspected_input_truncation"] is None:
                        raise BenchmarkError("Cannot verify input headroom without a reported input token count")
                    if record["suspected_input_truncation"]:
                        raise BenchmarkError("Suspected input truncation or insufficient context headroom")
            except BenchmarkError as exc:
                record.update(status="validation_failed", error=str(exc))
                raise
            before = after
        trial["status"] = "completed"
    except BenchmarkError as exc:
        trial.update(status="failed", error=str(exc))
    except OSError as exc:
        trial.update(status="failed", error=f"Artifact I/O failed ({type(exc).__name__})")
        if trial["requests"]:
            trial["requests"][-1].update(status="artifact_failed", error=trial["error"])
    except KeyboardInterrupt:
        trial.update(status="interrupted", error="Interrupted by operator")
        if trial["requests"] and trial["requests"][-1]["status"] == "not_started":
            trial["requests"][-1].update(status="interrupted", error=trial["error"])
    finally:
        trial["sampled_peak_vram_mib"] = max(
            (row["sampled_peak_vram_mib"] for row in trial["requests"]
             if row.get("sampled_peak_vram_mib") is not None),
            default=None,
        )
        if load_attempted:
            cleanup = trial["cleanup"] = {"authorized": authorized, "status": "not_authorized"}
            if authorized:
                try:
                    previous_loaded = next((
                        row["after"] for row in reversed(trial["requests"])
                        if row.get("after", {}).get("loaded_model") is not None
                    ), None)
                    context_unloaded(load_request, config, authorized, cleanup,
                                     previous_loaded=previous_loaded)
                except (BenchmarkError, KeyboardInterrupt) as exc:
                    cleanup.update(status="failed", error=str(exc) or "Interrupted by operator")
                    if isinstance(exc, KeyboardInterrupt):
                        trial.update(status="interrupted", error=trial["error"] or cleanup["error"])
                    elif trial["status"] == "completed":
                        trial.update(status="failed", error=f"Cleanup failed: {cleanup['error']}")
                else:
                    cleanup["status"] = "verified"


def context_summary(trials, levels, mode):
    summary = {}
    for level in levels:
        rows = [trial for trial in trials if trial["requested_context"] == level]
        measured = [record for trial in rows for record in trial["requests"]
                    if record["kind"] == "measurement"]
        accepted = [trial for trial in rows if trial["status"] == "completed"]
        summary[str(level)] = {
            "trials_planned": 1 if mode == "pilot" else 3,
            "trials_completed": len(accepted),
            "trials_failed": len(rows) - len(accepted),
            "measurements": summarize_group(measured, 1 if mode == "pilot" else 3,
                                            extra_fields=("uncached_prefill_tokens_per_second",)),
            **{
                kind: summarize_group(
                    [record for trial in rows for record in trial["requests"] if record["kind"] == kind],
                    1 if mode == "pilot" else 3,
                ) for kind in ("cold_load", "warmup")
            },
            "validation_failed": sum(record["status"] == "validation_failed" for record in measured),
            "cache_contaminated": sum(record.get("cache_contaminated") is True for record in measured),
            "cache_unknown": sum(record.get("cache_contaminated") is None for record in measured),
            "early_output_stops": sum(record.get("early_output_stop") is True for record in measured),
            "trial_resources": [
                {
                    "id": trial["id"], "status": trial["status"], "error": trial["error"],
                    "unloaded_vram_mib": context_used_vram(trial.get("unloaded_baseline", {})),
                    "loaded_idle_vram_mib": context_used_vram(trial.get("loaded_idle", {})),
                    "loaded_idle_free_vram_mib": free_vram(trial.get("loaded_idle", {})),
                    "incremental_vram_mib": trial.get("incremental_vram_mib"),
                    "sampled_peak_vram_mib": trial["sampled_peak_vram_mib"],
                    "observed_loaded_states": [
                        {"phase": record["kind"], "loaded_model": record.get("after", {}).get("loaded_model"),
                         "used_vram_mib": context_used_vram(record.get("after", {})),
                         "free_vram_mib": free_vram(record.get("after", {})),
                         "sampled_peak_vram_mib": record.get("sampled_peak_vram_mib")}
                        for record in trial["requests"]
                    ],
                } for trial in rows
            ],
        }
    return summary


def context_used_vram(state):
    usage = gpu_usage(state.get("gpu_devices", {}))
    return sum(usage.values()) if usage else None


def utilization_summary(trials, levels, mode):
    requests = [record for trial in trials for record in trial["requests"] if "level" in record]
    groups = {}
    for level in levels:
        rows = [record for record in requests if record["level"] == level]
        attempted = [record for record in rows if "raw_stream" in record]
        groups[str(level)] = {
            **summarize_group(rows, 3 if mode == "formal" else 1,
                              extra_fields=("uncached_prefill_tokens_per_second",)),
            **{
                name: sum(record.get(name) is True for record in rows)
                for name in ("cache_contaminated", "early_output_stop", "suspected_input_truncation")
            },
            "cache_unknown": sum(record.get("cache_contaminated") is None for record in attempted),
            "validation_failed": sum(record["status"] == "validation_failed" for record in rows),
        }
    predictions = [{
        "id": record["id"], "level": record["level"], "status": record["status"],
        "cache_contaminated": record.get("cache_contaminated"),
        **(record.get("prefill_comparison") or prefill_comparison({})),
    } for record in requests]
    return groups, predictions


def run_context_scaling(run_dir, config, mode, levels, authorized):
    utilization = config["experiment"] == LONG_UTILIZATION
    plan = utilization_plan(config, mode, levels) if utilization else context_plan(config, mode, levels)
    if utilization:
        config["prefill_baseline"] = PREFILL_BASELINE
    config.update({
        "endpoint": f"http://{OLLAMA_ADDRESS}{GENERATE_PATH}", "mode": mode,
        "selected_levels": levels, "allow_model_unload": authorized,
        "vram_stabilization": vram_settings(config["vram_stabilization"]),
    })
    report = {
        "experiment": config["experiment"], "mode": mode, "started_at": timestamp(),
        "status": "failed", "stop_reason": None, "environment": environment(), "trials": [],
    }
    if mode == "diagnostic":
        config["diagnostic_environment"] = UTILIZATION_DIAGNOSTIC
        report["diagnostic_environment"] = UTILIZATION_DIAGNOSTIC
    try:
        write_json(run_dir / "config.json", config)
        write_json(run_dir / "request-plan.json", plan)
        with (run_dir / "gpu-telemetry.jsonl").open("w", encoding="utf-8") as telemetry:
            for entry in plan:
                trial = {key: entry[key] for key in ("id", "requested_context", "repetition")}
                trial.update(status="failed", error=None, requests=[])
                report["trials"].append(trial)
                run_context_trial(run_dir, telemetry, trial, entry, config, authorized)
                if trial["status"] != "completed":
                    report.update(status=trial["status"], stop_reason=trial["error"])
                    break
            else:
                report["status"] = "completed"
    except (OSError, KeyboardInterrupt) as exc:
        reason = "Interrupted by operator" if isinstance(exc, KeyboardInterrupt) else (
            f"Artifact I/O failed ({type(exc).__name__})"
        )
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      stop_reason=reason)
    finally:
        report["finished_at"] = timestamp()
        write_json(run_dir / "results.json", report)
        if utilization:
            groups, predictions = utilization_summary(report["trials"], levels, mode)
            write_json(run_dir / "group-summary.json", groups)
            write_json(run_dir / "prefill-comparison.json", {
                "baseline": PREFILL_BASELINE, "requests": predictions,
            })
        else:
            groups = context_summary(report["trials"], levels, mode)
            write_json(run_dir / "context-summary.json", groups)
        lines = [f"{config['experiment'].capitalize()} ({mode})", f"Status: {report['status']}"]
        if mode == "diagnostic":
            memory = report["environment"]["host_memory"]["value"] or {}
            lines.append(
                "Experiment C supplemental diagnostic, Environment B (operator-reported). "
                f"Observed MemTotal: {memory.get('total_ram_mib')} MiB. "
                f"Observed SwapTotal: {memory.get('total_swap_mib')} MiB."
            )
        if report["stop_reason"]:
            lines.append(f"Stop reason: {report['stop_reason']}")
        for trial in report["trials"]:
            lines.append(
                f"{trial['id']}: {trial['status']}; idle free VRAM "
                f"{free_vram(trial.get('loaded_idle', {}))} MiB; "
                f"incremental VRAM {trial.get('incremental_vram_mib')} MiB; "
                f"sampled peak VRAM {trial.get('sampled_peak_vram_mib')} MiB"
            )
        if utilization:
            for level, group in groups.items():
                lines.append(
                    f"Input target {level}: {group['successful']}/{group['planned']} completed, "
                    f"cache flagged {group['cache_contaminated']}, early stops {group['early_output_stop']}, "
                    f"suspected truncation {group['suspected_input_truncation']}"
                )
        lines.extend(("", "Sampled VRAM maxima describe only sampled instants.",
                      "Manual cleanup if the baseline is still loaded and no client needs it:",
                      f"OLLAMA_HOST={OLLAMA_ADDRESS} ollama stop {config['request']['model']}"))
        (run_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--allow-model-unload",
        action="store_true",
        help="allow lifecycle and context experiments to stop only their configured model",
    )
    parser.add_argument(
        "--mode", choices=("pilot", "formal", "diagnostic"),
        help="scaling run mode; defaults to pilot for scaling configurations",
    )
    parser.add_argument("--max-context", type=int, help="upper bound for context allocation scaling")
    parser.add_argument("--levels", type=int, nargs="+", help="pilot-approved levels for formal context experiments")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z-")
    run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=RESULTS))
    report = run_benchmark(
        run_dir, args.config, allow_model_unload=args.allow_model_unload, mode=args.mode,
        max_context=args.max_context, levels=args.levels,
    )
    print((run_dir / "summary.txt").read_text(encoding="utf-8"), end="")
    print(f"Artifacts: benchmarks/results/{run_dir.name}/")
    return {"completed": 0, "failed": 1, "interrupted": 130}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
