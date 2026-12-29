"""Run the fixed Chapter 03.3 model comparison on a dedicated Ollama session."""

import argparse
import csv
import json
import re
import statistics
import tempfile
from datetime import datetime
from pathlib import Path

if __package__:
    from . import benchmark as bench
else:
    import benchmark as bench


MODELS = [
    {"tag": "qwen3.5:9b", "id_prefix": "56671c2ab938", "quantization": "Q4_K_M"},
    {"tag": "qwen3.5:9b-q8_0", "id_prefix": "a8ee95bc3592", "quantization": "Q8_0"},
    {"tag": "deepseek-r1:8b-0528-qwen3-q4_K_M", "id_prefix": "6995872bfe4c", "quantization": "Q4_K_M"},
]
REQUEST = {
    "stream": True, "think": False, "keep_alive": "5m",
    "options": {
        "num_ctx": 4096, "num_predict": 256, "temperature": 0, "seed": 42,
        "top_k": 20, "top_p": 0.95, "repeat_penalty": 1.0, "presence_penalty": 0,
    },
}
GUARDS = {
    "minimum_unloaded_free_vram_mib": 8192,
    "minimum_loaded_free_vram_mib": 1536,
    "minimum_available_ram_mib": 4096,
}
PERFORMANCE_FIELDS = (
    "input_tokens", "cached_input_tokens", "uncached_input_tokens", "generated_tokens",
    "cache_hit_ratio", "ttfc_seconds", "end_to_end_seconds", "load_seconds", "prefill_seconds",
    "decode_seconds", "uncached_prefill_tokens_per_second", "server_decode_tokens_per_second",
)
RESOURCE_FIELDS = (
    "package_size_bytes", "unloaded_vram_mib", "loaded_idle_vram_mib", "incremental_vram_mib",
    "loaded_idle_free_vram_mib",
)


def load_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {
        "experiment", "models", "warmup_prompt", "prompts", "request",
        "request_timeout_seconds", "concurrent_requests", "resource_guards", "vram_stabilization",
    }:
        raise bench.BenchmarkError("Invalid model comparison configuration fields")
    prompts = config["prompts"]
    warmup = config["warmup_prompt"]
    timeout = config["request_timeout_seconds"]
    if (
        config["experiment"] != "chapter03-model-comparison" or config["models"] != MODELS
        or config["request"] != REQUEST or config["request"].get("think") is not False
        or type(config["concurrent_requests"]) is not int or config["concurrent_requests"] != 1
        or config["resource_guards"] != GUARDS or type(timeout) is not int or timeout <= 0
        or not isinstance(prompts, list) or len(prompts) != 3
        or not isinstance(warmup, str) or not warmup.strip()
        or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts)
        or len({warmup, *prompts}) != 4
    ):
        raise bench.BenchmarkError("Invalid fixed model comparison settings or prompts")
    config["vram_stabilization"] = bench.vram_settings(config["vram_stabilization"])
    return config


def thinking_capabilities(model):
    details = bench.metadata_api("/api/show", {"model": model})
    capabilities = details.get("capabilities")
    controls = details.get("thinking")
    return {
        "capabilities": capabilities if isinstance(capabilities, list) else None,
        "thinking_controls": controls if isinstance(controls, dict) else None,
    }


def request_metrics(record):
    stats = record["server"]
    client = record["client"]
    duration = stats["durations_seconds"]
    return {
        "input_tokens": stats["prompt_eval_count"],
        "cached_input_tokens": stats["prompt_eval_cached_count"],
        "uncached_input_tokens": stats["uncached_prompt_tokens"],
        "generated_tokens": stats["eval_count"], "cache_hit_ratio": record["cache"]["hit_ratio"],
        "ttfc_seconds": client["ttfc_seconds"], "end_to_end_seconds": client["end_to_end_seconds"],
        "load_seconds": duration["load_duration"], "prefill_seconds": duration["prompt_eval_duration"],
        "decode_seconds": duration["eval_duration"],
        "uncached_prefill_tokens_per_second": stats["uncached_prefill_tokens_per_second"],
        "server_decode_tokens_per_second": stats["decode_tokens_per_second"],
    }


def request_once(run_dir, record, config, runtime, *, before):
    request = record["request"]
    record["before"] = before
    if record["phase"] == "measurement":
        try:
            bench.verify_context_state(before, runtime, request)
        except bench.BenchmarkError as exc:
            record.update(status="precondition_failed", error=str(exc))
            raise
    name = f"{record['id']}-stream.ndjson"
    with (run_dir / name).open("wb") as raw:
        record["raw_stream"] = name
        record.update(bench.measure(request, config["request_timeout_seconds"], raw, capture_thinking=True))
    if record["status"] == "interrupted":
        raise KeyboardInterrupt
    record["after"] = bench.resource_snapshot(request, before=False)
    record["cache"] = bench.cache_observation(record["server"])
    record["metrics"] = request_metrics(record)
    record["early_output_stop"] = (
        record["server"]["eval_count"] < request["options"]["num_predict"]
        if bench.nonnegative_integer(record["server"]["eval_count"]) else None
    )
    thinking = record["client"]["thinking_observed"]
    if record["think_option_rejected"]:
        behavior = "think_false_rejected"
    elif thinking:
        behavior = "thinking_observed_despite_think_false" if request.get("think") is False else "thinking_observed"
    elif record["status"] == "completed":
        behavior = "no_thinking_observed"
    else:
        behavior = "unverified"
    record["thinking_behavior"] = behavior


def compare_model(run_dir, index, model, config, *, warmup_token_cap=None):
    spec = model["spec"]
    tag = spec["tag"]
    installed = bench.observe(bench.installed_model, tag)
    model["installation"] = installed
    observed = installed["value"] or {}
    digest = observed.get("digest")
    if (
        not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest.removeprefix("sha256:"))
        or not digest.removeprefix("sha256:").startswith(spec["id_prefix"])
        or observed.get("details", {}).get("quantization_level") != spec["quantization"]
    ):
        raise bench.BenchmarkError(f"Could not verify installed digest and quantization for {tag}")
    model["package_size_bytes"] = observed.get("size_bytes")
    model["thinking_capabilities"] = bench.observe(thinking_capabilities, tag)
    show = model["thinking_capabilities"]["value"] or {}
    controls = show.get("thinking_controls") or {}
    values = controls.get("values")
    base_request = {**config["request"], "model": tag}
    if isinstance(values, list) and values and not any(value is False for value in values):
        base_request.pop("think")
        model["thinking_policy"] = "model_default_false_not_advertised"
    else:
        model["thinking_policy"] = "request_false"
    runtime = {
        **config, "request": base_request, "expected_model_digest": digest.removeprefix("sha256:"),
        "expected_quantization": spec["quantization"],
    }
    prepare = model["prepare"] = {}
    baseline = bench.context_unloaded(base_request, runtime, True, prepare)
    prepare["status"] = "verified"
    model["unloaded_vram_mib"] = bench.context_used_vram(baseline)
    bench.check_context_resources(baseline, runtime, loaded=False)
    before_warmup = baseline
    warmup_options = base_request["options"]
    if warmup_token_cap is not None:
        warmup_options = {**warmup_options, "num_predict": warmup_token_cap}
    try:
        for attempt in (1, 2):
            warmup = {"id": f"model-{index}-warmup-{attempt}", "phase": "warmup",
                      "request": {**base_request, "prompt": config["warmup_prompt"],
                                  "options": warmup_options}}
            model["requests"].append(warmup)
            request_once(run_dir, warmup, config, runtime, before=before_warmup)
            if attempt == 1 and warmup["think_option_rejected"]:
                before_warmup = warmup["after"]
                bench.check_context_identity(before_warmup, runtime)
                if before_warmup["loaded_model"]:
                    bench.verify_context_state(before_warmup, runtime, base_request)
                else:
                    bench.check_context_resources(before_warmup, runtime, loaded=False)
                base_request.pop("think")
                model["thinking_policy"] = "model_default_after_explicit_rejection"
                continue
            if warmup["error"]:
                raise bench.BenchmarkError(warmup["error"])
            idle = model["loaded_idle"] = warmup["after"]
            model["loaded_idle_vram_mib"] = bench.context_used_vram(idle)
            model["loaded_idle_free_vram_mib"] = bench.free_vram(idle)
            model["incremental_vram_mib"] = bench.device_vram_delta(baseline, idle)
            try:
                if model["incremental_vram_mib"] is None:
                    raise bench.BenchmarkError("Could not verify a comparable loaded-idle VRAM snapshot")
                bench.verify_context_state(idle, runtime, base_request)
            except bench.BenchmarkError as exc:
                warmup.update(status="validation_failed", error=str(exc))
                raise
            break

        for prompt_id, prompt in enumerate(config["prompts"], 1):
            record = {"id": f"model-{index}-prompt-{prompt_id}", "phase": "measurement",
                      "prompt_id": prompt_id, "request": {**base_request, "prompt": prompt}}
            model["requests"].append(record)
            before = bench.resource_snapshot(record["request"], before=True)
            request_once(run_dir, record, config, runtime, before=before)
            if record["error"]:
                raise bench.BenchmarkError(record["error"])
            try:
                bench.verify_context_state(record["after"], runtime, record["request"])
            except bench.BenchmarkError as exc:
                record.update(status="validation_failed", error=str(exc))
                raise
        model["status"] = "completed"
    finally:
        cleanup = model["cleanup"] = {}
        previous_loaded = next(
            (row["after"] for row in reversed(model["requests"])
             if row.get("after", {}).get("loaded_model")), None,
        )
        try:
            bench.context_unloaded(base_request, runtime, True, cleanup, previous_loaded=previous_loaded)
        except bench.BenchmarkError as exc:
            cleanup.update(status="failed", error=str(exc))
            if model["status"] == "completed":
                raise
        else:
            cleanup["status"] = "verified"


def model_summary(models):
    rows = []
    for model in models:
        measured = [r for r in model["requests"] if r["phase"] == "measurement"]
        usable = [record for record in measured if record["status"] == "completed"]
        for name in (*PERFORMANCE_FIELDS, *RESOURCE_FIELDS):
            if name in RESOURCE_FIELDS:
                values = [model.get(name)]
            else:
                values = [record["metrics"].get(name) for record in usable]
            values = [value for value in values if value is not None]
            planned = 1 if name in RESOURCE_FIELDS else 3
            rows.append({
                "model": model["spec"]["tag"], "quantization": model["spec"]["quantization"],
                "model_status": model["status"], "metric": name,
                "median": statistics.median(values) if values else None,
                "sample_count": len(values), "missing_count": planned - len(values),
                "measurements_started": sum("raw_stream" in record for record in measured),
                "measurements_valid": len(usable),
            })
    return rows


def save_summary(run_dir, report):
    rows = model_summary(report["models"])
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["Chapter 03.3 model comparison", f"Run status: {report['status']}"]
    if report["error"]:
        lines.append(f"Stop reason: {report['error']}")
    for model in report["models"]:
        tag = model["spec"]["tag"]
        lines.extend(["", f"{tag} ({model['status']})"])
        for row in rows:
            if row["model"] == tag:
                value = row["median"] if row["median"] is not None else "unavailable"
                lines.append(f"  {row['metric']} = {value} (n={row['sample_count']}, missing={row['missing_count']})")
        for request in model["requests"]:
            server = request.get("server", {})
            lines.append(
                f"  {request['id']} {request.get('status', 'failed')}, "
                f"generated={server.get('eval_count')}, stop={server.get('done_reason')}, "
                f"thinking={request.get('thinking_behavior', 'unverified')}"
            )
        if model.get("cleanup", {}).get("error"):
            lines.append(f"  Cleanup error: {model['cleanup']['error']}")
    lines.extend([
        "", "Server decode throughput may include reasoning tokens. TTFC uses visible output.",
        "Device-wide VRAM snapshots reflect all GPU users. Package size is disk metadata.",
    ])
    (run_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_comparison(run_dir, config_path, *, allow_model_unload=False):
    report = {
        "started_at": bench.timestamp(), "status": "failed", "error": None,
        "environment": bench.environment(),
        "models": [{"spec": spec, "status": "not_reached", "requests": []} for spec in MODELS],
    }
    model = None
    try:
        config = load_config(config_path)
        config.update({
            "allow_model_unload": allow_model_unload,
            "endpoint": f"http://{bench.OLLAMA_ADDRESS}{bench.GENERATE_PATH}",
        })
        bench.write_json(run_dir / "config.json", config)
        if not allow_model_unload:
            raise bench.BenchmarkError("The sequential comparison requires explicit --allow-model-unload")
        for index, model in enumerate(report["models"], 1):
            model["status"] = "running"
            compare_model(run_dir, index, model, config)
        report["status"] = "completed"
    except (bench.BenchmarkError, ValueError, OSError) as exc:
        report["error"] = str(exc) if isinstance(exc, bench.BenchmarkError) else (
            f"Configuration or artifact error ({type(exc).__name__})"
        )
        if model is not None:
            model.update(status="failed", error=report["error"])
    except KeyboardInterrupt:
        report.update(status="interrupted", error="Interrupted by operator")
        if model is not None:
            model.update(status="interrupted", error=report["error"])
    finally:
        report["finished_at"] = bench.timestamp()
        bench.write_json(run_dir / "results.json", report)
        save_summary(run_dir, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--allow-model-unload", action="store_true")
    args = parser.parse_args()
    bench.RESULTS.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z-")
    run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=bench.RESULTS))
    report = run_comparison(run_dir, args.config, allow_model_unload=args.allow_model_unload)
    print(f"{report['status']}: benchmarks/results/{run_dir.name}/")
    if report["error"]:
        print(report["error"])
    return {"completed": 0, "failed": 1, "interrupted": 130}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
