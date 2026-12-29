"""Run the fixed Chapter 03.5 localhost diagnostic without executing model code."""

import argparse
import csv
import http.client
import json
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path

if __package__:
    from . import model_comparison as comparison
    from . import quality_evaluation as quality
else:
    import model_comparison as comparison
    import quality_evaluation as quality

bench = comparison.bench
MODEL = comparison.MODELS[2]
QUESTION = "What is 17 multiplied by 23? Return the final answer in one sentence."
PROMPT_SOURCE = "benchmarks/configs/quality-evaluation.json"
ISSUE = "https://github.com/ollama/ollama/issues/18044"
CHAT = "/api/chat"


def load_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {
        "experiment", "model", "id_prefix", "quantization", "arithmetic_prompt",
        "quality_prompt_source", "request_timeout_seconds", "vram_stabilization",
    }:
        raise bench.BenchmarkError("Invalid DeepSeek diagnostic configuration fields")
    if (
        config["experiment"] != "chapter03-deepseek-compatibility"
        or config["model"] != MODEL["tag"] or config["id_prefix"] != MODEL["id_prefix"]
        or config["quantization"] != MODEL["quantization"]
        or config["arithmetic_prompt"] != QUESTION or config["quality_prompt_source"] != PROMPT_SOURCE
        or type(config["request_timeout_seconds"]) is not int or config["request_timeout_seconds"] <= 0
    ):
        raise bench.BenchmarkError("Invalid fixed diagnostic settings")
    workspace = Path(__file__).resolve().parents[2]
    config["practical_prompt"] = quality.load_config(workspace / PROMPT_SOURCE)["prompts"][0]
    config["resource_guards"] = comparison.GUARDS
    config["vram_stabilization"] = bench.vram_settings(config["vram_stabilization"])
    return config


def plan_requests(config):
    shared = {"model": config["model"], "stream": True, "keep_alive": "5m"}
    return [
        {
            "id": case, "endpoint": endpoint,
            "request": {
                **shared,
                "options": {"num_ctx": context, "num_predict": budget, "temperature": 0, "seed": 42},
                **({"think": think} if think is not None else {}),
                **({"messages": [{"role": "user", "content": prompt}]}
                   if endpoint == CHAT else {"prompt": prompt}),
            },
            "status": "not_reached",
        }
        for case, endpoint, think, context, budget, prompt in (
            ("A1", bench.GENERATE_PATH, False, 4096, 2048, config["arithmetic_prompt"]),
            ("A2", CHAT, False, 4096, 2048, config["arithmetic_prompt"]),
            ("A3", bench.GENERATE_PATH, None, 4096, 2048, config["arithmetic_prompt"]),
            ("A4", CHAT, True, 4096, 2048, config["arithmetic_prompt"]),
            ("B", CHAT, True, 8192, 4096, config["practical_prompt"]),
        )
    ]


def observe_stream(path, request, timeout, raw):
    """Preserve the bytes read from each endpoint before inspecting them."""
    connection = http.client.HTTPConnection(bench.HOST, bench.PORT, timeout=timeout)
    body = json.dumps(request).encode("utf-8")
    chunks, arrivals, thoughts = [], [], []
    final = complete = error = status = None
    unsupported = error_body_truncated = native_present = interrupted = False
    started_at = bench.timestamp()
    start = time.perf_counter()
    try:
        connection.request("POST", path, body, {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            status = response.status
            if status != 200:
                failure = response.read(65536)
                raw.write(failure)
                error_body_truncated = bool(response.read(1)) if len(failure) == 65536 else False
                try:
                    unsupported = bench.thinking_rejected(bench.decode_record(failure).get("error"))
                except ValueError:
                    pass
                raise bench.BenchmarkError(f"Ollama {path} returned HTTP {status}")
            for line_number, line in enumerate(response, 1):
                arrived = time.perf_counter()
                raw.write(line)
                if not line.strip():
                    continue
                try:
                    record = bench.decode_record(line)
                except ValueError as exc:
                    raise bench.BenchmarkError(f"Invalid NDJSON at line {line_number}") from exc
                if "error" in record:
                    unsupported = bench.thinking_rejected(record["error"])
                    raise bench.BenchmarkError(f"Ollama stream error at line {line_number}")
                fields = record.get("message", {}) if path == CHAT else record
                if not isinstance(fields, dict):
                    raise bench.BenchmarkError(f"Invalid message at line {line_number}")
                thinking = fields.get("thinking", "")
                content = fields.get("content" if path == CHAT else "response", "")
                if not isinstance(thinking, str) or not isinstance(content, str):
                    raise bench.BenchmarkError(f"Invalid thinking or answer field at line {line_number}")
                native_present |= "thinking" in fields
                if thinking:
                    thoughts.append(thinking)
                if content:
                    chunks.append(content)
                    arrivals.append(arrived)
                if record.get("done") is True:
                    final, complete = record, arrived
                    break
            if final is None:
                raise bench.BenchmarkError("Incomplete stream: missing done=true")
    except bench.BenchmarkError as exc:
        error = str(exc)
    except http.client.IncompleteRead as exc:
        raw.write(exc.partial)
        error = "Incomplete HTTP response body"
    except (OSError, http.client.HTTPException) as exc:
        error = f"Transport failed ({type(exc).__name__})"
    except KeyboardInterrupt:
        interrupted, error = True, "Interrupted by operator"
    finally:
        connection.close()
    end = time.perf_counter()
    visible, inline, first, tags = bench.split_thinking(chunks, arrivals)
    server = bench.server_metrics(final)
    return {
        "status": "interrupted" if interrupted else "failed" if error else "completed",
        "error": error, "http_status": status, "thinking_control_rejected": unsupported,
        "http_error_body_truncated": error_body_truncated,
        "client": {
            "request_started_at": started_at, "response_text": visible,
            "native_thinking_field_present": native_present, "thinking_text": "".join(thoughts),
            "raw_thinking_tags_present": tags, "inline_thinking_text": inline,
            "ttfc_seconds": first - start if first is not None else None,
            "end_to_end_seconds": complete - start if complete is not None else None,
            "elapsed_seconds": end - start,
        },
        "server": server, "cache": bench.cache_observation(server),
    }


def arithmetic_result(answer, complete):
    if not answer.strip():
        return "no_visible_answer"
    if not complete:
        return "incomplete_stream"
    text = answer.replace("**", "").strip()
    if re.fullmatch(
        r"(?:(?:the (?:final )?(?:answer|result|product)\s+is|17\s*(?:multiplied by|times|[×*x])"
        r"\s*23\s*(?:equals|is|=))\s*)?391[.!]?",
        text, flags=re.I,
    ):
        return "correct"
    numbers = re.findall(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?!\w)", text)
    if numbers and "391" not in numbers:
        return "incorrect"
    return "needs_manual_review"


def verify_installed(state, config):
    installed = state["installed_model"]["value"] or {}
    digest = installed.get("digest") or ""
    digest = digest.removeprefix("sha256:")
    if (
        not re.fullmatch(r"[0-9a-f]{64}", digest) or not digest.startswith(config["id_prefix"])
        or installed.get("details", {}).get("quantization_level") != config["quantization"]
    ):
        raise bench.BenchmarkError("DeepSeek installed digest or quantization could not be verified")
    return digest


def measure_case(run_dir, record, config, digest):
    request = record["request"]
    runtime = {
        **config, "request": request, "expected_model_digest": digest,
        "expected_quantization": config["quantization"],
    }
    record["status"] = "preparing"
    prepare = record["prepare"] = {}
    baseline = bench.context_unloaded(request, runtime, True, prepare)
    prepare["status"] = "verified"
    bench.check_context_resources(baseline, runtime, loaded=False)
    preload = {
        "model": request["model"], "stream": True, "keep_alive": request["keep_alive"],
        "options": request["options"], "prompt": "",
    }
    setup = record["preload"] = {"endpoint": bench.GENERATE_PATH, "request": preload}
    previous_loaded = None
    try:
        setup["raw_stream"] = f"{record['id']}-preload-stream.ndjson"
        with (run_dir / setup["raw_stream"]).open("wb") as raw:
            setup.update(observe_stream(bench.GENERATE_PATH, preload, config["request_timeout_seconds"], raw))
        if setup["status"] == "interrupted":
            raise KeyboardInterrupt
        if setup["status"] != "completed":
            raise bench.BenchmarkError(f"{record['id']} preload failed: {setup['error']}")
        before = record["before"] = bench.resource_snapshot(request, before=True)
        if before.get("loaded_model"):
            previous_loaded = before
        bench.verify_context_state(before, runtime, request)
        record["raw_stream"] = f"{record['id']}-stream.ndjson"
        with (run_dir / record["raw_stream"]).open("wb") as raw:
            record.update(observe_stream(record["endpoint"], request, config["request_timeout_seconds"], raw))
        answer = record["client"]["response_text"]
        record["visible_answer_file"] = f"{record['id']}-visible.txt"
        (run_dir / record["visible_answer_file"]).write_text(answer, encoding="utf-8")
        record["answer_produced"] = bool(answer.strip())
        record["budget_exhausted_without_answer"] = not record["answer_produced"] and (
            record["server"].get("done_reason") == "length"
            or record["server"].get("eval_count") == request["options"]["num_predict"]
        )
        if record["id"] != "B":
            record["answer_assessment"] = arithmetic_result(answer, record["status"] == "completed")
            record["answer_correct"] = {"correct": True, "incorrect": False}.get(record["answer_assessment"])
        if record["status"] == "interrupted":
            raise KeyboardInterrupt
        after = record["after"] = bench.resource_snapshot(request, before=False)
        if after.get("loaded_model"):
            previous_loaded = after
        try:
            bench.verify_context_state(after, runtime, request)
        except bench.BenchmarkError as exc:
            record["validation_error"] = str(exc)
            if record["status"] == "completed":
                record["status"] = "validation_failed"
            raise
    finally:
        cleanup = record["cleanup"] = {}
        try:
            bench.context_unloaded(request, runtime, True, cleanup, previous_loaded=previous_loaded)
        except bench.BenchmarkError as exc:
            cleanup.update(status="failed", error=str(exc))
        else:
            cleanup["status"] = "verified"
    if cleanup["status"] != "verified":
        raise bench.BenchmarkError(f"{record['id']} cleanup failed: {cleanup['error']}")


def save_report(run_dir, report):
    bench.write_json(run_dir / "results.json", report)
    practical = next((record for record in report["requests"] if record["id"] == "B"), {})
    bench.write_json(run_dir / "practical-review.json", {
        "criteria": quality.CHECKLIST, "points": dict.fromkeys(quality.CHECKLIST), "total_out_of_3": None,
        "review_notes": "", "answer_file": practical.get("visible_answer_file"),
        "status": "pending_manual_review" if practical.get("answer_produced") else "unavailable",
    })
    rows = []
    for record in report["requests"]:
        client, server = record.get("client", {}), record.get("server", {})
        request = record["request"]
        rows.append({
            "case": record["id"], "endpoint": record["endpoint"],
            "think": str(request["think"]).lower() if "think" in request else "omitted",
            "context": request["options"]["num_ctx"], "output_budget": request["options"]["num_predict"],
            "status": record["status"],
            "error": record.get("case_error") or record.get("validation_error") or record.get("error"),
            "http_status": record.get("http_status"),
            "thinking_control_rejected": record.get("thinking_control_rejected"),
            "native_thinking_field_present": client.get("native_thinking_field_present"),
            "native_thinking_nonempty": bool(client["thinking_text"]) if "thinking_text" in client else None,
            "raw_thinking_tags_present": client.get("raw_thinking_tags_present"),
            "answer_produced": record.get("answer_produced"), "answer_assessment": record.get("answer_assessment"),
            "answer_correct": record.get("answer_correct"),
            "budget_exhausted_without_answer": record.get("budget_exhausted_without_answer"),
            "generated_tokens": server.get("eval_count"), "done_reason": server.get("done_reason"),
            "cached_input_tokens": server.get("prompt_eval_cached_count"), "ttfc_seconds": client.get("ttfc_seconds"),
            "end_to_end_seconds": client.get("end_to_end_seconds"), "elapsed_seconds": client.get("elapsed_seconds"),
            "visible_answer_file": record.get("visible_answer_file"),
        })
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = list(rows[0]) if rows else ["case", "status", "error"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"Chapter 03.5 DeepSeek compatibility ({report['status']})"]
    if report["error"]:
        lines.append(f"Stop reason: {report['error']}")
    for row in rows:
        lines.append(
            f"{row['case']} {row['endpoint']} think={row['think']}: {row['status']}, "
            f"native thinking={row['native_thinking_nonempty']}, inline tags={row['raw_thinking_tags_present']}, "
            f"visible answer={row['answer_produced']}, tokens={row['generated_tokens']}, "
            f"stop={row['done_reason']}, assessment={row['answer_assessment']}"
        )
        if row["error"]:
            lines.append(f"  Error: {row['error']}")
    lines.append("Experiment B is a usability demonstration at a different context and output budget.")
    (run_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_diagnostic(run_dir, config_path, *, allow_model_unload=False):
    report = {"experiment": "chapter03-deepseek-compatibility", "started_at": bench.timestamp(),
              "status": "failed", "error": None, "environment": bench.environment(), "requests": []}
    active = None
    try:
        config = load_config(config_path)
        config.update(allow_model_unload=allow_model_unload, issue_lead=ISSUE,
                      localhost_server=f"http://{bench.OLLAMA_ADDRESS}")
        bench.write_json(run_dir / "config.json", config)
        report["requests"] = plan_requests(config)
        bench.write_json(run_dir / "request-payloads.json", [
            {key: record[key] for key in ("id", "endpoint", "request")} for record in report["requests"]
        ])
        if not allow_model_unload:
            raise bench.BenchmarkError("Independent cases require explicit --allow-model-unload")
        initial = report["initial_snapshot"] = bench.resource_snapshot(
            report["requests"][0]["request"], before=True
        )
        version = report["ollama_version"] = initial["ollama_version"]["value"]
        digest = verify_installed(initial, config)
        show = bench.metadata_api("/api/show", {"model": config["model"]})
        bench.write_json(run_dir / "model-show.json", show)
        report["model_show"] = {
            "file": "model-show.json", "capabilities": show.get("capabilities"),
            "thinking_controls": show.get("thinking"),
        }
        if not version:
            raise bench.BenchmarkError("Ollama version could not be verified")
        for active in report["requests"]:
            measure_case(run_dir, active, config, digest)
        report["status"] = (
            "completed" if all(row["status"] == "completed" for row in report["requests"])
            else "completed_with_request_errors"
        )
    except (bench.BenchmarkError, OSError, ValueError) as exc:
        report["error"] = str(exc) if isinstance(exc, bench.BenchmarkError) else type(exc).__name__
        if active is not None:
            active["case_error"] = report["error"]
            if active["status"] == "preparing":
                active.update(status="precondition_failed", error=report["error"])
    except KeyboardInterrupt:
        report.update(status="interrupted", error="Interrupted by operator")
        if active is not None and active["status"] == "preparing":
            active["status"] = "interrupted"
    finally:
        report["finished_at"] = bench.timestamp()
        save_report(run_dir, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--allow-model-unload", action="store_true")
    args = parser.parse_args()
    bench.RESULTS.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z-")
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=bench.RESULTS))
    report = run_diagnostic(path, args.config, allow_model_unload=args.allow_model_unload)
    print(f"{report['status']}: benchmarks/results/{path.name}/")
    if report["error"]:
        print(report["error"])
    return {"completed": 0, "interrupted": 130}.get(report["status"], 1)


if __name__ == "__main__":
    raise SystemExit(main())
