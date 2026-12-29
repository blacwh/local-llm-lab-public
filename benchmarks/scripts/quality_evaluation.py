"""Collect and assess the three Chapter 03.4 tasks without executing model code."""

import argparse
import csv
import hashlib
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path

if __package__:
    from . import model_comparison as comparison
else:
    import model_comparison as comparison

bench = comparison.bench
TASKS = ("code_understanding", "code_generation", "structured_output")
CHECKLIST = {
    "mutable_default_argument": "Identifies the mutable default set.",
    "persistence_across_calls": "Explains that IDs added during one call persist into later calls that omit seen.",
    "correct_independent_implementation": "Creates per-call state and keeps the first job per ID in input order.",
}
CASES = [
    {"id": "empty", "input": [], "expected": []},
    {"id": "single", "input": [[2, 5]], "expected": [[2, 5]]},
    {"id": "overlap", "input": [[1, 4], [3, 6], [8, 9]], "expected": [[1, 6], [8, 9]]},
    {"id": "unsorted", "input": [[8, 10], [2, 4], [1, 3]], "expected": [[1, 4], [8, 10]]},
    {"id": "nested", "input": [[1, 10], [2, 3], [4, 8]], "expected": [[1, 10]]},
    {"id": "endpoints_and_adjacency", "input": [[1, 3], [3, 5], [6, 8]], "expected": [[1, 5], [6, 8]]},
    {"id": "input_immutability", "input": [[9, 11], [1, 4], [2, 8]], "expected": [[1, 8], [9, 11]]},
]
REFERENCE = {"ticket_id": "API-042", "service": "payments", "http_status": 503,
             "priority": "high", "status": "open", "team": "platform", "assignee": None}


def load_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    expected_request = {**comparison.REQUEST, "options": {
        **comparison.REQUEST["options"], "num_predict": 2048,
    }}
    if (
        not isinstance(config, dict)
        or set(config) != {"experiment", "models", "warmup_prompt", "prompts", "request",
                           "request_timeout_seconds", "concurrent_requests", "resource_guards",
                           "vram_stabilization"}
        or config["experiment"] != "chapter03-quality-evaluation" or config["models"] != comparison.MODELS
        or config["request"] != expected_request or config["request"].get("think") is not False
        or config["resource_guards"] != comparison.GUARDS
        or type(config["concurrent_requests"]) is not int or config["concurrent_requests"] != 1
        or type(config["request_timeout_seconds"]) is not int or config["request_timeout_seconds"] <= 0
        or not isinstance(config["prompts"], list) or len(config["prompts"]) != len(TASKS)
        or any(not isinstance(text, str) or not text.strip()
               for text in [config["warmup_prompt"], *config["prompts"]])
    ):
        raise bench.BenchmarkError("Invalid quality evaluation configuration")
    config["vram_stabilization"] = bench.vram_settings(config["vram_stabilization"])
    return config


def validate_json_answer(answer):
    duplicates = []

    def read_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                duplicates.append(key)
            result[key] = value
        return result

    def reject_constant(_):
        raise ValueError("Nonstandard JSON constant")

    try:
        data = json.loads(answer, object_pairs_hook=read_object, parse_constant=reject_constant)
    except ValueError:
        return {"parse_success": False, "schema_valid": None, "values_correct": None}
    if not isinstance(data, dict):
        return {"parse_success": True, "schema_valid": False, "values_correct": False}
    field_types = {
        key: key in data and (type(data[key]) is type(value) if key != "assignee"
                              else data[key] is None or type(data[key]) is str)
        for key, value in REFERENCE.items()
    }
    values = {key: field_types[key] and data[key] == value for key, value in REFERENCE.items()}
    return {
        "parse_success": True,
        "schema_valid": not duplicates and data.keys() == REFERENCE.keys() and all(field_types.values()),
        "values_correct": not duplicates and all(values.values()),
        "duplicates": sorted(set(duplicates)), "missing_keys": sorted(REFERENCE.keys() - data.keys()),
        "extra_keys": sorted(data.keys() - REFERENCE.keys()), "field_types_valid": field_types,
        "field_values_correct": values,
    }


def extract_candidate(answer):
    match = re.fullmatch(r"\s*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```\s*", answer, re.I | re.S)
    return (match.group(1) + "\n", "single_markdown_fence") if match else (answer, "verbatim")


def save_evaluation(run_dir, report, config):
    prompts = config["prompts"] if config is not None else []
    bench.write_json(run_dir / "tasks.json", {
        "prompts": dict(zip(TASKS, prompts)), "code_understanding": CHECKLIST,
        "code_generation": {"tests_file": "task-2-tests.json", "expected_case_count": 7},
        "structured_output": REFERENCE,
    })
    bench.write_json(run_dir / "task-2-tests.json", CASES)
    rows, checklist, candidates, validations = [], [], [], []
    for model in report["models"]:
        requests = {r["prompt_id"]: r for r in model["requests"] if r["phase"] == "measurement"}
        for index, task in enumerate(TASKS, 1):
            record = requests.get(index, {})
            server, client = record.get("server", {}), record.get("client", {})
            status = record.get("status", "not_reached")
            answer = client.get("response_text", "")
            has_answer = bool(answer.strip())
            answer_file = None
            if "client" in record:
                answer_file = f"{record['id']}-visible.txt"
                (run_dir / answer_file).write_text(answer, encoding="utf-8")
            row = {
                "model": model["spec"]["tag"], "task": task, "request_id": record.get("id"),
                "status": status, "visible_answer_file": answer_file, "has_visible_answer": has_answer,
                "budget_exhausted_without_visible_answer": not has_answer and (
                    server.get("done_reason") == "length" or server.get("eval_count") == 2048
                ),
                "generated_tokens": server.get("eval_count"), "stop_reason": server.get("done_reason"),
                "thinking_behavior": record.get("thinking_behavior"),
                "end_to_end_seconds": client.get("end_to_end_seconds"), "evaluation_status": "pending",
                "json_parse_success": None, "json_schema_valid": None, "json_values_correct": None,
            }
            completed = status == "completed"
            if index == 1:
                checklist.append({
                    "model": row["model"], "request_id": row["request_id"], "answer": answer_file,
                    "status": "pending_manual_review" if completed else "unavailable",
                    "points": dict.fromkeys(CHECKLIST), "total_out_of_3": None, "review_notes": "",
                })
                row["evaluation_status"] = checklist[-1]["status"]
            elif index == 2:
                if has_answer:
                    code, extraction = extract_candidate(answer)
                    name = f"{record['id']}-untrusted-code.txt"
                    raw = code.encode("utf-8")
                    (run_dir / name).write_bytes(raw)
                    candidates.append({
                        "model": row["model"], "request_id": record["id"], "candidate": name,
                        "sha256": hashlib.sha256(raw).hexdigest(), "extraction": extraction,
                        "status": "pending_approval" if completed else "incomplete",
                    })
                row["evaluation_status"] = "pending_approval" if completed and has_answer else "unavailable"
            else:
                result = validate_json_answer(answer) if completed else {
                    "parse_success": None, "schema_valid": None, "values_correct": None,
                }
                validations.append({"model": row["model"], "request_id": row["request_id"], **result})
                row.update(json_parse_success=result["parse_success"], json_schema_valid=result["schema_valid"],
                           json_values_correct=result["values_correct"],
                           evaluation_status="validated" if completed else "unavailable")
            rows.append(row)
    bench.write_json(run_dir / "task-1-review.json", {"criteria": CHECKLIST, "reviews": checklist})
    bench.write_json(run_dir / "task-2-candidates.json", candidates)
    bench.write_json(run_dir / "task-3-validation.json", validations)
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"Chapter 03.4 quality evaluation ({report['status']})"]
    if report["error"]:
        lines.append(f"Stop reason: {report['error']}")
    for row in rows:
        lines.append(
            f"{row['model']} {row['task']}: {row['status']}, {row['evaluation_status']}, "
            f"tokens={row['generated_tokens']}, stop={row['stop_reason']}, "
            f"thinking={row['thinking_behavior']}, latency={row['end_to_end_seconds']} s"
        )
        if row["task"] == "structured_output":
            lines.append(
                f"  JSON parse={row['json_parse_success']}, schema={row['json_schema_valid']}, "
                f"values={row['json_values_correct']}"
            )
        if row["budget_exhausted_without_visible_answer"]:
            lines.append("  Output budget exhausted without a visible answer.")
    (run_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_quality(run_dir, config_path, *, allow_model_unload=False):
    report = {
        "experiment": "chapter03-quality-evaluation", "started_at": bench.timestamp(), "status": "failed",
        "error": None, "environment": bench.environment(),
        "models": [{"spec": spec, "status": "not_reached", "requests": []} for spec in comparison.MODELS],
    }
    config = model = None
    try:
        config = load_config(config_path)
        config.update(allow_model_unload=allow_model_unload, warmup_num_predict=64,
                      endpoint=f"http://{bench.OLLAMA_ADDRESS}{bench.GENERATE_PATH}")
        bench.write_json(run_dir / "config.json", config)
        if not allow_model_unload:
            raise bench.BenchmarkError("Quality evaluation requires explicit --allow-model-unload")
        for index, model in enumerate(report["models"], 1):
            model["status"] = "running"
            comparison.compare_model(run_dir, index, model, config, warmup_token_cap=64)
        report["status"] = "completed"
    except (bench.BenchmarkError, OSError, ValueError) as exc:
        report["error"] = str(exc) if isinstance(exc, bench.BenchmarkError) else type(exc).__name__
        if model is not None:
            model.update(status="failed", error=report["error"])
    except KeyboardInterrupt:
        report.update(status="interrupted", error="Interrupted by operator")
        if model is not None:
            model.update(status="interrupted", error=report["error"])
    finally:
        report["finished_at"] = bench.timestamp()
        bench.write_json(run_dir / "results.json", report)
        save_evaluation(run_dir, report, config)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--allow-model-unload", action="store_true")
    args = parser.parse_args()
    bench.RESULTS.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z-")
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=bench.RESULTS))
    report = run_quality(path, args.config, allow_model_unload=args.allow_model_unload)
    print(f"{report['status']}: benchmarks/results/{path.name}/")
    if report["error"]:
        print(report["error"])
    return {"completed": 0, "failed": 1, "interrupted": 130}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
