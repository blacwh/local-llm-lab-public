"""Independent read-only questions against the local Chapter 04 gateway."""

import argparse
import os
import re
import subprocess
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from time import perf_counter

import context
import gateway_client
import retrieval
import scanner
from embeddings import Ollama, RetrievalError

BASE = (
    "Answer the question. No repository evidence is available. Explicitly acknowledge "
    "insufficient repository-specific knowledge. Do not invent files, citations, "
    "symbols or behavior. Distinguish general guidance from verified facts."
)
CITATION = re.compile(
    r"(?<![\w./-])(?=[\w./-]*[a-zA-Z_])([\w./-]+)(?::|#)L?([0-9]{1,9})(?:[-–]L?([0-9]{1,9}))?(?![\w-])"
)


def citations(answer, supplied):
    checks = []
    for match in CITATION.finditer(answer):
        path, first, last = match.groups()
        start, end = int(first), int(last or first)
        ranges = [s for s in supplied if s["path"] == path]
        available = {line for s in ranges for line in range(s["start_line"], s["end_line"] + 1)}
        valid = (0 < start <= end and end - start < len(available)
                 and all(line in available for line in range(start, end + 1)))
        result = "supplied" if valid else ("range unavailable" if ranges else "file unavailable")
        checks.append({"citation": match[0], "check": result})
    return checks


def prepare(root, index, question, embedding_transport, frozen_index=None):
    budget = context.Budget()
    results = []
    retrieval_seconds = None
    if index is not None:
        context.check_question(question, budget, stream=True)
        start = perf_counter()
        with Ollama(embedding_transport) as client:
            matrix, metadata, digest = frozen_index or retrieval.load_index(root, index, client)
            results, _ = retrieval.retrieve(root, client, question, 5, matrix, metadata, digest)
        retrieval_seconds = perf_counter() - start

    start = perf_counter()
    if index is None:
        request = context.compact({
            "model": "default", "stream": True, "temperature": 0, "max_tokens": budget.output_tokens,
            "messages": [{"role": "system", "content": BASE},
                         {"role": "user", "content": context.compact({"question": question})}],
        })
        if not question.strip() or len(request.encode()) > budget.input_budget_bytes:
            raise RetrievalError("Empty or oversized baseline question.")
        supplied = []
    else:
        request, info = context.construct(question, results, budget, stream=True)
        supplied = [s for s in info["sources"] if "citation" in s]
    times = {"retrieval_seconds": retrieval_seconds, "context_seconds": perf_counter() - start}
    retrieved = [{"rank": rank, "score": score, "path": c.path,
                  "start_line": c.start_line, "end_line": c.end_line}
                 for rank, (c, score) in enumerate(results, 1)]
    return request, retrieved, supplied, times


def display(text):
    # Do not let generated escape sequences control the operator's terminal.
    return "".join(c for c in text if c.isprintable() or c in "\n\t")


def report(summary, supplied, checks):
    print("\n\nGeneration status", summary["status"], "·", summary["finish_reason"] or "unavailable")
    if summary["error"]:
        print(summary["error"])
    print("Supplied sources")
    for source in supplied:
        print(" ", source["citation"])
    if not supplied:
        print("  none")
    print("Recognized answer citations")
    for check in checks:
        print(" ", display(check["citation"]), "·", check["check"])
    if not checks:
        print("  none")
    print("Serialized input", summary["input_bytes"], "UTF-8 bytes")
    for group in ("usage", "metrics", "application"):
        for key, value in summary[group].items():
            print(key, "unavailable" if value is None else value)


def ask(root, index, question, dest=None, *, embedding_transport=None, gateway_transport=None,
        frozen_index=None, expected_model=None):
    start = perf_counter()
    request, retrieved, supplied, times = prepare(root, index, question, embedding_transport, frozen_index)
    if dest is not None:
        with scanner.create_file(dest, "request.json") as stream:
            stream.write(request)
    if index is not None and not supplied:
        print("No source lines fit. Requesting an insufficient-evidence response.")
    parts = []

    def emit(text):
        parts.append(text)
        print(display(text), end="", flush=True)

    summary = {
        "mode": "rag" if index is not None else "baseline",
        "created_at": datetime.now().astimezone().isoformat(),
        "model_alias": "default", "temperature": 0, "max_tokens": context.Budget.output_tokens,
        "input_bytes": len(request.encode()), "input_budget_bytes": context.Budget.input_budget_bytes,
        "retrieved_count": len(retrieved), "supplied_count": len(supplied),
        "finish_reason": None, "error": None,
        "usage": {"prompt_tokens": None, "generated_tokens": None},
        "metrics": {"ttfc_seconds": None, "latency_seconds": None, "decode_tokens_per_second": None},
    }
    try:
        done = gateway_client.generate(request, emit, gateway_transport)
    except gateway_client.StreamError as exc:
        summary.update(status="failed", error=str(exc))
    except KeyboardInterrupt:
        summary.update(status="cancelled", error="Cancelled by operator")
    else:
        summary.update(done.model_dump(include={"status", "finish_reason", "usage", "metrics"}))
        if expected_model is not None:
            summary["model_match"] = done.model == expected_model

    answer = "".join(parts)
    checks = citations(answer, supplied)
    times["end_to_end_seconds"] = perf_counter() - start
    summary.update(application=times, recognized_citations=len(checks),
                   unsupported_citations=sum(c["check"] != "supplied" for c in checks))
    if dest is not None:
        with scanner.create_file(dest, "answer.txt") as stream:
            stream.write(answer)
        retrieval.write_json(dest, "references.json", {
            "retrieved": retrieved, "supplied": supplied, "answer_citations": checks,
        })
        retrieval.write_json(dest, "answer-summary.json", summary)
    report(summary, supplied, checks)
    return summary


def run(args, dest):
    number = 0
    while True:
        if args.query is None:
            try:
                question = input("Question (exit to quit)> ")
            except EOFError:
                return 0
            if question.strip().lower() == "exit":
                return 0
            if not question.strip():
                continue
        else:
            question = args.query
        number += 1
        folder = nullcontext(dest)
        if dest is not None and args.query is None:
            name = f"question-{number:04d}"
            os.mkdir(name, 0o700, dir_fd=dest)
            folder = scanner.directory(dest, [name])
        try:
            with folder as output:
                summary = ask(args.root, args.index, question, output)
        except RetrievalError as exc:
            print(str(exc))
            if args.query is not None:
                return 1
            continue
        if summary["status"] == "cancelled":
            return 130
        if args.query is not None:
            return 0 if summary["status"] == "completed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--index", type=Path)
    mode.add_argument("--no-retrieval", action="store_true")
    parser.add_argument("--query", help="omit to enter the independent question loop")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    args.root = Path(os.path.abspath(args.root))
    if args.index is not None:
        args.index = Path(os.path.abspath(args.index))
    output = scanner.private_output(args.root, args.output_dir) if args.output_dir else nullcontext()
    try:
        with output as dest:
            return run(args, dest)
    except KeyboardInterrupt:
        print("\nCancelled by operator")
        return 130
    except (OSError, ValueError, EOFError, subprocess.CalledProcessError):
        parser.error("Check repository access, index integrity and fresh ignored output directory.")


if __name__ == "__main__":
    raise SystemExit(main())
