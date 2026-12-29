"""One sequential, fixed ten-request comparison. Semantic review is manual."""

import argparse
import csv
import json
import os
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx

import assistant
import retrieval
import scanner
from embeddings import MODEL, Ollama, RetrievalError

QUESTIONS = (
    retrieval.QUESTION,
    "What happens if a client requests an unknown model alias or exceeds the allowed output token budget?",
    "What is the difference between the gateway's health and readiness endpoints?",
    "How does the gateway report an upstream error before and after SSE streaming begins?",
    "Does the gateway persist conversation history between requests? How should a client maintain a conversation?",
)
GENERATOR = "qwen3.5:9b"
GUIDE = Path(__file__).with_name("evaluation-review.txt")


def schedule():
    cases = []
    for number, question in enumerate(QUESTIONS, 1):
        modes = ("baseline", "rag") if number % 2 else ("rag", "baseline")
        for mode in modes:
            cases.append({"order": len(cases) + 1, "id": f"Q{number}-{mode}",
                          "question": question, "condition": mode})
    return cases


def review_sheet(cases):
    guide = json.loads(GUIDE.read_text(encoding="utf-8"))
    guide["reviews"] = [
        {**case, "review_status": "pending", "correctness": None, "specificity": None,
         "completeness": None, "unsupported_factual_claims": None, "uncertainty_appropriate": None,
         "citation_validity": None, "citation_support": None, "notes": "",
         "approved_for_sharing": False}
        for case in cases
    ]
    return guide


def generation_identity(embedding_transport, gateway_transport):
    """Inspect local inventories only. No chat requests or warm-up."""
    with httpx.Client(trust_env=False, timeout=10, transport=gateway_transport) as gateway:
        response = gateway.get("http://127.0.0.1:8000/v1/models")
        response.raise_for_status()
        policies = response.json()
    with httpx.Client(trust_env=False, timeout=10, transport=embedding_transport) as ollama:
        response = ollama.get("http://127.0.0.1:11434/api/tags")
        response.raise_for_status()
        models = response.json()["models"]
    defaults = [p for p in policies if p.get("alias") == "default"]
    models = [m for m in models if m.get("name") == GENERATOR]
    if (len(defaults) != 1 or defaults[0].get("model") != GENERATOR
            or defaults[0].get("context") != 4096 or defaults[0].get("think") is not False
            or defaults[0].get("available") is not True or defaults[0]["max_output"] < 1024
            or len(models) != 1 or models[0]["details"].get("quantization_level") != "Q4_K_M"
            or not models[0].get("digest")):
        raise RetrievalError("Expected installed default qwen3.5:9b Q4_K_M policy.")
    return models[0]["digest"]


def snapshot(root, index, embedding_transport, gateway_transport):
    with Ollama(embedding_transport) as client:
        frozen = retrieval.load_index(root, index, client)
    matrix, metadata, embedding_digest = frozen
    matrix.flags.writeable = False
    identity = {
        "model_digest": generation_identity(embedding_transport, gateway_transport),
        "embedding_digest": embedding_digest, "corpus_fingerprint": metadata["corpus_fingerprint"],
        "indexed_chunks": len(matrix),
    }
    return frozen, identity


def flatten(case, result):
    return {
        **case, "created_at": result.get("created_at"), "status": result["status"],
        "model_match": result.get("model_match"),
        "finish_reason": result.get("finish_reason"), "error": result.get("error"),
        **{key: result.get(key) for key in ("input_bytes", "retrieved_count", "supplied_count",
                                             "recognized_citations", "unsupported_citations")},
        "prompt_tokens": result.get("usage", {}).get("prompt_tokens"),
        "generated_tokens": result.get("usage", {}).get("generated_tokens"),
        **{key: result.get("metrics", {}).get(key) for key in (
            "ttfc_seconds", "latency_seconds", "decode_tokens_per_second")},
        **{key: result.get("application", {}).get(key) for key in (
            "retrieval_seconds", "context_seconds", "end_to_end_seconds")},
    }


def export(dest, cases, results, answers, identity, stop):
    rows = [flatten(case, results.get(case["id"], {"status": "not_run"})) for case in cases]
    with scanner.create_file(dest, "evaluation-results.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "unavailable" if v is None else v for k, v in row.items()})
    retrieval.write_json(dest, "visible-answers.json", answers)
    summary = {
        "finished_at": datetime.now().astimezone().isoformat(), "model": GENERATOR,
        "quantization": "Q4_K_M", "alias": "default", "context": 4096, "temperature": 0,
        "max_tokens": 1024, "embedding_model": MODEL, "top_k": 5, "input_budget_bytes": 2560,
        "indexed_chunks": identity["indexed_chunks"], "scheduled": len(cases),
        "generation_attempts": len(answers), "stop_reason": stop,
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "manual_review": "pending", "latency": "descriptive only", "results": rows,
    }
    retrieval.write_json(dest, "evaluation-summary.json", summary)
    return summary


def evaluate(root, index, output, *, embedding_transport=None, gateway_transport=None):
    cases = schedule()
    sheet = review_sheet(cases)
    frozen, identity = snapshot(root, index, embedding_transport, gateway_transport)
    results, answers = {}, []
    stop = None
    with scanner.private_output(root, output) as dest:
        retrieval.write_json(dest, "manual-review.json", sheet)
        retrieval.write_json(dest, "run-identity.json", identity)
        for case in cases:
            name = case["id"]
            print(f"\n[{case['order']}/10] {name}  {case['question']}", flush=True)
            rag = case["condition"] == "rag"
            try:
                if retrieval.corpus(root)[1] != frozen[1]:
                    raise RetrievalError("Corpus changed during evaluation.")
                os.mkdir(name, 0o700, dir_fd=dest)
                with scanner.directory(dest, [name]) as folder:
                    result = assistant.ask(
                        root, index if rag else None, case["question"], folder,
                        embedding_transport=embedding_transport, gateway_transport=gateway_transport,
                        frozen_index=frozen if rag else None, expected_model=GENERATOR,
                    )
                    results[name] = result
                    answer = retrieval.read_bytes(folder, "answer.txt").decode("utf-8")
                    answers.append({**case, "status": result["status"], "answer": answer})
                if result.get("model_match") is False:
                    stop = "Gateway returned an unexpected generation model."
                    break
                if result["status"] == "cancelled":
                    stop = "Cancelled by operator"
                    break
            except (OSError, subprocess.CalledProcessError):
                stop = "Repository or private evidence I/O failed."
                results.setdefault(name, {"status": "interrupted", "error": stop})
                break
            except (RetrievalError, KeyboardInterrupt) as exc:
                stop = str(exc) if isinstance(exc, RetrievalError) else "Cancelled by operator"
                results[name] = {"status": "preparation_failed", "error": stop}
                break
        if stop is None:
            try:
                if retrieval.corpus(root)[1] != frozen[1]:
                    stop = "Corpus changed during evaluation."
                elif generation_identity(embedding_transport, gateway_transport) != identity["model_digest"]:
                    stop = "Generation model changed during evaluation."
            except (RetrievalError, httpx.HTTPError, KeyError, ValueError, TypeError,
                    AttributeError, OSError, subprocess.CalledProcessError):
                stop = "Final identity check unavailable."
        return export(dest, cases, results, answers, identity, stop)


def share_reviewed(root, run, output):
    """Prepare local copies only. Never contact a service or copy the private tree."""
    if run.parent != root / "scratch":
        raise RetrievalError("Select an evaluation directory directly under scratch/.")
    with scanner.directory(None, run.parts[1:]) as source:
        sheet = json.loads(retrieval.read_bytes(source, "manual-review.json"))
        approved = {r["id"] for r in sheet["reviews"]
                    if r["approved_for_sharing"] is True and r["review_status"] in
                    ("reviewed", "unscorable")}
        answers = json.loads(retrieval.read_bytes(source, "visible-answers.json"))
        reviewed = [a for a in answers if a["id"] in approved]
        if not reviewed:
            raise RetrievalError("No reviewed answers approved for sharing.")
        with scanner.private_output(root, output) as dest:
            for name in ("evaluation-summary.json", "evaluation-results.csv"):
                with scanner.create_file(dest, name) as stream:
                    stream.write(retrieval.read_bytes(source, name).decode("utf-8"))
            retrieval.write_json(dest, "reviewed-answers.json", reviewed)
    print("Approved answers copied locally", len(reviewed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--index", help="run the ten-request schedule with this index")
    mode.add_argument("--reviewed-run", help="offline export of approved answers and summaries")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        root = Path(os.path.abspath(args.root))
        if args.reviewed_run:
            share_reviewed(root, Path(os.path.abspath(args.reviewed_run)), args.output_dir)
            return 0
        summary = evaluate(root, Path(os.path.abspath(args.index)), args.output_dir)
    except RetrievalError as exc:
        parser.error(str(exc))
    except (httpx.HTTPError, OSError, ValueError, EOFError, KeyError, TypeError, AttributeError,
            subprocess.CalledProcessError):
        parser.error("Check local services, model inventories, index and fresh output path.")
    print("Generation attempts", summary["generation_attempts"])
    print("Statuses", summary["status_counts"])
    if summary["stop_reason"]:
        print(summary["stop_reason"])
    return int(bool(summary["stop_reason"]) or summary["status_counts"].get("completed") != 10)


if __name__ == "__main__":
    raise SystemExit(main())
