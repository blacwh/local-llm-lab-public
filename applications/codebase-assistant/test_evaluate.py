import csv
import json
import subprocess
from uuid import uuid4

import httpx
import pytest

import evaluate
import retrieval
from embeddings import DIMENSION, MODEL, Ollama, RetrievalError


def event(kind, **data):
    return f"event: {kind}\ndata: {json.dumps(data)}\n\n"


class Services:
    quantization = "Q4_K_M"
    returned_model = "qwen3.5:9b"
    failures = False
    change_source = False

    def __init__(self, root):
        self.root = root
        self.output = root / "scratch/eval"
        self.index = root / "scratch/index"
        self.requests = []
        self.embeddings = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": MODEL, "digest": "embed-digest"},
                {"name": "qwen3.5:9b", "digest": "generation-digest",
                 "details": {"quantization_level": self.quantization}},
            ]})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=[{"alias": "default", "model": "qwen3.5:9b",
                                              "context": 4096, "max_output": 2048,
                                              "think": False, "available": True}])
        if request.url.path == "/api/embed":
            inputs = json.loads(request.content)["input"]
            self.embeddings.extend(inputs)
            return httpx.Response(200, json={"model": MODEL,
                                             "embeddings": [[1] * DIMENSION] * len(inputs)})
        assert request.url.path == "/v1/chat" and request.method == "POST"
        assert (self.output / "manual-review.json").is_file()
        self.requests.append(json.loads(request.content))
        n = len(self.requests)
        if self.change_source:
            (self.root / "code.py").write_text("changed")
        if self.failures and n == 1:
            return httpx.Response(429, text="PRIVATE_ERROR")
        partial = self.failures and n == 2
        body = event("thinking", text="HIDDEN") + event("delta", text=f"Output {n} code.py:1-2")
        body += event("done", request_id=str(uuid4()), model=self.returned_model,
                      status="incomplete" if partial else "completed",
                      finish_reason="length" if partial else "stop",
                      usage={"prompt_tokens": 100 + n, "generated_tokens": 9},
                      metrics={"latency_seconds": 1.0, "ttfc_seconds": .25,
                               "decode_tokens_per_second": None})
        return httpx.Response(200, content=body, headers={"Content-Type": "text/event-stream"})

    def run(self):
        return evaluate.evaluate(self.root, self.index, self.output,
                                 embedding_transport=self.transport, gateway_transport=self.transport)


@pytest.fixture
def services(tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    (tmp_path / ".gitignore").write_text("scratch/\n")
    (tmp_path / "code.py").write_text("PRIVATE_SOURCE\n" * 180)
    (tmp_path / evaluate.GUIDE.name).write_bytes(evaluate.GUIDE.read_bytes())
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    mock = Services(tmp_path)
    with Ollama(mock.transport) as client:
        stats = retrieval.build(tmp_path, mock.index, client)
    assert stats["included_files"] == 2
    mock.embeddings.clear()
    return mock


def test_schedule_and_frozen_index(services, monkeypatch):
    loaded = []
    load = retrieval.load_index

    def capture(*args):
        loaded.append(load(*args))
        return loaded[-1]

    monkeypatch.setattr(retrieval, "load_index", capture)
    summary = services.run()
    assert len(loaded) == 1 and not loaded[0][0].flags.writeable
    assert summary["generation_attempts"] == len(services.requests) == 10
    assert summary["status_counts"] == {"completed": 10}
    assert len(services.embeddings) == 5
    expected = ["Q1-baseline", "Q1-rag", "Q2-rag", "Q2-baseline", "Q3-baseline",
                "Q3-rag", "Q4-rag", "Q4-baseline", "Q5-baseline", "Q5-rag"]
    assert [row["id"] for row in summary["results"]] == expected
    guide = json.loads(evaluate.GUIDE.read_text())
    for i, req in enumerate(services.requests):
        assert req["model"] == "default" and req["max_tokens"] == 1024
        assert req["temperature"] == 0 and req["stream"] is True
        system, user = req["messages"]
        data = json.loads(user["content"])
        assert data["question"] == evaluate.QUESTIONS[i // 2]
        rag = expected[i].endswith("-rag")
        assert ("evidence" in data) == rag
        assert summary["results"][i]["retrieved_count"] == (5 if rag else 0)
        assert all(fact not in json.dumps(req) for ref in guide["reference_facts"].values()
                   for fact in ref["facts"])
        assert "rubric" not in json.dumps(req)
        folder = services.output / expected[i]
        assert json.loads((folder / "request.json").read_text()) == req
        refs = json.loads((folder / "references.json").read_text())
        assert bool(refs["supplied"]) == rag and len(refs["answer_citations"]) == 1


def test_failures_and_pending_review(services):
    services.failures = True
    summary = services.run()
    assert len(services.requests) == 10
    assert summary["status_counts"] == {"failed": 1, "incomplete": 1, "completed": 8}
    folder = services.output
    assert json.loads((folder / "evaluation-summary.json").read_text()) == summary
    with (folder / "evaluation-results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10 and rows[0]["prompt_tokens"] == "unavailable"
    assert rows[1]["finish_reason"] == "length" and rows[1]["prompt_tokens"] == "102"
    answers = json.loads((folder / "visible-answers.json").read_text())
    assert answers[0]["answer"] == "" and answers[1]["answer"].startswith("Output 2")
    assert "HIDDEN" not in json.dumps(answers)
    for secret in ("PRIVATE_SOURCE", "PRIVATE_ERROR", "HIDDEN", "Output 2", "generation-digest"):
        assert secret not in json.dumps(summary) + json.dumps(rows)
    review = json.loads((folder / "manual-review.json").read_text())
    assert len(review["reviews"]) == 10
    for row in review["reviews"]:
        assert row["review_status"] == "pending" and not row["approved_for_sharing"]
        assert all(row[key] is None for key in ("correctness", "completeness", "specificity",
                                                "citation_support", "citation_validity",
                                                "unsupported_factual_claims", "uncertainty_appropriate"))


def test_offline_sharing(services):
    services.run()
    output = services.root / "scratch/share"
    with pytest.raises(RetrievalError):
        evaluate.share_reviewed(services.root, services.output, output)
    sheet = services.output / "manual-review.json"
    review = json.loads(sheet.read_text())
    review["reviews"][1].update(review_status="reviewed", approved_for_sharing=True)
    sheet.write_text(json.dumps(review))
    evaluate.share_reviewed(services.root, services.output, output)
    assert sorted(p.name for p in output.iterdir()) == [
        "evaluation-results.csv", "evaluation-summary.json", "reviewed-answers.json"]
    assert [a["id"] for a in json.loads((output / "reviewed-answers.json").read_text())] == ["Q1-rag"]
    assert len(services.requests) == 10


def test_corpus_change_preserves_partial_run(services):
    services.change_source = True
    summary = services.run()
    assert summary["generation_attempts"] == len(services.requests) == 1
    assert summary["status_counts"] == {"completed": 1, "preparation_failed": 1, "not_run": 8}
    assert summary["stop_reason"] and (services.output / "Q1-baseline/answer.txt").exists()


def test_wrong_policy_blocks_generation(services):
    services.quantization = "Q8_0"
    with pytest.raises(RetrievalError):
        services.run()
    assert not services.requests


def test_model_change_invalidates_schedule(services):
    services.returned_model = "wrong"
    result = services.run()
    assert result["results"][0]["model_match"] is False
    assert result["stop_reason"] and len(services.requests) == 1


def test_stale_preflight(services):
    (services.root / "code.py").write_text("changed")
    with pytest.raises(RetrievalError, match="Stale"):
        services.run()
    assert not services.requests and not services.output.exists()
