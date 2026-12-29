import json
import subprocess
import sys
from uuid import uuid4

import httpx
import pytest

import assistant
import gateway_client
import retrieval
import scanner
from api.schemas import ChatRequest
from embeddings import DIMENSION, MODEL, Ollama, RetrievalError


def frame(kind, **data):
    return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def done(status="completed", reason="stop", prompt_tokens=123):
    return frame("done", request_id=str(uuid4()), model="qwen3.5:9b", status=status,
                 finish_reason=reason, usage={"prompt_tokens": prompt_tokens, "generated_tokens": 7},
                 metrics={"ttfc_seconds": .2, "latency_seconds": 1.5, "decode_tokens_per_second": None})


class Stream(httpx.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def __iter__(self):
        for chunk in self.chunks:
            if isinstance(chunk, BaseException):
                raise chunk
            yield chunk

    def close(self):
        self.closed = True


def gateway(stream, requests):
    def handle(request):
        assert str(request.url) == "http://127.0.0.1:8000/v1/chat"
        assert request.method == "POST"
        body = ChatRequest.model_validate_json(request.content)
        assert body.model == "default" and body.stream and body.temperature == 0
        assert body.max_tokens == 1024 and len(request.content) <= 2560
        requests.append(request.content)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream; charset=utf-8"},
                              stream=stream)
    return httpx.MockTransport(handle)


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    (tmp_path / ".gitignore").write_text("scratch/\n")
    (tmp_path / "a.py").write_text("PRIVATE_SOURCE\n" * 200)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    return tmp_path


@pytest.fixture
def embedding():
    def handle(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": MODEL, "digest": "digest"}]})
        assert request.url.path == "/api/embed"
        inputs = json.loads(request.content)["input"]
        vector = [1] + [0] * (DIMENSION - 1)
        return httpx.Response(200, json={"model": MODEL, "embeddings": [vector] * len(inputs)})
    return httpx.MockTransport(handle)


@pytest.fixture
def index(repo, embedding):
    directory = repo / "scratch/index"
    with Ollama(embedding) as client:
        retrieval.build(repo, directory, client)
    return directory


def test_end_to_end(repo, embedding, index, capsys):
    def chunks():
        yield frame("thinking", text="HIDDEN")
        first = frame("delta", text="π visible ")
        split = first.index("π".encode()) + 1
        yield first[:split]
        yield first[split:]
        assert capsys.readouterr().out == "π visible "
        yield frame("delta", text="a.py:1-4 a.py:800-900 other.py:2")
        yield done()

    output = repo / "scratch/output"
    requests = []
    with scanner.private_output(repo, output) as dest:
        result = assistant.ask(repo, index, "SECRET_QUESTION", dest, embedding_transport=embedding,
                               gateway_transport=gateway(Stream(chunks()), requests))
    assert result["status"] == "completed" and result["finish_reason"] == "stop"
    assert result["usage"]["prompt_tokens"] == 123
    assert result["metrics"]["decode_tokens_per_second"] is None
    assert all(t >= 0 for t in result["application"].values())
    assert result["input_bytes"] == len(requests[0]) <= 2560
    assert (output / "request.json").read_bytes() == requests[0]
    assert b"PRIVATE_SOURCE" in requests[0]
    assert (output / "answer.txt").read_text().startswith("π visible")
    refs = json.loads((output / "references.json").read_text())
    assert len(refs["retrieved"]) == 5 and refs["supplied"]
    assert [c["check"] for c in refs["answer_citations"]] == [
        "supplied", "range unavailable", "file unavailable"]
    public = (output / "answer-summary.json").read_text()
    for value in ["SECRET_QUESTION", "PRIVATE_SOURCE", str(repo), "visible", "other.py", "a.py"]:
        assert value not in public
    assert "HIDDEN" not in capsys.readouterr().out + "".join(p.read_text() for p in output.iterdir())


def test_baseline(tmp_path):
    requests = []
    stream = Stream([frame("delta", text="Unknown"), done(prompt_tokens=None)])
    result = assistant.ask(tmp_path, None, retrieval.QUESTION, gateway_transport=gateway(stream, requests))
    assert result["mode"] == "baseline" and result["application"]["retrieval_seconds"] is None
    assert result["usage"]["prompt_tokens"] is None
    system, user = json.loads(requests[0])["messages"]
    assert "insufficient" in system["content"]
    assert json.loads(user["content"]) == {"question": retrieval.QUESTION}


@pytest.mark.parametrize("terminal,status", [
    (done("incomplete", "length"), "incomplete"),
    (frame("error", status=502, detail={"message": "HIDDEN"}), "failed"),
    (b"", "failed"), (b"event: done\ndata: {}", "failed"),
    (b"event: delta\ndata: bad\n\n", "failed"), (frame("done", status="completed"), "failed"),
    (frame("delta", text=42), "failed"), (done() + done(), "failed"),
    (done("completed", "length"), "failed"),
    (httpx.ReadTimeout("HIDDEN"), "failed"), (KeyboardInterrupt(), "cancelled"),
])
def test_partial_stream(repo, terminal, status, capsys):
    stream = Stream([frame("delta", text="partial"), terminal])
    output = repo / "scratch/private"
    with scanner.private_output(repo, output) as dest:
        result = assistant.ask(repo, None, "question", dest, gateway_transport=gateway(stream, []))
    assert stream.closed and result["status"] == status
    assert json.loads((output / "answer-summary.json").read_text()) == result
    assert (output / "answer.txt").read_text() == "partial"
    assert "HIDDEN" not in capsys.readouterr().out + str(result)
    if status == "incomplete":
        assert result["finish_reason"] == "length" and result["usage"]["generated_tokens"] == 7
    else:
        assert result["usage"]["prompt_tokens"] is None


@pytest.mark.parametrize("code", [None, 429, 503, 200])
def test_unavailable(repo, code, capsys):
    def handle(request):
        if code is None:
            raise httpx.ConnectError("HIDDEN")
        return httpx.Response(code, text="HIDDEN")
    result = assistant.ask(repo, None, "why", gateway_transport=httpx.MockTransport(handle))
    assert result["status"] == "failed" and "HIDDEN" not in capsys.readouterr().out


def test_no_answer(repo, index, embedding, capsys):
    requests = []
    stream = Stream([frame("thinking", text="HIDDEN"), done("no_answer", None)])
    result = assistant.ask(repo, index, "why", embedding_transport=embedding,
                           gateway_transport=gateway(stream, requests))
    assert result["status"] == "no_answer" and "HIDDEN" not in capsys.readouterr().out


def test_no_evidence(repo, embedding):
    (repo / ".gitignore").write_text("scratch/" + " " * 3000)
    (repo / "a.py").write_text("x" * 4000)
    index = repo / "scratch/index"
    with Ollama(embedding) as client:
        retrieval.build(repo, index, client)
    requests = []
    stream = Stream([frame("delta", text="Insufficient evidence"), done()])
    result = assistant.ask(repo, index, "why", embedding_transport=embedding,
                           gateway_transport=gateway(stream, requests))
    assert result["supplied_count"] == 0
    assert json.loads(json.loads(requests[0])["messages"][1]["content"])["evidence"] == []


def test_stale(repo, index, embedding):
    (repo / "a.py").write_text("different")
    with pytest.raises(RetrievalError, match="Stale"):
        assistant.ask(repo, index, "why", embedding_transport=embedding,
                      gateway_transport=httpx.MockTransport(lambda req: pytest.fail("unexpected call")))


def test_interactive(repo, monkeypatch):
    requests = []
    def generate(request, emit, transport):
        return original(request, emit, gateway(Stream([frame("delta", text="response"), done()]), requests))
    original = gateway_client.generate
    monkeypatch.setattr(gateway_client, "generate", generate)
    questions = iter(["first", "second", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(questions))
    output = repo / "scratch/questions"
    monkeypatch.setattr(sys, "argv", ["assistant", "--root", str(repo), "--no-retrieval",
                                      "--output-dir", str(output)])
    assert assistant.main() == 0
    assert len(requests) == 2 and b"first" not in requests[1] and b"response" not in requests[1]
    assert len(list(output.glob("question-*/answer-summary.json"))) == 2


def test_citations_check_supplied_union_and_gaps():
    sources = [{"path": "api/service.py", "start_line": start, "end_line": end}
               for start, end in [(8, 9), (1, 4), (5, 6)]]
    checks = assistant.citations(
        "At 10:42 see api/service.py#L3-L5 and api/service.py:3-8, "
        "api/service.py:9-8 and api/service.py:1-999999999.", sources)
    assert [c["check"] for c in checks] == [
        "supplied", "range unavailable", "range unavailable", "range unavailable"]


def test_empty_or_oversized_input_never_contacts_services(repo, index):
    def unexpected(request):
        pytest.fail("Unexpected request")
    transport = httpx.MockTransport(unexpected)
    for mode in (index, None):
        for query in ("  ", "π" * 1600):
            with pytest.raises(RetrievalError):
                assistant.ask(repo, mode, query, embedding_transport=transport, gateway_transport=transport)


def test_single_question_exit_code_and_private_output(repo, monkeypatch):
    requests = []
    original = gateway_client.generate

    def generate(request, emit, transport):
        stream = Stream([frame("delta", text="visible"), done("incomplete", "length")])
        return original(request, emit, gateway(stream, requests))

    monkeypatch.setattr(gateway_client, "generate", generate)
    output = repo / "scratch/single"
    monkeypatch.setattr(sys, "argv", ["assistant", "--root", str(repo), "--no-retrieval",
                                      "--query", retrieval.QUESTION, "--output-dir", str(output)])
    assert assistant.main() == 1
    assert (output / "request.json").stat().st_mode & 0o077 == 0
    assert output.stat().st_mode & 0o077 == 0
    with pytest.raises(SystemExit):
        assistant.main()
    assert len(requests) == 1
