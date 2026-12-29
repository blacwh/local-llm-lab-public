import json
import subprocess
import sys
from hashlib import sha256

import httpx
import numpy as np
import pytest

import retrieval
from embeddings import DIMENSION, MODEL, Ollama, RetrievalError
from retrieval import QUESTION, build, load_index, rank, search


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    (tmp_path / ".gitignore").write_text("scratch/\n")
    (tmp_path / "a.py").write_bytes(b"private source\r\n" * 251)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    return tmp_path


def vector(x=3, y=4):
    return [x, y] + [0] * (DIMENSION - 2)


class Server:
    digest = "first"
    fail_at = None

    def __init__(self):
        self.batches = []

    def __call__(self, request):
        assert str(request.url).startswith("http://127.0.0.1:11434/api/")
        assert all(0 < t <= 120 for t in request.extensions["timeout"].values())
        if request.url.path == "/api/tags":
            assert request.method == "GET"
            return httpx.Response(200, json={"models": [{"name": MODEL, "digest": self.digest}]})
        assert request.method == "POST" and request.url.path == "/api/embed"
        body = json.loads(request.content)
        assert body == {"input": body["input"], "model": MODEL, "truncate": False}
        self.batches.append(body["input"])
        if self.fail_at == len(self.batches):
            return httpx.Response(500, text="private source")
        vectors = [vector(1, 0) if text.startswith("private") else vector()
                   for text in body["input"]]
        return httpx.Response(200, json={"model": MODEL, "embeddings": vectors})


@pytest.fixture
def server():
    return Server()


@pytest.fixture
def client(server):
    with Ollama(httpx.MockTransport(server)) as local:
        yield local


@pytest.fixture
def index(repo, client):
    path = repo / "scratch/index"
    build(repo, path, client)
    return path


def test_build_search(repo, index, client, server):
    assert [len(batch) for batch in server.batches] == [8, 2]
    assert server.batches[0][:2] == ["scratch/\n", "private source\r\n" * 40]
    matrix, metadata, digest = load_index(repo, index, client)
    rows = metadata["rows"]
    assert matrix.dtype == np.float32 and matrix.shape == (10, 1024)
    np.testing.assert_allclose(matrix[:, :2], [[.6, .8]] + [[1, 0]] * 9)
    assert rows[1]["path"] == "a.py" and rows[1]["start_line"] == 1
    assert rows[-1]["end_line"] == 251
    assert digest == "first"
    output = repo / "scratch/search"
    hits = search(repo, index, output, client, QUESTION)
    assert server.batches[-1] == [
        "Instruct: Given a software engineering question, retrieve relevant source code "
        "and documentation that answer the question.\nQuery: " + QUESTION]
    assert [hit["chunk_id"] for hit in hits] == [row["chunk_id"] for row in rows[:5]]
    assert hits[0]["score"] == pytest.approx(1)
    assert json.loads((output / "retrieval-record.json").read_text())["results"] == hits
    stats = json.loads((index / "index-summary.json").read_text())
    assert stats["candidate_files"] == stats["included_files"] == 2
    assert stats["indexed_chunks"] == 10 and stats["matrix_bytes"] == 40960
    assert stats["failed_chunks"] == stats["skipped_chunks"] == 0
    public = (output / "retrieval-summary.json").read_text()
    assert json.loads(public)["query"] == QUESTION
    for secret in ("private source", "chunk_id", "content_hash", "first", str(repo),
                   rows[0]["chunk_id"], rows[0]["content_hash"], "vectors"):
        assert secret not in public + json.dumps(stats)
    with pytest.raises(RetrievalError, match="exists"):
        build(repo, index, client)


@pytest.mark.parametrize("rows", [
    [], [vector(), vector()], [[1]], [vector(0, 0)], [vector(True)], [vector("1")],
    [vector(float("inf"))], [vector(float("nan"))], None,
])
def test_invalid_vectors(rows):
    def respond(request):
        return httpx.Response(200, content=json.dumps({"model": MODEL, "embeddings": rows}))
    with Ollama(httpx.MockTransport(respond)) as local, pytest.raises(RetrievalError):
        local.embed(["input"])


@pytest.mark.parametrize("status,content", [
    (302, ""), (503, "private source"), (200, "invalid JSON"), (200, "[]"),
    (200, '{"model":"another","embeddings":[]}'),
])
def test_bad_response(status, content):
    transport = httpx.MockTransport(lambda req: httpx.Response(status, text=content))
    with Ollama(transport) as local, pytest.raises(RetrievalError) as exc:
        local.query(QUESTION)
    assert "private source" not in str(exc.value)


def test_cosine():
    matrix = np.array([[0, 1], [-1, 0], [1, 0], [0, -1]], dtype=np.float32)
    query = np.array([1, 0], dtype=np.float32)
    assert rank(matrix, query, 8) == [(2, 1), (0, 0), (3, 0), (1, -1)]
    assert rank(matrix, query, 2) == [(2, 1), (0, 0)]
    for data, q, k in [(matrix[:0], query, 1), (matrix, query[:1], 1), (matrix, query, 0)]:
        with pytest.raises(RetrievalError):
            rank(data, q, k)


def test_stale(repo, index, client, server):
    server.digest = "second"
    with pytest.raises(RetrievalError, match="identity"):
        load_index(repo, index, client)
    server.digest = "first"
    (repo / "a.py").write_text("changed")
    with pytest.raises(RetrievalError, match="Stale"):
        load_index(repo, index, client)


def test_failure(repo, client, server):
    server.fail_at = 2
    path = repo / "scratch/index"
    with pytest.raises(RetrievalError):
        build(repo, path, client, batch_size=2)
    assert len(server.batches) == 2
    assert not (path / "manifest.json").exists()
    assert not (path / "index-summary.json").exists()
    with pytest.raises(FileNotFoundError):
        load_index(repo, path, client)


@pytest.mark.parametrize("damage", ["rows", "bytes", "shape", "norm", "dtype"])
def test_corruption(repo, index, client, damage):
    file = index / "manifest.json"
    manifest = json.loads(file.read_text())
    vectors = index / "vectors.npy"
    if damage == "rows":
        manifest["rows"].reverse()
    elif damage == "bytes":
        vectors.write_bytes(b"truncated")
    else:
        matrix = np.load(vectors, allow_pickle=False)
        if damage == "shape":
            matrix = matrix[:, :-1]
        elif damage == "norm":
            matrix[0] = 0
        else:
            matrix = matrix.astype(np.float64)
        np.save(vectors, matrix, allow_pickle=False)
        manifest["matrix_sha256"] = sha256(vectors.read_bytes()).hexdigest()
    file.write_text(json.dumps(manifest))
    with pytest.raises(RetrievalError):
        load_index(repo, index, client)


def test_invalid_search(repo, index, client):
    output = repo / "scratch/search"
    for query, k in [(" ", 5), (QUESTION, 0), (QUESTION, -1)]:
        with pytest.raises(RetrievalError):
            search(repo, index, output, client, query, k)
    search(repo, index, output, client, "custom question")
    assert not (output / "retrieval-summary.json").exists()


def test_cli(repo, server, monkeypatch, capsys):
    monkeypatch.setattr(retrieval, "Ollama", lambda: Ollama(httpx.MockTransport(server)))
    args = ["--root", str(repo), "--index", str(repo / "scratch/index")]
    monkeypatch.setattr(sys, "argv", ["retrieval", "build", *args])
    retrieval.main()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["retrieval", "search", *args, "--query", QUESTION,
                                      "--output-dir", str(repo / "scratch/search")])
    retrieval.main()
    text = capsys.readouterr().out
    assert len(text.splitlines()) == 5 and "a.py:1-40" in text
    assert str(repo) not in text and "private source" not in text


def test_timeout():
    def timeout(request):
        raise httpx.ReadTimeout("private detail")
    with Ollama(httpx.MockTransport(timeout)) as local, pytest.raises(RetrievalError) as exc:
        local.embed(["private source"])
    assert "private" not in str(exc.value)


def test_missing_digest(repo, client, server):
    server.digest = None
    with pytest.raises(RetrievalError, match="digest"):
        build(repo, repo / "scratch/index", client)
    assert not server.batches


def test_mid_build_change(repo, client, server, monkeypatch):
    original = client.embed

    def replace_model(inputs):
        server.digest = "changed"
        return original(inputs)

    monkeypatch.setattr(client, "embed", replace_model)
    path = repo / "scratch/index"
    with pytest.raises(RetrievalError, match="changed"):
        build(repo, path, client)
    assert not (path / "manifest.json").exists()


def test_mid_search_change(repo, index, client, monkeypatch):
    original = client.query

    def change_source(question):
        (repo / "a.py").write_text("new input")
        return original(question)

    monkeypatch.setattr(client, "query", change_source)
    output = repo / "scratch/search"
    with pytest.raises(RetrievalError, match="changed"):
        search(repo, index, output, client, QUESTION)
    assert not (output / "retrieval-summary.json").exists()


def test_empty_corpus(repo, client, server):
    (repo / "a.py").write_bytes(b"")
    (repo / ".gitignore").write_bytes(b"")
    with pytest.raises(RetrievalError, match="No indexable"):
        build(repo, repo / "scratch/index", client)
    assert not server.batches
