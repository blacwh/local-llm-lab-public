"""Local Ollama embedding protocol for Chapter 05.2."""

import httpx
import numpy as np

MODEL = "qwen3-embedding:0.6b"
DIMENSION = 1024
BATCH_SIZE = 8
QUERY_PREFIX = (
    "Instruct: Given a software engineering question, retrieve relevant source code "
    "and documentation that answer the question.\nQuery: "
)


class RetrievalError(Exception):
    """Safe diagnostic without request content or server error bodies."""


class Ollama:
    def __init__(self, transport=None):
        self.client = httpx.Client(
            base_url="http://127.0.0.1:11434", timeout=httpx.Timeout(120, connect=5),
            trust_env=False, follow_redirects=False, transport=transport,
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.client.close()

    def _request(self, method, path, **kwargs):
        try:
            response = self.client.request(method, path, **kwargs)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError):
            raise RetrievalError("Local Ollama request failed or returned invalid JSON.") from None
        if not isinstance(data, dict) or "error" in data:
            raise RetrievalError("Invalid Ollama response.")
        return data

    def identity(self):
        models = self._request("GET", "/api/tags").get("models")
        if not isinstance(models, list):
            raise RetrievalError("Invalid Ollama model inventory.")
        matches = [m for m in models if isinstance(m, dict) and m.get("name") == MODEL]
        if len(matches) != 1:
            raise RetrievalError("Expected one local qwen3-embedding:0.6b model.")
        digest = matches[0].get("digest")
        if not isinstance(digest, str) or not digest.strip():
            raise RetrievalError("Cannot verify local model digest.")
        return digest

    def embed(self, inputs):
        data = self._request("POST", "/api/embed", json={
            "model": MODEL, "input": inputs, "truncate": False,
        })
        rows = data.get("embeddings")
        if data.get("model") != MODEL or not isinstance(rows, list) or len(rows) != len(inputs):
            raise RetrievalError("Unexpected embedding model or vector count.")
        for row in rows:
            if (not isinstance(row, list) or len(row) != DIMENSION
                    or any(type(value) not in (int, float) for value in row)):
                raise RetrievalError("Invalid embedding dimension or numeric type.")
        try:
            vectors = np.asarray(rows, dtype=np.float64)
        except OverflowError:
            raise RetrievalError("Invalid embedding magnitude.") from None
        with np.errstate(over="ignore", invalid="ignore"):
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 0).any():
            raise RetrievalError("Expected finite embeddings with nonzero norms.")
        return (vectors / norms).astype(np.float32)

    def query(self, question):
        if not question.strip():
            raise RetrievalError("Provide a nonempty question.")
        return self.embed([QUERY_PREFIX + question])[0]
