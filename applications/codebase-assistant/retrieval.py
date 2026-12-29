"""Build and search a private repository index. No generation requests."""

import argparse
import io
import json
import os
import stat
import subprocess
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

import scanner
from embeddings import BATCH_SIZE, DIMENSION, MODEL, QUERY_PREFIX, Ollama, RetrievalError

QUESTION = "How does the gateway handle concurrent inference requests?"
CONFIG = {
    "version": 1, "model": MODEL, "dimension": DIMENSION,
    "scanner": {"chunk_size": 40, "overlap": 10,
                "max_file_bytes": scanner.FILE_LIMIT, "max_total_bytes": scanner.TOTAL_LIMIT},
    "document_input": "exact chunk text", "query_prefix": QUERY_PREFIX, "truncate": False,
}


def corpus(root):
    settings = CONFIG["scanner"]
    docs, excluded = scanner.scan(root, settings["max_file_bytes"], settings["max_total_bytes"])
    chunks = [c for doc in docs for c in scanner.chunks(
        doc, settings["chunk_size"], settings["overlap"])]
    if not chunks:
        raise RetrievalError("No indexable chunks.")
    rows = [{"chunk_id": c.chunk_id, "path": c.path, "start_line": c.start_line,
             "end_line": c.end_line, "content_hash": c.content_hash} for c in chunks]
    files = [(doc.path, doc.content_hash) for doc in docs]
    metadata = {"corpus_fingerprint": scanner.digest(json.dumps(files)), "rows": rows}
    counts = {"candidate_files": len(docs) + sum(excluded.values()),
              "included_files": len(docs), "source_lines": sum(d.line_count for d in docs),
              "indexed_chunks": len(chunks)}
    return chunks, metadata, counts


def write_json(dest, name, data):
    with scanner.create_file(dest, name) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_bytes(dest, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dest)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RetrievalError("Expected regular index files.")
        return stream.read()


def build(root, index, client, batch_size=BATCH_SIZE):
    if batch_size < 1:
        raise RetrievalError("Batch size must be positive.")
    start = perf_counter()
    chunks, metadata, counts = corpus(root)
    if index.exists():
        raise RetrievalError("Index already exists. Choose a fresh directory.")
    digest = client.identity()
    with scanner.private_output(root, index) as dest:
        matrix = np.empty((len(chunks), DIMENSION), dtype=np.float32)
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            matrix[i:i + len(batch)] = client.embed([c.text for c in batch])
        if client.identity() != digest:
            raise RetrievalError("Embedding model changed during construction.")
        if corpus(root)[1] != metadata:
            raise RetrievalError("Corpus changed during construction.")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        with os.fdopen(os.open("vectors.npy", flags, 0o600, dir_fd=dest), "wb") as stream:
            np.save(stream, matrix, allow_pickle=False)
        checksum = sha256(read_bytes(dest, "vectors.npy")).hexdigest()
        summary = {
            **counts, "model": MODEL, "dimension": DIMENSION, "batch_size": batch_size,
            "matrix_shape": list(matrix.shape), "matrix_dtype": str(matrix.dtype),
            "matrix_bytes": matrix.nbytes, "failed_chunks": 0, "skipped_chunks": 0,
            "build_seconds": perf_counter() - start,
            "completed_at": datetime.now().astimezone().isoformat(),
        }
        write_json(dest, "index-summary.json", summary)
        # A complete manifest is the commit point. Never reuse a failed directory.
        write_json(dest, "manifest.tmp", {
            **metadata, "config": CONFIG, "model_digest": digest, "matrix_sha256": checksum,
            "summary": summary,
        })
        os.rename("manifest.tmp", "manifest.json", src_dir_fd=dest, dst_dir_fd=dest)
    return summary


def load_index(root, index, client):
    if index.parent != root / "scratch":
        raise RetrievalError("Select an index directly under scratch/.")
    with scanner.directory(None, index.parts[1:]) as dest:
        if os.fstat(dest).st_mode & 0o077:
            raise RetrievalError("Index directory must be private.")
        manifest = json.loads(read_bytes(dest, "manifest.json"))
        summary = json.loads(read_bytes(dest, "index-summary.json"))
        data = read_bytes(dest, "vectors.npy")
    if (not isinstance(manifest, dict) or manifest.get("config") != CONFIG
            or not isinstance(summary, dict) or summary != manifest.get("summary")
            or sha256(data).hexdigest() != manifest.get("matrix_sha256")):
        raise RetrievalError("Incomplete, incompatible or damaged index.")
    _, metadata, counts = corpus(root)
    if any(manifest.get(key) != value for key, value in metadata.items()):
        raise RetrievalError("Stale corpus or misaligned index rows.")
    matrix = np.load(io.BytesIO(data), allow_pickle=False)
    if (not isinstance(matrix, np.ndarray) or matrix.dtype != np.float32
            or matrix.shape != (counts["indexed_chunks"], DIMENSION)
            or summary.get("indexed_chunks") != len(matrix)
            or not np.isfinite(matrix).all()
            or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)):
        raise RetrievalError("Invalid index shape, dtype or normalization.")
    digest = client.identity()
    if manifest.get("model_digest") != digest:
        raise RetrievalError("Stale embedding model identity.")
    return matrix, metadata, digest


def rank(matrix, query, k):
    if k <= 0 or not len(matrix):
        raise RetrievalError("Expected a positive K and a nonempty index.")
    if matrix.ndim != 2 or query.shape != (matrix.shape[1],):
        raise RetrievalError("Query dimension mismatch.")
    scores = matrix @ query
    # Stable ties preserve scanner path and line order.
    return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")[:k]]


def retrieve(root, client, question, k, matrix, metadata, digest):
    """Return ranked chunks from the same verified working-tree scan as their citations."""
    before = perf_counter()
    query = client.query(question)
    embedding_seconds = perf_counter() - before
    if client.identity() != digest:
        raise RetrievalError("Embedding model changed during search.")
    ranked = rank(matrix, query, k)
    chunks, current, _ = corpus(root)
    # This compares paths, inclusive ranges, IDs and SHA-256 hashes for every row.
    if current != metadata:
        raise RetrievalError("Sources changed during search.")
    results = []
    for i, score in ranked:
        path = chunks[i].path
        if not path.isprintable() or "\\" in path or ":" in path:
            raise RetrievalError("Unsafe display path in search results.")
        results.append((chunks[i], score))
    return results, embedding_seconds


def search(root, index, output, client, question, k=5):
    if not question.strip() or k <= 0:
        raise RetrievalError("Provide a nonempty question and positive K.")
    start = perf_counter()
    matrix, metadata, digest = load_index(root, index, client)
    with scanner.private_output(root, output) as dest:
        results, embedding_seconds = retrieve(root, client, question, k, matrix, metadata, digest)
        hits = [{"rank": position, "score": score, "path": chunk.path,
                 "start_line": chunk.start_line, "end_line": chunk.end_line,
                 "chunk_id": chunk.chunk_id}
                for position, (chunk, score) in enumerate(results, 1)]
        record = {"results": hits, "search_seconds": perf_counter() - start,
                  "query_embedding_seconds": embedding_seconds,
                  "completed_at": datetime.now().astimezone().isoformat()}
        if question == QUESTION:
            record["query"] = question
        write_json(dest, "retrieval-record.json", {
            **record, "model": MODEL, "model_digest": digest,
            "corpus_fingerprint": metadata["corpus_fingerprint"],
        })
        if question == QUESTION:
            public = [{key: value for key, value in hit.items() if key != "chunk_id"}
                      for hit in hits]
            write_json(dest, "retrieval-summary.json", {**record, "results": public})
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("build")
    find = commands.add_parser("search")
    for command in (create, find):
        command.add_argument("--root", required=True, type=os.path.abspath)
        command.add_argument("--index", required=True, type=os.path.abspath)
    create.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    find.add_argument("--query", required=True)
    find.add_argument("--top-k", type=int, default=5)
    find.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    root, index = Path(args.root), Path(args.index)
    try:
        with Ollama() as client:
            if args.command == "build":
                print(json.dumps(build(root, index, client, args.batch_size), indent=2))
            else:
                hits = search(root, index, args.output_dir, client, args.query, args.top_k)
                for hit in hits:
                    print(f"{hit['rank']}. {hit['score']:.6f} {hit['path']}:"
                          f"{hit['start_line']}-{hit['end_line']} {hit['chunk_id']}")
    except RetrievalError as exc:
        parser.error(str(exc))
    except (OSError, ValueError, EOFError, subprocess.CalledProcessError):
        parser.error("Check repository access, index integrity and fresh ignored output directory.")


if __name__ == "__main__":
    main()
