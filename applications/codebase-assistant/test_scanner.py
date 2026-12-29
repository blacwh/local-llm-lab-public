import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from scanner import Document, chunks, scan


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", root], check=True)
    return root


def track(repo, files):
    for name, data in files.items():
        path = repo / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    subprocess.run(["git", "add", "-f", "."], cwd=repo, check=True)


def test_inventory(repo):
    allowed = ["a.py", "b.js", "c.ts", "d.md", "e.json", "f.yaml", "g.toml",
               "h.sh", "Makefile", ".gitignore"]
    excluded = [
        ".env", ".env.example", "prod.env.json", "credentials.json",
        "api-secret.yaml", "private_key.py", "id_rsa", ".aws/config",
        "node_modules/a.js", ".venv/a.py", "__pycache__/a.py", "scratch/a.md",
        "datasets/x.json", "benchmarks/results/run/results.json", "dist/a.js",
        "weights/config.json", "screenshots/a.md", "build/file.ts", "file.zip",
        "a.gguf", "photo.png", "key.pem",
    ]
    track(repo, {name: b"" for name in allowed + excluded})
    (repo / "a.py").write_bytes(b"raise Exception()\r\n")
    (repo / "untracked.py").touch()
    docs, reasons = scan(repo)
    assert [doc.path for doc in docs] == sorted(allowed)
    assert sum(reasons.values()) == len(excluded)
    doc = next(doc for doc in docs if doc.path == "a.py")
    assert doc.text == "raise Exception()\r\n"
    assert doc.line_count == 1
    assert doc.content_hash == sha256(doc.text.encode()).hexdigest()


def test_limits_and_rejections(repo):
    track(repo, {"a.py": b"12345", "b.md": b"1234", "c.md": b"12",
                 "d.md": b"\xff", "e.py": b"\0", "f.py": b"", "g.md": b"1"})
    (repo / "f.py").unlink()
    docs, reasons = scan(repo, max_file_bytes=4, max_total_bytes=5)
    assert [doc.path for doc in docs] == ["b.md", "g.md"]
    assert reasons == {"file_limit": 1, "total_limit": 1, "invalid_utf8": 1,
                       "binary": 1, "unreadable": 1}


def test_boundaries(repo, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_bytes(b"outside")
    (repo / "link.py").symlink_to(outside)
    track(repo, {"dir/outside.py": b"", "swap.py": b""})
    (repo / "dir").rename(repo / "old")
    (repo / "dir").symlink_to(tmp_path)
    (repo / "swap.py").unlink()
    (repo / "swap.py").symlink_to(outside)
    assert scan(repo) == ([], {"symlink": 3})
    for root in (repo / "old", repo / "dir", tmp_path):
        with pytest.raises((ValueError, OSError)):
            scan(root)


@pytest.mark.parametrize("count,ranges", [
    (0, []), (1, [(1, 1)]), (40, [(1, 40)]),
    (70, [(1, 40), (31, 70)]), (71, [(1, 40), (31, 70), (61, 71)]),
])
def test_windows(count, ranges):
    lines = [f"{i}π\r\n" for i in range(count)]
    if lines:
        lines[-1] = "end"
    doc = Document("a.md", "Markdown", "".join(lines))
    result = list(chunks(doc))
    assert [(c.start_line, c.end_line) for c in result] == ranges
    assert result == list(chunks(doc))
    assert len({c.chunk_id for c in result}) == len(result)
    for c in result:
        assert c.path == doc.path
        assert c.text == "".join(lines[c.start_line - 1:c.end_line])
        assert c.content_hash == sha256(c.text.encode()).hexdigest()


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (2, -1), (2, 2), (2, 3)])
def test_invalid_windows(size, overlap):
    with pytest.raises(ValueError):
        list(chunks(Document("a.py", "Python", ""), size, overlap))


def run_cli(repo, output):
    return subprocess.run(
        [sys.executable, "-m", "scanner", "--root", str(repo), "--chunk-size", "2",
         "--overlap", "1", "--output-dir", str(output)],
        cwd=Path(__file__).parent, text=True, capture_output=True,
    )


def test_cli(repo):
    track(repo, {".gitignore": b"scratch/\n", "a.md": b"private-data\nx\ny",
                 "secret-name.json": b"private-data"})
    output = repo / "scratch/run"
    result = run_cli(repo, output)
    assert result.returncode == 0, result.stderr
    summary = (output / "scan-summary.json").read_text()
    rows = (output / "chunk-metadata.jsonl").read_text()
    for value in ("private-data", "secret-name", str(repo)):
        assert value not in summary + rows + result.stdout
    assert "a.md" not in summary
    assert json.loads(summary)["total_chunks"] == 3
    metadata = [json.loads(line) for line in rows.splitlines()]
    assert [row["path"] for row in metadata] == [".gitignore", "a.md", "a.md"]
    assert all(set(row) == {"chunk_id", "path", "start_line", "end_line",
                            "content_hash"} for row in metadata)
    assert output.stat().st_mode & 0o077 == 0
    assert run_cli(repo, output).returncode != 0


def test_output_boundary(repo, tmp_path):
    track(repo, {".gitignore": b"scratch/\n"})
    (repo / "scratch").symlink_to(tmp_path)
    assert run_cli(repo, repo / "scratch/run").returncode != 0
    assert not (tmp_path / "run").exists()


def test_empty_summary_and_invalid_limits(repo):
    from scanner import summarize

    docs, reasons = scan(repo)
    summary = summarize(docs, reasons, 40, 10)
    assert summary["total_chunks"] == summary["total_lines"] == 0
    assert summary["chunk_lines"] == dict.fromkeys(["min", "mean", "max"])
    for limits in [(0, 1), (1, -1)]:
        with pytest.raises(ValueError):
            scan(repo, *limits)


def test_repeatable_export_and_stats(repo):
    track(repo, {".gitignore": b"scratch/\n", "z.ts": b"x\ry\rz\r", "a.py": b""})
    first, second = repo / "scratch/one", repo / "scratch/two"
    for dest in (first, second):
        assert run_cli(repo, dest).returncode == 0
    for name in ("scan-summary.json", "chunk-metadata.jsonl"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    summary = json.loads((first / "scan-summary.json").read_text())
    assert summary["chunk_lines"] == {"min": 1, "max": 2, "mean": 1.67}
    assert summary["total_lines"] == 4
    assert summary["included_files"] == 3


def test_private_export_only(repo, tmp_path):
    track(repo, {".gitignore": b"!scratch/\n!scratch/run/\n"})
    for output in (tmp_path / "run", repo / "scratch/run"):
        assert run_cli(repo, output).returncode != 0
        assert not output.exists()


def test_no_overlap_and_repeated_lines():
    doc = Document("a.py", "Python", "x\nx\nx\n")
    result = list(chunks(doc, 1, 0))
    assert len({c.chunk_id for c in result}) == 3
    assert "".join(c.text for c in result) == doc.text


def test_summary_only(repo):
    track(repo, {"main.py": b"raise RuntimeError('never execute')\n"})
    result = subprocess.run(
        [sys.executable, "-B", "-m", "scanner", "--root", str(repo)],
        cwd=Path(__file__).parent, text=True, capture_output=True, check=True,
    )
    assert "Included by language: Python=1" in result.stdout
    assert "Total chunks: 1" in result.stdout
    assert "never execute" not in result.stdout
    assert not (repo / "scratch").exists()
