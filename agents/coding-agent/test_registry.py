import json
import os

import pytest

import workspace
from registry import Arguments, Limits, Registry, Tool, encode, registry
from verify import main


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "ROOT", tmp_path)
    workspace.initialize()
    return tmp_path / "scratch" / workspace.FIXTURE


def snapshot(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
            for p in root.rglob("*")}


def test_setup_and_reads(root):
    before = snapshot(root)
    assert (root / ".git").is_dir()
    with pytest.raises(FileExistsError):
        workspace.initialize()
    tools = registry()
    assert tools.dispatch("list_files", {})["result"] == ["README.md", "pricing.py", "test_pricing.py"]
    rows = tools.dispatch("read_file", {"path": "pricing.py", "start": 2, "end": 3})["result"]
    assert [r["line"] for r in rows] == [2, 3]
    assert rows[-1]["text"] == "    return subtotal_cents + discount_cents"
    assert tools.dispatch("search_code", {"query": " + "})["result"] == rows[-1:]
    assert tools.dispatch("search_code", {"query": ".*"})["result"] == []
    assert snapshot(root) == before


def test_registration(root):
    tools = Registry()
    denied = Tool("write", "Disabled", Arguments, lambda *a: pytest.fail(), "write")
    tools.register(denied)
    with pytest.raises(ValueError):
        tools.register(denied)
    assert tools.dispatch("write", {})["error"] == "permission_denied"
    descriptions = registry().descriptions()
    assert [d["name"] for d in descriptions] == ["list_files", "read_file", "search_code"]
    assert "handler" not in json.dumps(descriptions)
    assert all(d["parameters"]["additionalProperties"] is False for d in descriptions)


@pytest.mark.parametrize("name,args", [
    ("list_files", {"extra": True}), ("list_files", []), ("read_file", {}),
    ("read_file", {"path": 1}), ("read_file", {"path": "pricing.py", "start": True}),
    ("read_file", {"path": "pricing.py", "end": "1"}),
    ("read_file", {"path": "pricing.py", "start": 0}),
    ("read_file", {"path": "pricing.py", "start": 2, "end": 1}),
    ("search_code", {"query": ""}), ("search_code", {"query": 5}),
])
def test_validation(root, name, args):
    assert registry().dispatch(name, args)["error"] in ("invalid_arguments", "invalid_range")


@pytest.mark.parametrize("path", ["../pricing.py", "/etc/passwd", "C:\\file", ".env",
                                  "credentials.py", "private.key", ".git/config", "image.png"])
def test_paths(root, path):
    (root / "credentials.py").write_text("secret-value")
    tools = registry()
    assert tools.dispatch("read_file", {"path": path})["error"] == "path_denied"
    assert tools.dispatch("search_code", {"query": "secret-value"})["result"] == []


@pytest.mark.parametrize("kind", ["symlink", "fifo", "hardlink", "nul", "utf8"])
def test_unsafe_files(root, kind):
    path = root / "pricing.py"
    path.unlink()
    outside = root.parent / "outside"
    outside.write_text("secret-value")
    if kind == "symlink":
        path.symlink_to(outside)
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "hardlink":
        os.link(outside, path)
    else:
        path.write_bytes(b"\0" if kind == "nul" else b"\xff")
    for name, args in [("read_file", {"path": path.name}), ("search_code", {"query": "secret"}),
                       ("list_files", {})]:
        result = registry().dispatch(name, args)
        assert result["status"] == "error" and result["result"] is None
        assert result["error"] in ("invalid_text", "unsafe_file")
        assert "secret" not in json.dumps(result)


def test_workspace(root):
    (root / ".fixture").write_text("invalid")
    assert registry().dispatch("list_files", {})["error"] == "invalid_fixture"
    root.rename(root.parent / "moved")
    root.symlink_to(root.parent / "moved")
    assert registry().dispatch("list_files", {})["error"] == "workspace_unavailable"


def test_limits(root):
    assert registry(Limits(file_bytes=10)).dispatch("list_files", {})["error"] == "file_too_large"
    result = registry(Limits(results=1)).dispatch("search_code", {"query": "discount"})
    assert result["metadata"] == {"count": 1, "truncated": True}
    (root / "pricing.py").write_text("猫" * 30)
    result = registry(Limits(output_bytes=90)).dispatch("read_file", {"path": "pricing.py"})
    assert result["metadata"] == {"count": 0, "truncated": True}
    assert len(encode(result["result"])) <= 90
    with pytest.raises(ValueError):
        Limits(results=0)


def test_cli(root, capsys):
    assert main(["call", "search_code", '{"query":"subtotal_cents"}', "--summary"]) == 0
    result = json.loads(capsys.readouterr().out)
    trace = workspace.ROOT / result["summary"]
    assert trace.stat().st_mode & 0o077 == 0
    assert set(json.loads(trace.read_text())) == {"tool", "status", "metadata", "error", "duration_seconds"}
    assert "subtotal_cents" not in trace.read_text()
    assert main(["call", "/private/path", "{}"]) == 1
    failure = json.loads(capsys.readouterr().out)
    assert failure["error"] == "unknown_tool" and failure["duration_seconds"] >= 0
    assert "/private" not in str(failure)
    for bad in ["{", '{"query":"a","query":"b"}']:
        assert main(["call", "search_code", bad]) == 1
        assert json.loads(capsys.readouterr().out)["error"] == "invalid_arguments"
