import asyncio
import json
import os

import httpx
import pytest

import patches
import runtime
import workspace as ws
from test_runtime import LIST, READ, response, tool

EDIT = {"path": "pricing.py", "old_text": "return subtotal_cents", "new_text": "return 2 * subtotal_cents"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(ws, "ROOT", tmp_path)
    ws.initialize()
    original = tmp_path / "scratch" / ws.FIXTURE
    before = snapshot(original)
    patches.initialize()
    path = tmp_path / "scratch" / patches.HOME
    yield path
    assert snapshot(original) == before
    for name in ("README.md", "test_pricing.py"):
        assert (path / "work" / name).read_text() == ws.FILES[name]


def snapshot(root):
    return {f.name: (f.stat().st_mtime_ns, f.read_bytes()) for f in root.iterdir() if f.is_file()}


def propose(**kwargs):
    return patches.patch_registry().dispatch("propose_patch", {**EDIT, **kwargs})


def proposal(**kwargs):
    return propose(**kwargs)["result"][0]["proposal_id"]


def validate(key):
    return patches.patch_registry().dispatch("validate_patch", {"proposal_id": key})


def test_isolation(home):
    with pytest.raises(FileExistsError):
        patches.initialize()
    before = snapshot(home / "work")
    key = proposal()
    assert key == proposal()
    assert validate(key)["result"] == [{"applicable": True, "syntax_valid": True, "functional": "unverified"}]
    assert snapshot(home / "work") == before
    record = patches.review(key)
    assert record["diff"].startswith("--- a/pricing.py\n+++ b/pricing.py")
    assert record["base_sha256"] == patches.sha(before["pricing.py"][1])
    assert all(record[k] == v for k, v in EDIT.items())
    assert (home / (key + ".json")).stat().st_mode & 0o777 == 0o600
    assert home.stat().st_mode & 0o777 == 0o700
    assert validate("0" * 24)["error"] == "unknown_proposal"
    assert validate("../x")["error"] == "invalid_arguments"


@pytest.mark.parametrize("change", [
    {"path": "README.md"}, {"path": "test_pricing.py"}, {"path": "../pricing.py"},
    {"path": "/pricing.py"}, {"path": "new.py"}, {"old_text": ""}, {"new_text": "  "},
    {"old_text": "subtotal_cents"}, {"old_text": "missing"}, {"new_text": EDIT["old_text"]},
    {"new_text": "x" * 513}, {"new_text": "\x1b"}, {"extra": 1}, {"old_text": 1},
])
def test_invalid(home, change):
    before = snapshot(home / "work")
    assert propose(**change)["status"] == "error"
    assert snapshot(home / "work") == before


def test_syntax(home):
    key = proposal(new_text="return (")
    assert validate(key)["result"][0]["syntax_valid"] is False
    record = patches.review(key)
    audit = patches.apply(key, "APPROVE " + record["approval_digest"])
    assert audit["error"] == "invalid_syntax"
    assert (home / "work/pricing.py").read_text() == ws.FILES["pricing.py"]


@pytest.mark.parametrize("kind", ["stale", "symlink", "hardlink", "fifo", "missing", "record"])
def test_recheck(home, kind):
    key = proposal()
    approval = "APPROVE " + patches.review(key)["approval_digest"]
    target = home / "work/pricing.py"
    if kind == "record":
        record = home / (key + ".json")
        record.write_bytes(record.read_bytes() + b" ")
    elif kind == "stale":
        target.write_text("# changed")
    else:
        target.unlink()
        if kind == "symlink":
            target.symlink_to(home / "work/README.md")
        elif kind == "hardlink":
            os.link(home / "work/README.md", target)
        elif kind == "fifo":
            os.mkfifo(target)
        assert propose()["status"] == "error"
    assert validate(key)["status"] == "error"
    assert patches.apply(key, approval)["status"] == "rejected"


def test_approval(home):
    key = proposal()
    target = home / "work/pricing.py"
    before = target.read_bytes()
    record = patches.review(key)
    for decision in ("", "DECLINE", "APPROVE " + key, "APPROVE " + "f" * 64):
        assert patches.apply(key, decision)["status"] == "rejected"
        assert target.read_bytes() == before
    token = "APPROVE " + record["approval_digest"]
    result = patches.apply(key, token)
    assert result["status"] == "applied" and result["approval"] == "approved"
    assert result["before_sha256"] == patches.sha(before)
    assert result["after_sha256"] == patches.sha(target.read_bytes())
    assert result["applied_diff"] == record["diff"]
    assert target.read_text() == before.decode().replace(EDIT["old_text"], EDIT["new_text"])
    assert patches.apply(key, token)["error"] == "stale_source"
    assert result in [json.loads(f.read_bytes()) for f in home.glob("*.application.json")]


def test_no_pipe_approval(home, monkeypatch):
    import io

    key = proposal()
    monkeypatch.setattr("sys.stdin", io.StringIO("APPROVE " + patches.review(key)["approval_digest"]))
    assert patches.main(["apply", key]) == 1
    assert (home / "work/pricing.py").read_text() == ws.FILES["pricing.py"]


def test_runtime(home):
    tools = patches.patch_registry()
    assert {d["name"] for d in tools.descriptions()} == {
        "propose_patch", "validate_patch", "list_files", "read_file", "search_code"}
    assert tools.dispatch("apply_patch", {})["error"] == "unknown_tool"
    with pytest.raises(ValueError):
        runtime.parse(tool("apply_patch"), patch=True)
    with pytest.raises(ValueError):
        runtime.parse(tool("propose_patch", **EDIT))
    actions = [LIST, READ, tool("read_file", path="test_pricing.py"), tool("propose_patch", **EDIT)]
    before = snapshot(home / "work")
    seen = []

    def handler(request):
        user = json.loads(json.loads(request.content)["messages"][1]["content"])
        i = len(seen)
        seen.append(user)
        if i < 4:
            return response(actions[i])
        result = user["history"][-1]["observation"]["result"][0]
        if i == 4:
            return response(tool("validate_patch", proposal_id=result["proposal_id"]))
        assert result["syntax_valid"] and result["functional"] == "unverified"
        return response('{"action":"finish","answer":"I applied it and tests passed"}')

    summary, steps, answer = asyncio.run(runtime.investigate(
        runtime.PATCH_TASK, transport=httpx.MockTransport(handler), patch=True))
    assert summary["stop_reason"] == "finish", steps
    assert summary["applied"] is False and len(summary["proposals"]) == 1
    assert "syntax valid" in answer and "tests passed" not in answer
    assert EDIT["new_text"] not in json.dumps([summary, steps])
    assert snapshot(home / "work") == before


def test_interactive_approval(home, monkeypatch, capsys):
    key = proposal()
    digest = patches.review(key)["approval_digest"]
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)

    def approve(prompt):
        shown = capsys.readouterr().out
        assert digest in shown and key in shown and "syntax_valid" in shown
        assert patches.review(key)["diff"] in shown
        return "APPROVE " + digest

    monkeypatch.setattr("builtins.input", approve)
    assert patches.main(["apply", key]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "applied"


def test_changed_during_approval(home, monkeypatch):
    key = proposal()
    digest = patches.review(key)["approval_digest"]
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    target = home / "work/pricing.py"

    def approve(prompt):
        target.write_text("# concurrent edit")
        return "APPROVE " + digest

    monkeypatch.setattr("builtins.input", approve)
    assert patches.main(["apply", key]) == 1
    assert target.read_text() == "# concurrent edit"


def test_overlapping_matches(home):
    (home / "work/pricing.py").write_text("aaa")
    assert propose(old_text="aa")["error"] == "match_not_unique"
