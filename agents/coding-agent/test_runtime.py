import asyncio
import json
import sys
from uuid import uuid4

import httpx
import pytest

import runtime
import workspace
from api.schemas import ChatRequest
from runtime import Limits, TASK, investigate, parse


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "ROOT", tmp_path)
    workspace.initialize()
    return tmp_path / "scratch" / workspace.FIXTURE


def tool(name, **arguments):
    return json.dumps(dict(action=name, arguments=arguments))


LIST = tool("list_files")
READ = tool("read_file", path="pricing.py")
FINISH = '{"action":"finish","answer":"private diagnosis"}'


def response(content, status="completed"):
    return httpx.Response(200, json={
        "request_id": str(uuid4()), "model": "qwen3.5:9b", "content": content,
        "reasoning": "private reasoning", "status": status,
        "finish_reason": "stop" if status == "completed" else "length",
        "usage": {"prompt_tokens": 300, "generated_tokens": 22},
        "metrics": {"latency_seconds": 1.1, "ttfc_seconds": None, "decode_tokens_per_second": 25},
    })


def run(*actions, task=TASK, **limits):
    requests = []

    def handler(request):
        assert str(request.url) == runtime.URL
        body = ChatRequest.model_validate_json(request.content)
        assert body.model == "default" and body.max_tokens == 512
        assert body.temperature == 0 and not body.stream
        assert len(request.content) <= runtime.INPUT_LIMIT
        requests.append(json.loads(body.messages[1].content))
        action = actions[len(requests) - 1]
        return response(action) if isinstance(action, str) else action

    result = asyncio.run(investigate(task, Limits(**limits), httpx.MockTransport(handler)))
    return *result, requests


@pytest.mark.parametrize("content", [
    '{"action":"tool","tool":"list_files","arguments":{}}',
    '{"action":"finish","arguments":{}}', tool("unknown"), tool("LIST_FILES"),
    tool("write_file", path="pricing.py"), "```json\n" + LIST + "\n```",
    LIST + LIST, LIST + " trailing", "[" + LIST + "]", "null",
    '{"action":"finish","answer":" "}', '{"action":"finish","answer":"x","extra":1}',
    '{"action":"tool","arguments":[],"tool":"read_file"}',
    '{"action":"finish","action":"finish","answer":"x"}',
    '{"action":"other"}', '{"action":"tool","tool":"x","arguments":{"x":NaN}}',
    '{"action":"tool","tool":"x","arguments":{"x":1e999}}',
])
def test_invalid(content):
    with pytest.raises(ValueError):
        parse(content)


def test_investigation(root):
    def snapshot():
        return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                for p in root.rglob("*")}

    before = snapshot()
    summary, steps, answer, requests = run(LIST, READ, tool("read_file", path="test_pricing.py"), FINISH)
    assert summary["stop_reason"] == "finish", steps
    assert answer == "private diagnosis"
    assert summary["inspected"]["pricing.py"] == [1, 2, 3]
    assert summary["inspected"]["test_pricing.py"] == list(range(1, 16))
    assert requests[0] == {"task": TASK, "history": []}
    assert requests[2]["history"][1]["observation"]["result"]["pricing.py"]["3"].strip().startswith("return")
    assert len(requests[-1]["history"]) == 3
    assert steps[0]["usage"]["prompt_tokens"] == 300
    assert steps[0]["metrics"]["ttfc_seconds"] is None
    assert snapshot() == before


def test_no_forced_sequence(root):
    summary, steps, _, _ = run(FINISH)
    assert summary["inspected"] == {} and summary["review"] == "pending"
    assert len(steps) == 1
    _, steps, _, _ = run(tool("search_code", query=" + "), FINISH)
    assert steps[0]["locations"] == {"pricing.py": [3]}


def test_correction(root):
    summary, steps, _, requests = run("bad", READ, "bad")
    assert summary["stop_reason"] == "invalid_action"
    assert [s["correction"] for s in steps] == [False, True, False]
    assert "correction" in requests[1]
    assert run("bad", FINISH)[0]["stop_reason"] == "finish"
    assert run("bad", requests=1)[0]["stop_reason"] == "step_limit"


def test_denied(root):
    summary, steps, _, requests = run(tool("read_file", path="../x"),
                                      tool("read_file", path="pricing.py", start=True), FINISH)
    assert [s["error"] for s in steps[:-1]] == ["path_denied", "invalid_arguments"]
    assert requests[1]["history"][0]["observation"] == {"error": "path_denied"}
    assert summary["inspected"] == {}


def test_limits(root):
    assert run(READ, READ)[0]["stop_reason"] == "stalled"
    assert run(READ, requests=1)[0]["stop_reason"] == "step_limit"
    assert run(task="猫" * 1100)[0]["stop_reason"] == "context_limit"
    summary, steps, _, _ = run(READ, input_bytes=1300)
    assert summary["stop_reason"] == "context_limit" and len(steps) == 1
    assert summary["inspected"] == {} and not steps[0]["forwarded"]
    for kwargs in ({"requests": 9}, {"seconds": 121}, {"input_bytes": 3073}, {"timeout": 0}):
        with pytest.raises(ValueError):
            Limits(**kwargs)


@pytest.mark.parametrize("response_value,reason", [
    (response(READ, "incomplete"), "incomplete_generation"),
    (response(READ, "no_answer"), "incomplete_generation"),
    (httpx.Response(429), "http_error"),
    (httpx.Response(200, json={}), "invalid_response"),
])
def test_gateway_failures(root, response_value, reason):
    summary, steps, answer, _ = run(response_value)
    assert summary["stop_reason"] == reason and answer is None
    assert len(steps) == 1 and steps[0]["action"] is None


@pytest.mark.parametrize("reason", ["cancelled", "gateway_unavailable", "deadline", "request_timeout"])
def test_interrupt(root, reason):
    async def handler(request):
        if reason == "cancelled":
            raise asyncio.CancelledError
        if reason == "gateway_unavailable":
            raise httpx.ConnectError("private")
        await asyncio.sleep(5)

    limits = Limits(seconds=0.05) if reason == "deadline" else Limits(timeout=0.02)
    summary, steps, answer = asyncio.run(investigate(limits=limits, transport=httpx.MockTransport(handler)))
    assert summary["stop_reason"] == reason
    assert answer is None and len(steps) == 1


def test_export(root, monkeypatch, capsys):
    actions = iter([tool("search_code", query="subtotal_cents"), tool("read_file", path="/private"),
                    tool("sensitive-tool"), FINISH])
    transport = httpx.MockTransport(lambda request: response(next(actions)))
    monkeypatch.setattr(runtime, "investigate", lambda task, limits, **kw: investigate(task, limits, transport, **kw))
    monkeypatch.setattr(sys, "argv", ["runtime", "--task", "private task"])
    assert runtime.main() == 0
    output = workspace.ROOT / capsys.readouterr().out.strip()
    assert output.stat().st_mode & 0o077 == 0
    assert json.loads((output / "agent-summary.json").read_text())["protocol_version"] == 2
    assert json.loads((output / "final-answer.json").read_text())["answer"] == "private diagnosis"
    for name in ["agent-summary.json", "agent-trace.json"]:
        text = (output / name).read_text()
        assert all(s not in text for s in ["private", "subtotal_cents", "sensitive-tool", "return ", str(root)])

def test_eight_requests_including_correction(root):
    actions = [tool("read_file", path="test_pricing.py", start=i, end=i) for i in range(1, 8)]
    summary, steps, _, _ = run("invalid", *actions)
    assert summary["stop_reason"] == "step_limit"
    assert len(steps) == 8 and steps[1]["correction"]
    assert not steps[-1]["forwarded"]


def test_argument_correction_counts(root):
    invalid = tool("read_file", path="pricing.py", end=False)
    summary, steps, _, _ = run(invalid, "invalid")
    assert summary["stop_reason"] == "invalid_action"
    assert steps[1]["correction"]


def diagnostic_run(monkeypatch, capsys, *contents):
    actions = iter(contents)
    transport = httpx.MockTransport(lambda request: response(next(actions)))
    monkeypatch.setattr(runtime, "investigate", lambda task, limits, **kw: investigate(task, limits, transport, **kw))
    monkeypatch.setattr(sys, "argv", ["runtime"])
    code = runtime.main()
    captured = capsys.readouterr()
    return code, workspace.ROOT / captured.out.strip(), captured.err


@pytest.mark.parametrize("content,stage,exception", [
    ("  🐍 private\n" + LIST, "json_decode", "JSONDecodeError"),
    ('{"action":"private","action":"tool","tool":"list_files","arguments":{}}', "json_decode", "ValueError"),
    ('{"private":1e999}', "serialization_encoding", "ValueError"),
    ('{"private":"\\ud800"}', "serialization_encoding", "UnicodeEncodeError"),
    ('{"action":"tool","tool":"list_files","arguments":[],"private":true}', "action_schema", "ValidationError"),
])
def test_private_rejections(root, monkeypatch, capsys, content, stage, exception):
    monkeypatch.setattr(runtime, "record_tool", lambda *args: pytest.fail("Unexpected tool"))
    code, output, stderr = diagnostic_run(monkeypatch, capsys, content, content)
    assert code == 1 and not stderr
    path = output / "invalid-actions.json"
    assert path.stat().st_mode & 0o777 == 0o600
    assert "private reasoning" not in path.read_text()
    records = json.loads(path.read_text())
    assert [(d["request"], d["correction"]) for d in records] == [(1, False), (2, True)]
    for record in records:
        assert record["visible_content"] == record["parser_input"] == content
        assert record["stage"] == stage and record["exception_class"] == exception
        with pytest.raises(ValueError) as caught:
            parse(content)
        assert record["exception_message"] == str(caught.value)
        if exception == "JSONDecodeError":
            assert record["json_position"] == {"offset": 2, "line": 1, "column": 3}
        else:
            assert record["json_position"] is None
        if stage == "action_schema":
            assert ["Call", "arguments"] in record["schema_locations"]
        else:
            assert record["schema_locations"] == []
    trace = (output / "agent-trace.json").read_text()
    summary = (output / "agent-summary.json").read_text()
    assert json.loads(summary)["stop_reason"] == "invalid_action"
    first, second = json.loads(trace)
    assert first["input_bytes"] < second["input_bytes"] <= runtime.INPUT_LIMIT
    assert all(s not in trace + summary for s in ["private", exception, stage, "parser_input"])


def test_diagnostics_only_on_failure(root, monkeypatch, capsys):
    code, output, _ = diagnostic_run(monkeypatch, capsys, READ, FINISH)
    assert code == 0 and not (output / "invalid-actions.json").exists()
    code, output, _ = diagnostic_run(monkeypatch, capsys, LIST + " trailing", FINISH)
    assert code == 0
    assert len(json.loads((output / "invalid-actions.json").read_text())) == 1
    assert json.loads((output / "agent-summary.json").read_text())["inspected"] == {}


@pytest.mark.parametrize("failure", ["capture", "export"])
def test_logging_failure(root, monkeypatch, capsys, failure):
    original = workspace.create_file

    def fail(*args):
        raise OSError("sensitive detail")

    def write(fd, name, data):
        if name == "invalid-actions.json":
            fail()
        original(fd, name, data)

    if failure == "capture":
        monkeypatch.setattr(runtime, "diagnostic", fail)
    else:
        monkeypatch.setattr(workspace, "create_file", write)
    monkeypatch.setattr(type(runtime.registry()), "dispatch", lambda *args: pytest.fail("Dispatched"))
    code, output, stderr = diagnostic_run(monkeypatch, capsys, LIST + LIST, LIST + LIST)
    assert code == 1 and "failed" in stderr and "sensitive" not in stderr
    summary = json.loads((output / "agent-summary.json").read_text())
    assert summary["stop_reason"] == "invalid_action" and summary["requests"] == 2


def test_observed_responses_v2(root):
    first = '{"action":"list_files","tool":"list_files","arguments":{}}'
    second = '{"action":"list_files","arguments":{}}'
    with pytest.raises(ValueError):
        parse(first)
    assert parse(second).model_dump() == json.loads(second)
    summary, steps, answer, requests = run(first, second, FINISH)
    assert summary["protocol_version"] == 2 and summary["stop_reason"] == "finish"
    assert [s["action"] for s in steps] == ["invalid", "list_files", "finish"]
    assert [s["correction"] for s in steps] == [False, True, False]
    assert requests[1]["history"] == []
    assert requests[2]["history"] == [{
        **json.loads(second),
        "observation": {"result": sorted(workspace.FILES), "truncated": False},
    }]
    assert steps[1]["tool_status"] == "ok" and answer == "private diagnosis"


def test_protocol_matches_registry():
    tools = runtime.registry()
    names = {tool["name"] for tool in tools.descriptions()}
    assert set(runtime.Call.model_json_schema()["properties"]["action"]["enum"]) == names
    assert "finish" not in names
    prompt = runtime.instructions(tools)
    assert '{"action":"NAME","arguments":{}}' in prompt
    assert '"tool":' not in prompt


def test_unknown_actions_never_dispatch(root, monkeypatch):
    monkeypatch.setattr(type(runtime.registry()), "dispatch", lambda *args: pytest.fail("Dispatched"))
    summary, steps, _, _ = run(tool("unknown"), tool("write_file", path="pricing.py"))
    assert summary["stop_reason"] == "invalid_action"
    assert [s["action"] for s in steps] == ["invalid", "invalid"]
