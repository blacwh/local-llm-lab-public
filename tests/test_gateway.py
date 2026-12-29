"""Exercise the ASGI application with synthetic Ollama traffic only."""

import asyncio
import json
from uuid import UUID

import httpx
import pytest

from api.main import create_app
from api.ollama import Delta
from api.service import TextSplitter

BODY = {"messages": [{"role": "user", "content": "Hello"}]}
STOP = {"done": True, "done_reason": "stop"}
LENGTH = {"done": True, "done_reason": "length"}


def delta(content="", thinking=""):
    return {"done": False, "message": {"content": content, "thinking": thinking}}


def stream(*records):
    return httpx.Response(200, content="".join(json.dumps(r) + "\n" for r in records))


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def gateway():
    calls, replies = [], []

    def handler(request):
        calls.append(request)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    app = create_app(httpx.MockTransport(handler))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client, calls, replies


@pytest.mark.anyio
async def test_probes_and_inventory(gateway):
    client, calls, replies = gateway
    assert (await client.get("/health")).json() == {"status": "ok"}
    assert not calls
    inventory = {"models": [{"name": "qwen3.5:9b"}]}
    replies.extend([
        httpx.Response(200, json=inventory), httpx.Response(200, json={"models": []}),
        httpx.ConnectError("offline"), httpx.Response(200, json=inventory),
        httpx.Response(500), httpx.Response(200, json={"models": [{}]}),
    ])
    assert (await client.get("/ready")).status_code == 200
    assert (await client.get("/ready")).status_code == 503
    assert (await client.get("/ready")).status_code == 503
    models = (await client.get("/v1/models")).json()
    assert {m["alias"]: m["available"] for m in models} == {
        "default": True, "high-precision": False, "reasoning": False,
    }
    assert models[2]["max_output"] == 4096
    for _ in range(2):
        assert all(m["available"] is None for m in (await client.get("/v1/models")).json())
    assert len(calls) == 6
    assert all(r.method == "GET" and str(r.url) == "http://127.0.0.1:11434/api/tags"
               for r in calls)


@pytest.mark.parametrize("options,tag,context,budget,think", [
    ({}, "qwen3.5:9b", 4096, 512, False),
    ({"model": "high-precision", "max_tokens": 2048}, "qwen3.5:9b-q8_0", 4096, 2048, False),
    ({"model": "reasoning"}, "deepseek-r1:8b-0528-qwen3-q4_K_M", 8192, 2048, True),
    ({"model": "reasoning", "max_tokens": 4096},
     "deepseek-r1:8b-0528-qwen3-q4_K_M", 8192, 4096, True),
])
@pytest.mark.anyio
async def test_policies_and_metrics(gateway, options, tag, context, budget, think):
    client, calls, replies = gateway
    replies.append(stream(delta("Hi"), {**STOP, "message": {"content": "!"},
                                        "prompt_eval_count": 3, "eval_count": 12,
                                        "eval_duration": 2_000_000_000}))
    result = (await client.post("/v1/chat", json={**BODY, **options, "temperature": 0.4})).json()
    assert UUID(result["request_id"]).version == 4
    assert result["model"] == tag
    assert result["status"] == "completed" and result["finish_reason"] == "stop"
    assert result["content"] == "Hi!" and result["reasoning"] is None
    assert result["usage"] == {"prompt_tokens": 3, "generated_tokens": 12}
    metrics = result["metrics"]
    assert 0 <= metrics["ttfc_seconds"] <= metrics["latency_seconds"]
    assert metrics["decode_tokens_per_second"] == 6
    assert len(calls) == 1 and calls[0].method == "POST"
    assert str(calls[0].url) == "http://127.0.0.1:11434/api/chat"
    assert json.loads(calls[0].content) == {
        **BODY, "model": tag, "stream": True, "think": think, "keep_alive": "5m",
        "options": {"num_ctx": context, "temperature": 0.4, "num_predict": budget},
    }


@pytest.mark.parametrize("options,status", [
    ({"model": "qwen3.5:9b"}, 404),
    ({"max_tokens": 0}, 422), ({"max_tokens": True}, 422), ({"max_tokens": 2049}, 422),
    ({"model": "reasoning", "max_tokens": 4097}, 422),
    ({"temperature": -1}, 422), ({"stream": "false"}, 422), ({"think": True}, 422),
    ({"messages": []}, 422), ({"messages": [{"role": "tool", "content": "x"}]}, 422),
    ({"messages": [{"role": "user", "content": ["x"]}]}, 422),
    ({"messages": [{"role": "assistant", "content": " "}]}, 422),
    ({"messages": [{"role": "user", "content": "x" * 65536}]}, 413),
])
@pytest.mark.anyio
async def test_invalid(gateway, options, status):
    client, calls, _ = gateway
    assert (await client.post("/v1/chat", json={**BODY, **options})).status_code == status
    assert not calls


def test_first_visible_arrival():
    chunks = [(i, Delta(content=s)) for i, s in enumerate(
        ["<th", "ink>hidden</thi", "nk> ", "answer", "!"]
    )]
    splitter = TextSplitter()
    events = [event for chunk in chunks for event in splitter.feed(*chunk)]
    assert events == [("thinking", "hidden"), ("delta", " "), ("delta", "answer"), ("delta", "!")]
    assert splitter.first == 3


@pytest.mark.parametrize("records,answer,reasoning,status", [
    ([delta(thinking="native"), delta("<thi"), delta("nk>a</th"), delta("ink>yes"), STOP],
     "yes", "nativea", "completed"),
    ([delta("hidden</think>answer"), STOP], "answer", "hidden", "completed"),
    ([delta("part<think>unfinished"), LENGTH], "part", "unfinished", "incomplete"),
    ([delta("<think>hidden</thi"), LENGTH], "", "hidden", "no_answer"),
    ([delta(" ", "native"), LENGTH], "", "native", "no_answer"),
    ([STOP], "", None, "no_answer"),
])
@pytest.mark.anyio
async def test_separation_and_missing_metrics(gateway, records, answer, reasoning, status):
    client, _, replies = gateway
    replies.append(stream(*records))
    result = (await client.post("/v1/chat", json=BODY)).json()
    assert (result["content"], result["reasoning"], result["status"]) == (answer, reasoning, status)
    assert result["finish_reason"] == records[-1]["done_reason"]
    assert result["usage"] == {"prompt_tokens": None, "generated_tokens": None}
    assert result["metrics"]["decode_tokens_per_second"] is None
    assert (result["metrics"]["ttfc_seconds"] is None) == (not answer)


@pytest.mark.parametrize("failure,status", [
    (httpx.ConnectError("offline"), 503), (httpx.ReadTimeout("slow"), 504),
    (httpx.Response(200, content=b'{"done":false}\ninvalid'), 502),
    (httpx.Response(200, content=b'invalid\n'), 502),
    (stream(delta("partial")), 502), (stream(delta("answer"), {"done": True}), 502),
    (stream({"done": False, "message": {}}, STOP), 502),
    (stream({"done": "true"}), 502), (stream(STOP, STOP), 502),
    (stream({"error": "context exceeded"}), 502),
    (httpx.Response(400, json={"error": "context exceeded"}), 502),
])
@pytest.mark.anyio
async def test_error_releases_slot(gateway, failure, status):
    client, _, replies = gateway
    replies.extend([failure, stream(delta("ok"), STOP)])
    response = await client.post("/v1/chat", json=BODY)
    assert response.status_code == status
    if isinstance(failure, httpx.Response) and failure.status_code == 400:
        assert response.json()["detail"] == {"upstream_status": 400, "message": "context exceeded"}
    assert (await client.post("/v1/chat", json=BODY)).status_code == 200


@pytest.mark.anyio
@pytest.mark.parametrize("cancel", [False, True])
async def test_busy_and_release(monkeypatch, cancel):
    monkeypatch.setenv("GATEWAY_DEADLINE_SECONDS", "0.2")
    started = asyncio.Event()

    async def handler(request):
        if not started.is_set():
            started.set()
            await asyncio.sleep(10)
        return stream(delta("ok"), STOP)

    app = create_app(httpx.MockTransport(handler))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        first = asyncio.create_task(client.post("/v1/chat", json=BODY))
        await asyncio.wait_for(started.wait(), 1)
        assert (await client.post("/v1/chat", json=BODY)).status_code == 429
        if cancel:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        else:
            assert (await first).status_code == 504
        assert (await client.post("/v1/chat", json=BODY)).status_code == 200


@pytest.mark.anyio
async def test_fragmented_ndjson(gateway):
    class Fragments(httpx.AsyncByteStream):
        async def __aiter__(self):
            for record in [delta("<thi"), delta("nk>hidden</think>答"), STOP]:
                line = json.dumps(record, ensure_ascii=False).encode() + b"\n"
                for i in range(0, len(line), 3):
                    yield line[i:i + 3]

    client, _, replies = gateway
    replies.append(httpx.Response(200, stream=Fragments()))
    result = (await client.post("/v1/chat", json=BODY)).json()
    assert result["content"] == "答"
    assert result["reasoning"] == "hidden"


STREAM = {**BODY, "stream": True}


def parse_sse(response):
    assert response.status_code == 200
    assert response.headers["content-type"].split(";")[0] == "text/event-stream"
    assert "content-length" not in response.headers
    assert UUID(response.headers["x-request-id"]).version == 4
    assert response.content.endswith(b"\n\n")
    events = []
    for frame in response.text[:-2].split("\n\n"):
        name, data = frame.split("\n")
        assert name.startswith("event: ") and data.startswith("data: ")
        events.append((name[7:], json.loads(data[6:])))
    return events


@pytest.mark.anyio
async def test_sse_and_explicit_json(gateway):
    client, calls, replies = gateway
    records = [
        delta(thinking="native\r\n"),
        delta("<th"), delta("ink>private</th"), delta("ink>Hi"),
        delta('\n\nevent: done\n"答"'),
        {**STOP, "message": {"content": "!"}, "prompt_eval_count": 2,
         "eval_count": 14, "eval_duration": 2_000_000_000},
    ]
    replies.extend([stream(*records), stream(*records)])
    response = await client.post("/v1/chat", json={**STREAM, "model": "reasoning"})
    events = parse_sse(response)
    assert events[:-1] == [
        ("thinking", {"text": "native\r\n"}), ("thinking", {"text": "private"}),
        ("delta", {"text": "Hi"}), ("delta", {"text": '\n\nevent: done\n"答"'}),
        ("delta", {"text": "!"}),
    ]
    kind, done = events[-1]
    assert kind == "done" and done["request_id"] == response.headers["x-request-id"]
    assert done["status"] == "completed" and done["finish_reason"] == "stop"
    assert done["usage"] == {"prompt_tokens": 2, "generated_tokens": 14}
    metrics = done["metrics"]
    assert metrics["decode_tokens_per_second"] == 7
    assert 0 <= metrics["ttfc_seconds"] <= metrics["latency_seconds"]
    assert "content" not in done and "reasoning" not in done

    response = await client.post("/v1/chat", json={**BODY, "model": "reasoning", "stream": False})
    assert response.headers["content-type"] == "application/json"
    result = response.json()
    assert result["content"] == 'Hi\n\nevent: done\n"答"!'
    assert result["reasoning"] == "native\r\nprivate"
    for key in ("model", "usage", "status", "finish_reason"):
        assert result[key] == done[key]
    assert calls[0].content == calls[1].content


@pytest.mark.anyio
@pytest.mark.parametrize("answer,status", [("", "no_answer"), ("part", "incomplete")])
async def test_sse_length(gateway, answer, status):
    client, _, replies = gateway
    replies.append(stream(delta(answer + "<th"), delta("ink>work"), delta("ing</thi"), LENGTH))
    events = parse_sse(await client.post("/v1/chat", json=STREAM))
    assert "".join(d["text"] for k, d in events if k == "delta") == answer
    assert "".join(d["text"] for k, d in events if k == "thinking") == "working"
    kind, done = events[-1]
    assert kind == "done" and done["status"] == status and done["finish_reason"] == "length"
    assert (done["metrics"]["ttfc_seconds"] is None) == (not answer)
    assert done["metrics"]["decode_tokens_per_second"] is None


@pytest.mark.anyio
@pytest.mark.parametrize("failure,status", [
    (httpx.ConnectError("offline"), 503), (httpx.ReadTimeout("slow"), 504),
    (httpx.Response(400, json={"error": "context exceeded"}), 502),
    (stream({"error": "missing model"}), 502),
])
async def test_sse_initial_failure(gateway, failure, status):
    client, _, replies = gateway
    replies.extend([failure, stream(STOP)])
    response = await client.post("/v1/chat", json=STREAM)
    assert response.status_code == status
    assert "message" in response.json()["detail"]
    assert parse_sse(await client.post("/v1/chat", json=STREAM))[0][0] == "done"


@pytest.mark.anyio
@pytest.mark.parametrize("failure,status", [
    (b"malformed\n", 502), (b'{"error":"interrupted"}\n', 502),
    (b"", 502), (httpx.ReadTimeout("slow"), 504), (RuntimeError("sensitive"), 500),
])
async def test_sse_late_failure(gateway, failure, status):
    class Broken(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield stream(delta("partial")).content
            if isinstance(failure, Exception):
                raise failure
            yield failure

    client, _, replies = gateway
    replies.extend([httpx.Response(200, stream=Broken()), stream(STOP)])
    response = await client.post("/v1/chat", json=STREAM)
    events = parse_sse(response)
    assert [kind for kind, _ in events] == ["delta", "error"]
    assert events[-1][1]["status"] == status
    assert "sensitive" not in response.text
    assert (await client.post("/v1/chat", json=BODY)).status_code == 200


@pytest.mark.anyio
@pytest.mark.parametrize("exit_mode", ["disconnect", "cancel", "complete"])
async def test_live_asgi_lifecycle(exit_mode):
    # HTTPX's ASGI transport buffers bodies. Drive ASGI directly for timing and disconnects.
    delivered = asyncio.Event()
    resume = asyncio.Event()
    closing = asyncio.Event()
    cleanup = asyncio.Event()
    closed = asyncio.Event()
    incoming = asyncio.Queue()
    outgoing = []

    class Paused(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield stream(delta("first")).content
            await resume.wait()
            yield stream(delta("second"), STOP).content

        async def aclose(self):
            closing.set()
            await cleanup.wait()
            closed.set()

    replies = [httpx.Response(200, stream=Paused()), stream(STOP)]
    app = create_app(httpx.MockTransport(lambda request: replies.pop(0)))
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
        "method": "POST", "path": "/v1/chat", "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    await incoming.put({"type": "http.request", "body": json.dumps(STREAM).encode()})

    async def send(message):
        outgoing.append(message)
        if b"first" in message.get("body", b""):
            delivered.set()

    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client, asyncio.timeout(3):
        task = asyncio.create_task(app(scope, incoming.get, send))
        try:
            await delivered.wait()
            assert outgoing[0]["status"] == 200 and outgoing[1]["more_body"]
            assert (await client.post("/v1/chat", json=STREAM)).status_code == 429
            if exit_mode == "disconnect":
                await incoming.put({"type": "http.disconnect"})
            elif exit_mode == "cancel":
                task.cancel()
            else:
                resume.set()
            await closing.wait()
            assert (await client.post("/v1/chat", json=BODY)).status_code == 429
        finally:
            cleanup.set()
            resume.set()
        if exit_mode == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
        assert closed.is_set()
        frames = b"".join(m.get("body", b"") for m in outgoing)
        assert (b"event: done" in frames) == (exit_mode == "complete")
        assert (await client.post("/v1/chat", json=BODY)).status_code == 200


@pytest.mark.anyio
async def test_sse_deadline_after_first_event(monkeypatch):
    monkeypatch.setenv("GATEWAY_DEADLINE_SECONDS", "0.1")
    closed = asyncio.Event()

    class Stalled(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield stream(delta(thinking="working")).content
            await asyncio.sleep(10)

        async def aclose(self):
            closed.set()

    replies = [httpx.Response(200, stream=Stalled()), stream(STOP)]
    app = create_app(httpx.MockTransport(lambda request: replies.pop(0)))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        events = parse_sse(await client.post("/v1/chat", json=STREAM))
        assert [kind for kind, _ in events] == ["thinking", "error"]
        assert events[-1][1]["status"] == 504
        assert closed.is_set()
        assert (await client.post("/v1/chat", json=BODY)).status_code == 200


@pytest.mark.anyio
async def test_split_closing_tag_and_buffered_lookahead(gateway):
    client, _, replies = gateway
    replies.extend([
        stream(delta("private</Th"), delta("InK>answer"), STOP),
        stream(delta("private"), delta("</think>answer"), STOP),
    ])
    events = parse_sse(await client.post("/v1/chat", json=STREAM))
    assert events[:-1] == [("thinking", {"text": "private"}), ("delta", {"text": "answer"})]
    result = (await client.post("/v1/chat", json=BODY)).json()
    assert result["reasoning"] == "private" and result["content"] == "answer"
