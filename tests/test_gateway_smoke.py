"""Synthetic gateway traffic only, including both sides of the admission race."""

import asyncio
import json

import httpx
import pytest

from api.schemas import load_registry
from api.smoke import BASE, PROBE, REQUEST, TAG, run


@pytest.mark.parametrize("scenario,expected", [
    ("busy", "passed"), ("late", "inconclusive"), ("buffered", "inconclusive"),
    ("admitted", "failed"), ("unavailable", "failed"), ("wrong_tag", "failed"),
    ("error", "failed"),
])
def test_smoke(tmp_path, scenario, expected):
    async def exercise():
        requests = []
        started = asyncio.Event()
        ended = asyncio.Event()

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'event: thinking\ndata: {"text":"PRIVATE"}\n\nevent: delta\ndata: {"text":" "}\n\n'
                await asyncio.sleep(0)
                assert not started.is_set()
                yield b'event: delta\ndata: {"text":"Visible"}\n\n'
                if scenario != "buffered":
                    await started.wait()
                if scenario == "error":
                    yield b'event: error\ndata: {"detail":"PRIVATE"}\n\n'
                    return
                done = {
                    "model": "wrong" if scenario == "wrong_tag" else TAG,
                    "request_id": "12345678-1234-4234-8234-123456789abc",
                    "status": "completed", "finish_reason": "stop",
                    "usage": {"prompt_tokens": 5, "generated_tokens": 2},
                    "metrics": {"ttfc_seconds": 1, "latency_seconds": 2, "decode_tokens_per_second": 1},
                }
                yield f"event: done\ndata: {json.dumps(done)}\n\n".encode()
                ended.set()

        async def handler(request):
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if request.url.path == "/ready":
                return httpx.Response(200, json={"status": "ready"})
            if request.url.path == "/v1/models":
                return httpx.Response(200, json=[
                    {"alias": k, **v.model_dump(), "available": scenario != "unavailable"}
                    for k, v in load_registry().items()
                ])
            body = json.loads(request.content)
            requests.append(body)
            if body["model"] == "unknown-smoke-alias":
                return httpx.Response(404, json={"detail": "Unknown model alias"})
            if body["max_tokens"] == 2049:
                return httpx.Response(422, json={"detail": "max_tokens exceeds 2048"})
            if body == REQUEST:
                return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Stream())
            assert body == PROBE
            started.set()
            if scenario == "late":
                await ended.wait()
            return httpx.Response(200 if scenario in ("admitted", "late") else 429)

        async with httpx.AsyncClient(base_url=BASE, transport=httpx.MockTransport(handler)) as client:
            directory, outcome = await asyncio.wait_for(run(client, tmp_path), 2)
        assert outcome == expected
        assert directory.stat().st_mode & 0o077 == 0
        assert all("PRIVATE" not in p.read_text() for p in directory.iterdir())
        cases = json.loads((directory / "summary.json").read_text())["cases"]
        assert cases["health_after"]["status"] == "passed"
        assert (directory / "health.json").exists() and (directory / "health_after.json").exists()
        assert requests.count(REQUEST) == int(scenario != "unavailable")
        assert requests.count(PROBE) == int(scenario not in ("unavailable", "buffered"))
        if expected == "inconclusive":
            assert cases["concurrency"]["status"] == expected
        if scenario == "busy":
            assert cases["concurrency"]["http"] == 429
            assert "Visible" in (directory / "high-precision.sse").read_text()
            assert "Visible" not in (directory / "summary.txt").read_text()
            assert json.loads((directory / "completion.json").read_text())["model"] == TAG

    asyncio.run(exercise())
