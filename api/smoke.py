"""One operator-run Chapter 04.4 check. No retries or model downloads."""

import asyncio
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import httpx

from api.schemas import Completion, load_registry

BASE = "http://127.0.0.1:8000"
ALIAS = "high-precision"
TAG = "qwen3.5:9b-q8_0"
PROMPT = (
    "Write a technical guide of 250 to 320 words for engineers operating a local "
    "inference gateway. In six numbered sections explain liveness, readiness, "
    "admission control, streaming backpressure, cancellation and deadlines. "
    "Give one concrete failure symptom and one diagnostic check per section."
)
PROBE = {"model": ALIAS, "messages": [{"role": "user", "content": "Reply OK."}], "max_tokens": 1}
REQUEST = {"model": ALIAS, "stream": True, "temperature": 0, "max_tokens": 768,
           "messages": [{"role": "user", "content": PROMPT}]}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def case(expected):
    return {"expected": expected, "http": None, "actual": "not attempted", "status": "skipped"}


async def check(client, directory, result, path, body=None, *, filename=None):
    try:
        response = await (client.get(path) if body is None else client.post(path, json=body))
        result["http"] = response.status_code
        data = response.json()
        if body is None:
            save(directory / (filename or path.split("/")[-1] + ".json"), data)
        if path == "/v1/models":
            expected = load_registry()
            ok = (isinstance(data, list) and len(data) == len(expected)
                  and all({"alias": alias, **policy.model_dump(), "available": True} in data
                          for alias, policy in expected.items())
                  and expected[ALIAS].model == TAG)
            actual = "all policies available" if ok else "missing, unavailable or mismatched policy"
        elif body is None:
            actual = data.get("status")
        else:
            actual = data.get("detail")
        # Only include known contract values in the shareable summary.
        if path != "/v1/models" and actual != result["expected"][1]:
            actual = "unexpected response"
        result["actual"] = actual
        result["status"] = "passed" if [response.status_code, actual] == result["expected"] else "failed"
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        result.update(status="failed", actual=type(exc).__name__)


async def exercise(client, directory, route, busy):
    finished = False
    probe = None
    visible = False
    done = None

    async def overlap():
        if finished:
            return
        try:
            response = await client.post("/v1/chat", json=PROBE)
            busy["http"] = response.status_code
            if finished and response.status_code in (200, 429):
                busy.update(status="inconclusive", actual="stream ended before probe response")
            else:
                busy.update(status="passed" if response.status_code == 429 else "failed",
                            actual="probe response observed during stream" if not finished else "late error")
        except httpx.HTTPError as exc:
            busy.update(status="failed", actual=type(exc).__name__)

    busy.update(status="inconclusive", actual="no overlap observed")
    route["status"] = "failed"
    try:
        async with client.stream("POST", "/v1/chat", json=REQUEST) as response:
            route["http"] = response.status_code
            if (response.status_code != 200
                    or not response.headers.get("content-type", "").startswith("text/event-stream")):
                route["actual"] = "expected SSE response unavailable"
                return
            with (directory / "high-precision.sse").open("w", encoding="utf-8") as capture:
                frame = []
                async for line in response.aiter_lines():
                    if line:
                        frame.append(line)
                        continue
                    if not frame:
                        continue
                    name, payload = frame
                    frame = []
                    if done or not name.startswith("event: ") or not payload.startswith("data: "):
                        raise ValueError("invalid SSE frame")
                    event = name[7:]
                    data = json.loads(payload[6:])
                    if event == "thinking":
                        continue
                    if event == "error":
                        status = data.get("status")
                        route["actual"] = {"event": "error", "status": status if isinstance(status, int) else None}
                        return
                    if event == "delta":
                        text = data["text"]
                        if text.strip() and not visible:
                            visible = True
                            probe = asyncio.create_task(overlap())
                        data = {"text": text}
                    elif event == "done":
                        finished = True
                        done = Completion.model_validate(data)
                        data = done.model_dump(mode="json")
                        save(directory / "completion.json", data)
                    else:
                        raise ValueError("unknown event")
                    capture.write(f"event: {event}\ndata: {json.dumps(data)}\n\n")
                if frame or not done:
                    raise ValueError("truncated stream")
                route["actual"] = {
                    "model": TAG if done.model == TAG else "unexpected model",
                    "visible": visible, "status": done.status, "finish_reason": done.finish_reason,
                }
                if (visible and done.model == TAG and done.status == "completed"
                        and done.finish_reason == "stop"):
                    route["status"] = "passed"
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        route["actual"] = type(exc).__name__
    finally:
        finished = True
        if probe:
            await probe


async def run(client, root):
    start = datetime.now().astimezone()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=start.strftime("%Y%m%dT%H%M%S%z-"), dir=root))
    cases = {
        "health": case([200, "ok"]),
        "ready": case([200, "ready"]),
        "models": case([200, "all policies available"]),
        "unknown_alias": case([404, "Unknown model alias"]),
        "invalid_budget": case([422, "max_tokens exceeds 2048"]),
        "high_precision": case([200, TAG, "visible answer", "completed", "stop"]),
        "concurrency": case([429, "before stream ends"]),
        "health_after": case([200, "ok"]),
    }
    for key, path in (("health", "/health"), ("ready", "/ready"), ("models", "/v1/models")):
        await check(client, directory, cases[key], path)
    if all(cases[k]["status"] == "passed" for k in ("health", "ready", "models")):
        await check(client, directory, cases["unknown_alias"], "/v1/chat",
                    {**PROBE, "model": "unknown-smoke-alias"})
        await check(client, directory, cases["invalid_budget"], "/v1/chat",
                    {**PROBE, "max_tokens": 2049})
        if all(cases[k]["status"] == "passed" for k in ("unknown_alias", "invalid_budget")):
            await exercise(client, directory, cases["high_precision"], cases["concurrency"])
    await check(client, directory, cases["health_after"], "/health", filename="health_after.json")
    statuses = {c["status"] for c in cases.values()}
    outcome = "passed" if statuses == {"passed"} else "inconclusive"
    if "failed" in statuses:
        outcome = "failed"
    report = {"started": start.isoformat(), "ended": datetime.now().astimezone().isoformat(),
              "outcome": outcome, "cases": cases, "prompt_id": "chapter04.4-gateway-guide-v1",
              "policy": load_registry()[ALIAS].model_dump(), "quantization": "Q8_0",
              "parameters": "9B (tag)", "architecture": "Qwen3.5",
              "temperature": REQUEST["temperature"], "max_tokens": REQUEST["max_tokens"],
              "warmup": "none", "retries": 0, "planned_streams": 1,
              "environment": "Gateway does not expose device, OS, driver, runtime version or digest."}
    save(directory / "summary.json", report)
    save(directory / "request.json", REQUEST)
    lines = [f"{report['started']}  {outcome}"]
    for key, c in cases.items():
        lines.append(f"{key}  {c['status']}  HTTP {c['http']}  expected {c['expected']}  observed {c['actual']}")
    (directory / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory, outcome


async def main():
    async with httpx.AsyncClient(base_url=BASE, trust_env=False, timeout=httpx.Timeout(915, connect=5)) as client:
        directory, outcome = await run(client, Path("scratch/gateway-integration"))
    print(outcome, file=sys.stderr)
    print(directory)
    return {"passed": 0, "failed": 1, "inconclusive": 2}[outcome]


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
