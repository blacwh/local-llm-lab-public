"""Read the Chapter 04 gateway's two-line SSE frames on loopback."""

import json
import math

import httpx

from api.schemas import Completion

URL = "http://127.0.0.1:8000/v1/chat"


class StreamError(Exception):
    """Only fixed diagnostics and numeric status codes may reach the CLI."""


def frames(response):
    pending = b""
    fields = []
    for chunk in response.iter_bytes():
        parts = (pending + chunk).split(b"\n")
        pending = parts.pop()
        for raw in parts:
            line = raw.removesuffix(b"\r").decode("utf-8")
            if line:
                fields.append(line)
                if len(fields) > 2:
                    raise StreamError("Malformed SSE frame")
            elif fields:
                if (len(fields) != 2 or not fields[0].startswith("event: ")
                        or not fields[1].startswith("data: ")):
                    raise StreamError("Malformed SSE frame")
                yield fields[0][7:], fields[1][6:]
                fields = []
    if pending or fields:
        raise StreamError("Truncated SSE frame")


def read_stream(response, emit):
    if response.status_code != 200:
        raise StreamError(f"Gateway HTTP {response.status_code}")
    if response.headers.get("content-type", "").split(";")[0].strip() != "text/event-stream":
        raise StreamError("Expected gateway SSE")
    done = None
    visible = False
    for kind, payload in frames(response):
        if done is not None:
            raise StreamError("Unexpected frame after completion")
        if kind == "done":
            done = Completion.model_validate_json(payload, strict=True)
            expected = {"completed": "stop", "incomplete": "length"}
            if (visible != (done.status != "no_answer")
                    or (visible and done.finish_reason != expected[done.status])):
                raise StreamError("Inconsistent gateway completion")
            for value in [*done.usage.model_dump().values(), *done.metrics.model_dump().values()]:
                if value is not None and (not math.isfinite(value) or value < 0):
                    raise StreamError("Invalid gateway measurement")
            continue
        data = json.loads(payload)
        if not isinstance(data, dict):
            raise StreamError("Malformed gateway event")
        if kind == "error":
            code = data.get("status")
            if type(code) is int and 400 <= code <= 599:
                raise StreamError(f"Gateway stream error {code}")
            raise StreamError("Gateway stream error")
        if kind not in ("thinking", "delta") or not isinstance(data.get("text"), str):
            raise StreamError("Unexpected gateway event")
        if kind == "delta":
            text = data["text"]
            text.encode("utf-8")
            visible |= bool(text.strip())
            emit(text)
    if done is None:
        raise StreamError("Missing terminal SSE event")
    return done


def generate(request, emit, transport=None):
    try:
        with httpx.Client(transport=transport, trust_env=False, follow_redirects=False,
                          timeout=httpx.Timeout(310, connect=5)) as client:
            with client.stream("POST", URL, content=request.encode("utf-8"),
                               headers={"Content-Type": "application/json",
                                        "Accept": "text/event-stream"}) as response:
                return read_stream(response, emit)
    except httpx.TimeoutException:
        raise StreamError("Gateway timeout") from None
    except httpx.HTTPError:
        raise StreamError("Gateway connection failed") from None
    except (ValueError, OverflowError, RecursionError):
        raise StreamError("Malformed gateway response") from None
