import asyncio
import json
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, NonNegativeInt


class UpstreamError(Exception):
    def __init__(self, status: int, message: str, upstream_status: int | None = None):
        self.status = status
        self.detail = {"message": message, "upstream_status": upstream_status}


class Record(BaseModel):
    model_config = ConfigDict(strict=True)


class InstalledModel(Record):
    name: str


class Inventory(Record):
    models: list[InstalledModel]


class Delta(Record):
    role: Literal["assistant"] = "assistant"
    content: str = ""
    thinking: str = ""


class Chunk(Record):
    done: bool
    message: Delta | None = None
    done_reason: Literal["stop", "length"] | None = None
    prompt_eval_count: NonNegativeInt | None = None
    eval_count: NonNegativeInt | None = None
    eval_duration: NonNegativeInt | None = None


@asynccontextmanager
async def deadline(seconds: float):
    try:
        async with asyncio.timeout(seconds):
            yield
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise UpstreamError(504, "Ollama deadline exceeded") from exc
    except httpx.ConnectError as exc:
        raise UpstreamError(503, "Cannot connect to Ollama") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise UpstreamError(502, "Invalid Ollama response") from exc


async def installed(client: httpx.AsyncClient) -> set[str]:
    async with deadline(5):
        response = await client.get("/api/tags")
        response.raise_for_status()
        return {item.name for item in Inventory.model_validate_json(response.content).models}


@asynccontextmanager
async def chat(client: httpx.AsyncClient, payload: dict, seconds: float):
    async with deadline(seconds):
        async with client.stream("POST", "/api/chat", json=payload) as response:
            if response.status_code != 200:
                await response.aread()
                try:
                    error = response.json().get("error")
                except (ValueError, AttributeError):
                    error = None
                raise UpstreamError(
                    502, error[:512] if isinstance(error, str) else "Ollama rejected chat",
                    response.status_code,
                )
            yield records(response)


async def records(response: httpx.Response):
    final = None
    async for line in response.aiter_lines():
        if not line.strip():
            continue
        arrival = perf_counter()
        data = json.loads(line)
        if isinstance(data, dict) and "error" in data:
            raise UpstreamError(502, str(data["error"])[:512], 200)
        chunk = Chunk.model_validate(data)
        has_delta = chunk.message and chunk.message.model_fields_set.intersection(
            {"content", "thinking"}
        )
        if final is not None or (not chunk.done and not has_delta):
            raise UpstreamError(502, "Unexpected Ollama stream record")
        if chunk.done:
            final = chunk
        else:
            yield arrival, chunk
    if final is None:
        raise UpstreamError(502, "Missing final Ollama record")
    yield arrival, final
