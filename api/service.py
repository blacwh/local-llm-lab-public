import asyncio
import re
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import UUID, uuid4

import httpx
from fastapi import HTTPException

from api import ollama
from api.schemas import ChatRequest, ChatResponse, Completion, Metrics, Policy, Usage


TAG_PREFIXES = {tag[:i] for tag in ("<think>", "</think>") for i in range(1, len(tag))}


class TextSplitter:
    """Keep partial delimiters across records and track nested thinking spans."""

    def __init__(self, *, buffered=False):
        self.buffered = buffered
        self.prefix = []
        self.pending = ""
        self.depth = 0
        self.seen_tag = False
        self.first = None

    def feed(self, arrival: float, delta: ollama.Delta):
        text = self.pending + delta.content
        self.pending = ""
        tail = text.rfind("<")
        if tail >= 0 and text[tail:].lower() in TAG_PREFIXES:
            self.pending = text[tail:]
            text = text[:tail]

        # JSON can wait for the first marker. SSE can only hold text still
        # adjacent to a possible closing delimiter, never retract sent bytes.
        if delta.thinking:
            self.prefix.append(("thinking", delta.thinking, arrival))
        start = 0
        for tag in re.finditer(r"</?think>", text, re.IGNORECASE):
            closing = tag[0].startswith("</")
            self.add(arrival, text[start:tag.start()])
            if closing and not self.seen_tag:
                yield from self.flush(hidden=True)
            else:
                yield from self.flush()
            self.depth = max(0, self.depth - 1) if closing else self.depth + 1
            self.seen_tag = True
            start = tag.end()
        self.add(arrival, text[start:])
        possible_close = self.pending and "</think>".startswith(self.pending.lower())
        if self.seen_tag or not (self.buffered or possible_close):
            yield from self.flush()

    def add(self, arrival, text):
        if text:
            self.prefix.append(("thinking" if self.depth else "delta", text, arrival))

    def flush(self, *, hidden=False):
        for kind, text, arrival in self.prefix:
            if hidden:
                kind = "thinking"
            if kind == "delta" and self.first is None and text.strip():
                self.first = arrival
            yield kind, text
        self.prefix.clear()


class InferenceService:
    def __init__(self, client: httpx.AsyncClient, registry: dict[str, Policy], seconds: float):
        self.client = client
        self.registry = registry
        self.seconds = seconds
        self.slot = asyncio.Lock()

    @asynccontextmanager
    async def admit(self, request: ChatRequest):
        policy = self.registry.get(request.model)
        if policy is None:
            raise HTTPException(404, "Unknown model alias")
        budget = request.max_tokens or policy.default_output
        if budget > policy.max_output:
            raise HTTPException(422, f"max_tokens exceeds {policy.max_output}")
        payload = {
            "model": policy.model,
            "messages": [message.model_dump() for message in request.messages],
            "stream": True,
            "think": policy.think,
            "keep_alive": policy.keep_alive,
            "options": {
                "temperature": request.temperature,
                "num_ctx": policy.context,
                "num_predict": budget,
            },
        }
        if self.slot.locked():
            raise HTTPException(429, "Inference slot occupied")
        async with self.slot:
            yield payload

    async def run(self, request: ChatRequest) -> ChatResponse:
        async with self.admit(request) as payload:
            parts = []

            async def collect(kind, text):
                parts.append((kind, text))

            result = await self.generate(payload, collect, uuid4(), buffered=True)
            content = "".join(text for kind, text in parts if kind == "delta")
            reasoning = "".join(text for kind, text in parts if kind == "thinking")
            return ChatResponse(
                **result.model_dump(),
                content=content if content.strip() else "",
                reasoning=reasoning or None,
            )

    async def generate(self, payload, emit, request_id: UUID, *, buffered=False) -> Completion:
        start = perf_counter()
        splitter = TextSplitter(buffered=buffered)
        async with ollama.chat(self.client, payload, self.seconds) as records:
            async for arrival, chunk in records:
                if chunk.message:
                    for kind, text in splitter.feed(arrival, chunk.message):
                        await emit(kind, text)
                if chunk.done:
                    final = chunk
            for kind, text in splitter.flush():
                await emit(kind, text)

        first = splitter.first
        if first is None:
            status = "no_answer"
        elif final.done_reason == "length":
            status = "incomplete"
        elif final.done_reason == "stop":
            status = "completed"
        else:
            raise ollama.UpstreamError(502, "Missing finish reason for visible output")

        rate = None
        if final.eval_count is not None and final.eval_duration:
            rate = final.eval_count * 1e9 / final.eval_duration
        return Completion(
            request_id=request_id,
            model=payload["model"],
            status=status,
            finish_reason=final.done_reason,
            usage=Usage(prompt_tokens=final.prompt_eval_count, generated_tokens=final.eval_count),
            metrics=Metrics(
                ttfc_seconds=first - start if first is not None else None,
                latency_seconds=perf_counter() - start,
                decode_tokens_per_second=rate,
            ),
        )
