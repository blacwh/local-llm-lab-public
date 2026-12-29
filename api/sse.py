import asyncio
import json
from uuid import uuid4

from fastapi.responses import Response
from starlette.types import Receive, Scope, Send

from api.ollama import UpstreamError
from api.schemas import ChatRequest
from api.service import InferenceService


class ChatStream(Response):
    """Delay SSE headers until inference starts and watch for idle disconnects."""

    media_type = "text/event-stream"

    def __init__(self, service: InferenceService, request: ChatRequest):
        self.service = service
        self.request = request
        self.request_id = uuid4()
        super().__init__(headers={"Cache-Control": "no-store", "X-Request-ID": str(self.request_id)})
        del self.headers["content-length"]

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        async def disconnected():
            while (await receive())["type"] != "http.disconnect":
                pass

        writer = asyncio.create_task(self.write(send))
        watcher = asyncio.create_task(disconnected())
        try:
            await asyncio.wait([writer, watcher], return_when=asyncio.FIRST_COMPLETED)
            if writer.done():
                await writer
        finally:
            for task in (writer, watcher):
                if not task.done():
                    task.cancel()
            await asyncio.gather(writer, watcher, return_exceptions=True)

    async def write(self, send: Send):
        started = False

        async def event(kind, data, *, terminal=False):
            nonlocal started
            frame = f"event: {kind}\ndata: {json.dumps(data, allow_nan=False)}\n\n"
            if not started:
                await send({"type": "http.response.start", "status": 200, "headers": self.raw_headers})
                started = True
            await send({"type": "http.response.body", "body": frame.encode(), "more_body": not terminal})

        async def emit(kind, text):
            await event(kind, {"text": text})

        async with self.service.admit(self.request) as payload:
            try:
                result = await self.service.generate(payload, emit, self.request_id)
                await event("done", result.model_dump(mode="json"), terminal=True)
            except Exception as exc:
                if not started:
                    raise
                if isinstance(exc, UpstreamError):
                    failure = {"status": exc.status, "detail": exc.detail}
                else:
                    failure = {"status": 500, "detail": {"message": "Streaming failed"}}
                try:
                    await event("error", failure, terminal=True)
                except OSError:
                    # The peer may have closed before the disconnect notification.
                    pass
