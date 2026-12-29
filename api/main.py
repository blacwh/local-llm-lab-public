import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from api import ollama
from api.schemas import ChatRequest, ChatResponse, ModelInfo, load_registry
from api.service import InferenceService
from api.sse import ChatStream


class LimitedRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def limited(request: Request):
            received = 0

            async def receive():
                nonlocal received
                event = await request.receive()
                received += len(event.get("body", b""))
                if received > 65536:
                    raise HTTPException(413, "Request exceeds 64 KiB")
                return event

            return await handler(Request(request.scope, receive))

        return limited


def create_app(transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    registry = load_registry()
    seconds = float(os.getenv("GATEWAY_DEADLINE_SECONDS", "300"))
    if not 0 < seconds <= 900:
        raise ValueError("GATEWAY_DEADLINE_SECONDS must be in (0, 900]")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:11434", transport=transport, trust_env=False,
            timeout=httpx.Timeout(seconds, connect=min(5, seconds)),
        ) as client:
            app.state.service = InferenceService(client, registry, seconds)
            yield

    app = FastAPI(lifespan=lifespan)
    app.router.route_class = LimitedRoute

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # Omit the input, which may contain private messages or non-JSON values.
        return JSONResponse({"detail": [
            {"loc": e["loc"], "type": e["type"]} for e in exc.errors()
        ]}, status_code=422)

    @app.exception_handler(ollama.UpstreamError)
    async def upstream_error(request, exc):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        try:
            names = await ollama.installed(app.state.service.client)
        except ollama.UpstreamError as exc:
            raise HTTPException(503, "Ollama inventory unavailable") from exc
        if registry["default"].model not in names:
            raise HTTPException(503, "Default model missing")
        return {"status": "ready"}

    @app.get("/v1/models")
    async def models() -> list[ModelInfo]:
        try:
            names = await ollama.installed(app.state.service.client)
        except ollama.UpstreamError:
            names = None
        return [
            ModelInfo(alias=alias, **policy.model_dump(),
                      available=None if names is None else policy.model in names)
            for alias, policy in registry.items()
        ]

    @app.post(
        "/v1/chat", response_model=ChatResponse,
        responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
    )
    async def chat(request: ChatRequest):
        if request.stream:
            return ChatStream(app.state.service, request)
        return await app.state.service.run(request)

    return app


app = create_app()
