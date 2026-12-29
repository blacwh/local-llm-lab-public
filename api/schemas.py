from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Policy(StrictModel):
    model: str = Field(min_length=1)
    context: int = Field(gt=0)
    default_output: int = Field(gt=0)
    max_output: int = Field(gt=0)
    think: bool
    keep_alive: str

    @model_validator(mode="after")
    def validate_limits(self):
        if not self.default_output <= self.max_output <= self.context:
            raise ValueError("Invalid model output limits")
        return self


def load_registry() -> dict[str, Policy]:
    registry = TypeAdapter(dict[str, Policy]).validate_json(
        Path(__file__).with_name("models.json").read_bytes()
    )
    if "default" not in registry:
        raise ValueError("Missing default model")
    return registry


class ModelInfo(Policy):
    alias: str
    available: bool | None


class Message(StrictModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=32768, pattern=r"\S")


class ChatRequest(StrictModel):
    model: str = Field(default="default", min_length=1, max_length=64)
    messages: list[Message] = Field(min_length=1, max_length=64)
    temperature: float = Field(default=0, ge=0, le=2)
    max_tokens: int | None = Field(default=None, gt=0)
    stream: bool = False


class Usage(BaseModel):
    prompt_tokens: int | None
    generated_tokens: int | None


class Metrics(BaseModel):
    ttfc_seconds: float | None
    latency_seconds: float
    decode_tokens_per_second: float | None


class Completion(BaseModel):
    request_id: UUID
    model: str
    status: Literal["completed", "incomplete", "no_answer"]
    finish_reason: Literal["stop", "length"] | None
    usage: Usage
    metrics: Metrics


class ChatResponse(Completion):
    content: str
    reasoning: str | None
