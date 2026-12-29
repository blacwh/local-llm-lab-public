"""Trusted registrations, untrusted calls. No dynamic tool loading."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from workspace import FILES, Limits, Rejected, fixture, lines


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Read(Arguments):
    path: str = Field(min_length=1, max_length=128)
    start: int = Field(default=1, ge=1)
    end: int = Field(default=2**31 - 1, ge=1)


class Search(Arguments):
    query: str = Field(min_length=1, max_length=256)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: type[Arguments]
    handler: Callable
    permission: str


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def bounded(rows, limits):
    result = []
    size = 2  # JSON array brackets
    if size > limits.output_bytes:
        raise Rejected("output_limit")
    for row in rows:
        size += len(encode(row)) + bool(result)
        if len(result) >= limits.results or size > limits.output_bytes:
            return result, True
        result.append(row)
    return result, False


class Registry:
    def __init__(self, limits=Limits(), *, workspace=fixture, permissions=("read",)):
        self.workspace = workspace
        self.permissions = permissions
        self.limits = limits
        self._tools = {}

    def register(self, tool):
        if tool.name in self._tools:
            raise ValueError("Duplicate tool")
        self._tools[tool.name] = tool

    def descriptions(self):
        return [
            {"name": name, "description": tool.description,
             "parameters": tool.parameters.model_json_schema(), "permission": tool.permission}
            for name, tool in sorted(self._tools.items()) if tool.permission in self.permissions
        ]

    def dispatch(self, name, arguments):
        started = perf_counter()
        tool = self._tools.get(name) if type(name) is str else None
        observation = {"tool": tool.name if tool else None, "status": "error",
                       "result": None, "error": None, "metadata": {"count": 0, "truncated": False}}
        try:
            if tool is None:
                raise Rejected("unknown_tool")
            if tool.permission not in self.permissions:
                raise Rejected("permission_denied")
            if type(arguments) is not dict:
                raise Rejected("invalid_arguments")
            args = tool.parameters.model_validate(arguments)
            if isinstance(args, Read):
                if args.path not in FILES:
                    raise Rejected("path_denied")
                if args.end < args.start:
                    raise Rejected("invalid_range")
            with self.workspace() as root:
                rows = tool.handler(root, args, self.limits.file_bytes)
                result, truncated = bounded(rows, self.limits)
            observation.update(status="ok", result=result,
                               metadata={"count": len(result), "truncated": truncated})
        except Rejected as exc:
            observation["error"] = str(exc)
        except ValidationError:
            observation["error"] = "invalid_arguments"
        except OSError:
            observation["error"] = "workspace_unavailable"
        except Exception:
            # Never include handler exception messages in observations.
            observation["error"] = "tool_failed"
        observation["duration_seconds"] = perf_counter() - started
        return observation


def list_files(root, args, limit):
    for path in sorted(FILES):
        lines(root, path, limit)
        yield path


def read_file(root, args, limit):
    source = lines(root, args.path, limit)
    for number in range(args.start, min(args.end, len(source)) + 1):
        yield {"path": args.path, "line": number, "text": source[number - 1]}


def search_code(root, args, limit):
    for path in sorted(FILES):
        for number, text in enumerate(lines(root, path, limit), 1):
            if args.query in text:
                yield {"path": path, "line": number, "text": text}


def registry(limits=Limits(), *, workspace=fixture, permissions=("read",)):
    tools = Registry(limits, workspace=workspace, permissions=permissions)
    tools.register(Tool("list_files", "List the three fixture files.", Arguments, list_files, "read"))
    tools.register(Tool("read_file", "Read numbered lines, inclusive start and end, up to EOF.",
                        Read, read_file, "read"))
    tools.register(Tool("search_code", "Find lines containing a case-sensitive literal query.",
                        Search, search_code, "read"))
    return tools
