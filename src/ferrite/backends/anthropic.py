"""The Anthropic Messages API, as local model servers speak it."""

import json
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from typing import Any

import httpx
from pydantic import AliasChoices, BaseModel, Field

from ferrite import tools
from ferrite.backends.http import MODELS_TIMEOUT, api_error, check
from ferrite.errors import FerriteError
from ferrite.models import (
    Answer,
    AssistantText,
    Call,
    CallMade,
    Done,
    Effort,
    Event,
    Item,
    Json,
    Model,
    Provider,
    Reasoning,
    Request,
    Thinking,
    ToolResult,
    ToolUse,
    UserText,
)


class _Entry(BaseModel):
    id: str
    # SGLang and vLLM name the context length differently.
    context_len: int | None = Field(
        default=None, validation_alias=AliasChoices("max_model_len", "max_input_tokens")
    )


class _Models(BaseModel):
    data: list[_Entry]


class Client:
    def __init__(self, http: httpx.AsyncClient, base_url: str, api_key: str | None = None) -> None:
        self._http = http
        self._base_url = base_url.rstrip("/")
        self._headers = {"anthropic-version": "2023-06-01"}
        if api_key:
            self._headers["x-api-key"] = api_key

    async def models(self) -> list[Model]:
        async with self._send("GET", "/v1/models", timeout=MODELS_TIMEOUT) as response:
            listed = _Models.model_validate_json(await response.aread())
        return [
            Model(
                provider=Provider.SERVER,
                id=entry.id,
                name=entry.id.rsplit("/", 1)[-1],
                context_len=entry.context_len,
                efforts=_efforts(entry.id),
            )
            for entry in listed.data
        ]

    @asynccontextmanager
    async def reply(self, body: Json) -> AsyncGenerator[httpx.Response]:
        async with self._send("POST", "/v1/messages", json=body) as response:
            yield response

    @asynccontextmanager
    async def _send(self, method: str, path: str, **options: Any) -> AsyncGenerator[httpx.Response]:
        request = self._http.stream(method, self._base_url + path, headers=self._headers, **options)
        connected = False
        try:
            async with request as response:
                connected = True
                await check(response)
                yield response
        except httpx.InvalidURL as error:
            raise FerriteError(f"{self._base_url} is not an address") from error
        except httpx.TransportError as error:
            if connected:
                raise
            match error:
                case httpx.TimeoutException():
                    reason = "it did not answer"
                case httpx.ConnectError():
                    reason = "nothing answers there"
                case _:
                    reason = "the connection broke"
            raise FerriteError(f"cannot reach {self._base_url}: {reason}") from error


def _efforts(id: str) -> tuple[Effort, ...]:
    """Servers do not list these. Qwen4 has three strengths besides off, and
    servers map the others onto them."""
    if "qwen4" in id.lower():
        return (Effort.OFF, Effort.LOW, Effort.HIGH, Effort.MAX)
    return tuple(effort for effort in Effort if effort != Effort.AUTO)


def body(request: Request) -> Json:
    body: Json = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "messages": messages(request.items),
        "tools": [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in tools.ALL
        ],
        "tool_choice": {"type": "auto" if request.tools else "none"},
        "stream": True,
    }
    if request.system is not None:
        body["system"] = request.system
    if request.effort == Effort.OFF:
        body["thinking"] = {"type": "disabled"}
    else:
        body["output_config"] = {"effort": request.effort}
    return body


def messages(items: Iterable[Item]) -> list[Json]:
    """Roles must alternate, so what one side says in a row becomes one message."""
    messages: list[Json] = []
    for item in items:
        match item:
            case UserText(text):
                role, block = "user", {"type": "text", "text": text}
            case AssistantText(text):
                role, block = "assistant", {"type": "text", "text": text}
            case Reasoning(text=""):
                continue
            case Reasoning(text):
                role = "assistant"
                block = {"type": "thinking", "thinking": text, "signature": ""}
            case ToolUse(call):
                role = "assistant"
                block = {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": _arguments(call),
                }
            case ToolResult(call):
                role = "user"
                block = {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": call.result,
                    "is_error": call.output is not None and call.output.failed,
                }
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].append(block)
        else:
            messages.append({"role": role, "content": [block]})
    return messages


def _arguments(call: Call) -> Json:
    """Only an object will do, whatever the model wrote."""
    try:
        arguments = json.loads(call.arguments)
    except ValueError:
        return {}
    return arguments if isinstance(arguments, dict) else {}  # pyright: ignore[reportUnknownVariableType]


class Decoder:
    """Makes sense of a reply's events."""

    def __init__(self) -> None:
        self._call: Call | None = None
        """The tool use being written."""
        self._input_tokens = 0
        self._output_tokens = 0
        self._cut_off = False

    def decode(self, event: Json) -> Event | None:
        """`None` for events that say nothing about the reply."""
        match event:
            case {"type": "message_start", "message": {"usage": {"input_tokens": int(count)}}}:
                self._input_tokens = count
            case {
                "type": "content_block_start",
                "content_block": {"type": "tool_use", "id": str(id), "name": str(name)},
            }:
                self._call = Call(id=id, name=name, arguments="")
            case {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}:
                return Answer(text)
            case {
                "type": "content_block_delta",
                "delta": {"type": "thinking_delta", "thinking": text},
            }:
                return Thinking(text)
            case {
                "type": "content_block_delta",
                "delta": {"type": "input_json_delta", "partial_json": part},
            } if self._call:
                self._call.arguments += part
            case {"type": "content_block_stop"} if self._call:
                call, self._call = self._call, None
                return CallMade(call)
            case {
                "type": "message_delta",
                "delta": {**delta},
                "usage": {"output_tokens": int(count)},
            }:
                self._output_tokens = count
                self._cut_off = delta.get("stop_reason") == "max_tokens"
            case {"type": "message_stop"}:
                return Done(self._input_tokens, self._output_tokens, cut_off=self._cut_off)
            case {"type": "error", "error": {"message": _} as error}:
                # Servers can fail after sending 200.
                raise api_error(error)
            case _:
                pass
        return None
