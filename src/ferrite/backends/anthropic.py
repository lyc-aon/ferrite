"""The Anthropic Messages API on a local server or on a Claude plan. DeepSeek has it too."""

import json
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import AliasChoices, BaseModel, Field

from ferrite import tools
from ferrite.auth import OAUTH_BETA, Auth
from ferrite.backends import cache, sse
from ferrite.backends.http import (
    MODELS_TIMEOUT,
    LazyClient,
    api_error,
    check,
    parse,
    transport_error,
)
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
    Limit,
    Model,
    Provider,
    Reasoning,
    Request,
    Sealed,
    Thinking,
    ToolResult,
    ToolUse,
    UserText,
    Verbatim,
)


class _Entry(BaseModel):
    id: str
    display_name: str | None = None
    capabilities: Json | None = None
    max_tokens: int | None = None
    # SGLang and vLLM name the context length differently.
    context_len: int | None = Field(
        default=None, validation_alias=AliasChoices("max_model_len", "max_input_tokens")
    )


class _Models(BaseModel):
    data: list[_Entry]
    has_more: bool = False
    last_id: str | None = None


class _LimitModel(BaseModel):
    display_name: str | None = None


class _LimitScope(BaseModel):
    model: _LimitModel | None = None


class _Limit(BaseModel):
    kind: str
    percent: float
    percent_precise: float | None = None
    resets_at: datetime | None = None
    scope: _LimitScope | None = None


class _Usage(BaseModel):
    limits: list[_Limit]


USAGE_URL = "https://claude.ai/settings/usage"
_CLAUDE_CODE_VERSION = "2.1.358"
_CLAUDE_SYSTEM_PREFIX = "You are Claude Code, Anthropic's official CLI for Claude."
_MCP_TOOL_PREFIX = "mcp__"
_CACHE = {"type": "ephemeral", "ttl": "1h"}
"""People often take longer than the default five minutes to read and reply.
Saving costs a little more, but one miss resends the whole chat."""
_CLAUDE_BETAS = (
    "interleaved-thinking-2025-05-14",
    "fine-grained-tool-streaming-2025-05-14",
    "claude-code-20250219",
    OAUTH_BETA,
)


def _wire_name(name: str) -> str:
    """OAuth tool names match Hermes Agent's double-underscore wire format."""
    if name.startswith(_MCP_TOOL_PREFIX):
        return name
    return _MCP_TOOL_PREFIX + name.removeprefix("mcp_")


def _local_name(name: str) -> str:
    return name.removeprefix(_MCP_TOOL_PREFIX)


class Client:
    def __init__(
        self, http: httpx.AsyncClient | LazyClient, base_url: str, api_key: str | None = None
    ) -> None:
        self._http = http
        self._base_url = base_url.rstrip("/")
        self._headers = {"anthropic-version": "2023-06-01"}
        if api_key:
            self._headers["x-api-key"] = api_key

    def cache_path(self) -> Path | None:
        return cache.path(Provider.SERVER, self._base_url, self._headers.get("x-api-key", ""))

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

    async def events(self, body: Json) -> AsyncGenerator[Json]:
        async with self.reply(body) as response:
            async for data in sse.events(response.aiter_bytes()):
                yield parse(data)

    @asynccontextmanager
    async def reply(self, body: Json) -> AsyncGenerator[httpx.Response]:
        async with self._send("POST", "/v1/messages", json=body) as response:
            yield response

    async def _request_headers(self, body: Json | None) -> dict[str, str]:
        return self._headers

    async def _check(self, response: httpx.Response) -> None:
        await check(response)

    @asynccontextmanager
    async def _send(self, method: str, path: str, **options: Any) -> AsyncGenerator[httpx.Response]:
        headers = await self._request_headers(options.get("json"))
        request = self._http.stream(method, self._base_url + path, headers=headers, **options)
        connected = False
        try:
            async with request as response:
                connected = True
                await self._check(response)
                yield response
        except httpx.InvalidURL as error:
            raise FerriteError(f"{self._base_url} is not an address") from error
        except httpx.TransportError as error:
            if connected:
                raise transport_error("reply interrupted", error) from error
            match error:
                case httpx.TimeoutException():
                    reason = "it did not answer"
                case httpx.ConnectError():
                    reason = "nothing answers there"
                case _:
                    reason = "the connection broke"
            raise transport_error(f"cannot reach {self._base_url}: {reason}", error) from error


class Subscription(Client):
    """Never send a plan token to the configurable model server."""

    def __init__(self, http: httpx.AsyncClient | LazyClient, auth: Auth) -> None:
        super().__init__(http, "https://api.anthropic.com")
        self.auth = auth
        self._entries: dict[str, Model] = {}

    def cache_path(self) -> Path | None:
        scope = self.auth.cache_scope()
        return cache.path(Provider.ANTHROPIC, self._base_url, scope) if scope else None

    def restore(self, models: list[Model]) -> None:
        self._entries = {model.id: model for model in models}

    async def _request_headers(self, body: Json | None) -> dict[str, str]:
        betas: list[str] = list(_CLAUDE_BETAS)
        notes = [m for m in (body or {}).get("messages", ()) if m["role"] == "system"]
        if any(block["type"] == "tool_removal" for note in notes for block in note["content"]):
            betas.append("inline-tools-2026-09-15")
        if any("output_config" in note for note in notes):
            betas.append("mid-conversation-output-config-2026-07-01")
        return {
            **self._headers,
            "anthropic-beta": ",".join(betas),
            "user-agent": f"claude-code/{_CLAUDE_CODE_VERSION} (external, cli)",
            "x-app": "cli",
            "authorization": f"Bearer {await self.auth.token()}",
        }

    async def usage(self) -> tuple[Limit, ...]:
        """Asks what is left of the plan."""
        async with self._send("GET", "/api/oauth/usage", timeout=MODELS_TIMEOUT) as response:
            usage = _Usage.model_validate_json(await response.aread())
        limits: list[Limit] = []
        for x in usage.limits:
            minutes = 300 if x.kind == "session" else 10_080 if x.kind[:6] == "weekly" else None
            model = x.scope.model.display_name if x.scope and x.scope.model else None
            used = x.percent if x.percent_precise is None else x.percent_precise
            reset = int(x.resets_at.timestamp()) if x.resets_at else None
            limits.append(Limit(used, minutes, reset, model or ""))
        return tuple(limits)

    async def _check(self, response: httpx.Response) -> None:
        if response.status_code == 429 and response.request.url.path == "/v1/messages":
            await response.aread()
            try:
                body = response.json()
            except ValueError:
                body = None
            match body:
                case {"error": {"type": "rate_limit_error", "message": str(message)} as error}:
                    headers = response.headers
                    if headers.get("retry-after") or headers.get("retry-after-ms"):
                        if message == "Error":
                            error["message"] = "Rate limit reached"
                        raise api_error(error, response=response)
                    # A bare 429 is also returned for some third-party OAuth
                    # requests. It does not establish an exhausted quota.
                    if (
                        message == "Error"
                        and not error.get("details")
                        and not any(h.startswith("anthropic-ratelimit-") for h in headers)
                    ):
                        raise FerriteError(
                            "Anthropic declined this request (429) without quota or retry details. "
                            "Your Claude plan may not allow access from Ferrite."
                        )
                case _:
                    pass
        await check(response)

    async def models(self) -> list[Model]:
        if self.auth.email() is None:
            self._entries.clear()
            return []
        entries: dict[str, _Entry] = {}
        params: dict[str, str] = {"limit": "100"}
        while True:
            async with self._send("GET", "/v1/models", params=params, timeout=MODELS_TIMEOUT) as r:
                page = _Models.model_validate_json(await r.aread())
            entries.update((entry.id, entry) for entry in page.data)
            if not page.has_more:
                break
            if not page.last_id or page.last_id == params.get("after_id"):
                raise FerriteError("invalid model list cursor")
            params["after_id"] = page.last_id
        models: list[Model] = []
        for entry in entries.values():
            levels: Json = (entry.capabilities or {}).get("effort") or {}
            thinking: Json = (entry.capabilities or {}).get("thinking") or {}
            types: Json = thinking.get("types") or {}
            efforts = tuple(level for level in Effort if levels.get(level, {}).get("supported"))
            models.append(
                Model(
                    Provider.ANTHROPIC,
                    entry.id,
                    entry.display_name or entry.id,
                    entry.context_len,
                    efforts or (Effort.OFF,),
                    max_tokens=entry.max_tokens,
                    adaptive=bool(types.get("adaptive", {}).get("supported")),
                )
            )
        self.restore(models)
        return models

    @asynccontextmanager
    async def reply(self, body: Json) -> AsyncGenerator[httpx.Response]:
        entry = self._entries.get(body["model"])
        if not entry:
            raise FerriteError("Claude model unavailable; choose a model with /model")
        payload = body.copy()
        if entry.max_tokens:
            payload["max_tokens"] = min(payload["max_tokens"], entry.max_tokens)
        # Only request adaptive thinking on models that advertise it.
        if "output_config" in payload and entry.adaptive:
            payload["thinking"] = {"type": "adaptive", "display": "summarized"}
        elif "output_config" not in payload:
            payload.pop("thinking", None)
        async with super().reply(payload) as response:
            yield response


def _efforts(id: str) -> tuple[Effort, ...]:
    """Servers do not list these. Qwen4 has three strengths besides off, and
    servers map the others onto them."""
    if "qwen4" in id.lower():
        return (Effort.OFF, Effort.LOW, Effort.HIGH, Effort.MAX)
    return tuple(effort for effort in Effort if effort != Effort.AUTO)


def body(request: Request, *, subscription: bool = False, signed: bool = False) -> Json:
    """`signed` is for services that want their own thinking back as it was."""
    body: Json = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "messages": messages(request.items, subscription=subscription, signed=signed),
        "tools": [
            {
                "name": _wire_name(tool.name) if subscription else tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in (tools.ALL if request.definitions is None else request.definitions)
        ],
        "tool_choice": {"type": "auto" if request.tools else "none"},
        "stream": True,
    }
    if subscription:
        system: list[Json] = [{"type": "text", "text": _CLAUDE_SYSTEM_PREFIX}]
        if request.system:
            system.append({"type": "text", "text": request.system})
        if request.cache:
            # Automatic caching follows the conversation. Keep the system and tools
            # independently reusable when a handoff replaces the message history.
            system[-1]["cache_control"] = _CACHE
            body["cache_control"] = _CACHE
        body["system"] = system
    elif request.system is not None:
        body["system"] = request.system
    return with_effort(body, request.effort)


def with_effort(body: Json, effort: Effort) -> Json:
    body = {name: x for name, x in body.items() if name not in ("thinking", "output_config")}
    if effort == Effort.OFF:
        return body | {"thinking": {"type": "disabled"}}
    return body | {"output_config": {"effort": effort}}


# Models that accept system instructions after a user message. The Models API
# doesn't report this yet. Sonnet 5 (unlike 5.5) doesn't support it.
_INLINE_EFFORT = {
    "claude-opus-5",
    "claude-opus-5-5",
    "claude-opus-5-6",
    "claude-sonnet-5-5",
    "claude-sonnet-5-6",
    "claude-haiku-5-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
    "claude-mythos-5-1",
    "claude-mythos-5-2",
}
_INLINE = _INLINE_EFFORT | {"claude-opus-4-8", "claude-fable-5", "claude-mythos-5"}


def takes_effort_notes(model: str) -> bool:
    """Whether the effort can change with a note in the conversation. A change
    of the one for the whole request loses all that is cached of the messages."""
    return model in _INLINE_EFFORT


def _effort_note(effort: Effort) -> Json:
    return {"role": "system", "content": [], "output_config": {"effort": effort}}


def with_effort_note(body: Json, effort: Effort) -> Json:
    """The same request, with another effort from its last message on."""
    return body | {"messages": [*body["messages"], _effort_note(effort)]}


def handoff(request: Request, end: str, instructions: str, effort: Effort) -> Json:
    """Branch from the live cache, not from a new system prompt. Changing even
    tool_choice or the top-level effort can invalidate every cached message."""
    payload = body(request, subscription=True)
    history: list[Json] = payload["messages"]
    # Match an earlier automatic write, even if many tool removals follow it.
    # Don't pay to cache the one-off instructions.
    for message in reversed(history):
        if message["role"] == "user" and message["content"]:
            message["content"][-1]["cache_control"] = payload.pop("cache_control")
            break
    if not history or history[-1]["role"] != "user":
        history.append({"role": "user", "content": []})
    tail: list[Json] = history[-1]["content"]
    tail.append({"type": "text", "text": end})
    instructions += "\nDo not call tools. Return only the note."
    if request.model not in _INLINE:
        tail.append({"type": "text", "text": instructions})
        return payload

    blocks: list[Json] = [
        {"type": "tool_removal", "tool": {"type": "tool_reference", "name": tool["name"]}}
        for tool in payload["tools"]
    ]
    blocks.append({"type": "text", "text": instructions})
    directive: Json = {"role": "system", "content": blocks}
    levels = (m["output_config"]["effort"] for m in reversed(history) if "output_config" in m)
    if request.model in _INLINE_EFFORT and effort not in (
        next(levels, request.effort),
        Effort.OFF,
    ):
        directive["output_config"] = {"effort": effort}
    history.append(directive)
    return payload


def messages(
    items: Iterable[Item], *, subscription: bool = False, signed: bool = False
) -> list[Json]:
    """Roles must alternate, so what one side says in a row becomes one message."""
    messages: list[Json] = []
    for item in items:
        match item:
            case UserText(text, files):
                if not messages or messages[-1]["role"] != "user":
                    messages.append({"role": "user", "content": []})
                content: list[Json] = messages[-1]["content"]
                for file in files:
                    content += _blocks(file.parts(documents=subscription))
                if text:
                    content.append({"type": "text", "text": text})
                if item.effort:
                    messages.append(_effort_note(item.effort))
                continue
            case AssistantText(text):
                role, block = "assistant", {"type": "text", "text": text}
            case Reasoning(sealed=sealed) if subscription or signed:
                # An unsigned thinking block is not valid on the hosted APIs.
                blocks = [b for b in sealed if b.get("type") in ("thinking", "redacted_thinking")]
                if blocks:
                    if messages and messages[-1]["role"] == "assistant":
                        messages[-1]["content"].extend(blocks)
                    else:
                        messages.append({"role": "assistant", "content": blocks})
                continue
            case Reasoning(text="") | Verbatim():
                # The latter is only for the service that wrote it.
                continue
            case Reasoning(text):
                role = "assistant"
                block = {"type": "thinking", "thinking": text, "signature": ""}
            case ToolUse(call):
                role = "assistant"
                block = {
                    "type": "tool_use",
                    "id": call.id,
                    "name": _wire_name(call.name) if subscription else call.name,
                    "input": _arguments(call),
                }
            case ToolResult(call, files):
                role = "user"
                block = {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": _blocks(item.parts(documents=subscription)) if files else item.text,
                    "is_error": call.output is not None and call.output.failed,
                }
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].append(block)
        else:
            messages.append({"role": role, "content": [block]})
    return messages


def _blocks(parts: Iterable[tuple[str, str]]) -> list[Json]:
    blocks: list[Json] = []
    for mime, data in parts:
        if mime == "text/plain":
            blocks.append({"type": "text", "text": data})
        else:
            source = {"type": "base64", "media_type": mime, "data": data}
            kind = "document" if mime == "application/pdf" else "image"
            blocks.append({"type": kind, "source": source})
    return blocks


def _arguments(call: Call) -> Json:
    """Only an object will do, whatever the model wrote."""
    try:
        arguments = json.loads(call.arguments)
    except ValueError:
        return {}
    return arguments if isinstance(arguments, dict) else {}  # pyright: ignore[reportUnknownVariableType]


class Decoder:
    """Makes sense of a reply's events."""

    def __init__(self, *, subscription: bool = False) -> None:
        self._call: Call | None = None
        """The tool use being written."""
        self._subscription = subscription
        self._usage: Json = {}
        self._cut_off = False
        self._thinking: list[str] | None = None
        self._signature: str = ""

    def decode(self, event: Json) -> Event | None:
        """`None` for events that say nothing about the reply."""
        match event:
            case {"type": "message_start", "message": {"usage": {**usage}}}:
                self._usage.update(usage)
            case {"type": "content_block_start", "content_block": {"type": "thinking"}}:
                self._thinking = []
                self._signature = ""
            case {
                "type": "content_block_start",
                "content_block": {"type": "redacted_thinking", **rest},
            }:
                return Sealed({"type": "redacted_thinking", **rest})
            case {
                "type": "content_block_start",
                "content_block": {"type": "tool_use", "id": str(id), "name": str(name)},
            }:
                local_name = _local_name(name) if self._subscription else name
                self._call = Call(id=id, name=local_name, arguments="")
            case {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}:
                return Answer(text)
            case {
                "type": "content_block_delta",
                "delta": {"type": "thinking_delta", "thinking": text},
            }:
                if self._thinking is not None:
                    self._thinking.append(text)
                return Thinking(text)
            case {
                "type": "content_block_delta",
                "delta": {"type": "signature_delta", "signature": str(part)},
            }:
                self._signature += part
            case {"type": "content_block_stop"} if self._thinking is not None:
                parts, self._thinking = self._thinking, None
                if self._signature:
                    return Sealed(
                        {
                            "type": "thinking",
                            "thinking": "".join(parts),
                            "signature": self._signature,
                        }
                    )
            case {
                "type": "content_block_delta",
                "delta": {"type": "input_json_delta", "partial_json": part},
            } if self._call:
                self._call.arguments += part
            case {"type": "content_block_stop"} if self._call:
                call, self._call = self._call, None
                return CallMade(call)
            case {"type": "message_delta", "delta": {**delta}, "usage": {**usage}}:
                # Counts are cumulative. Some servers only update the output here.
                self._usage.update(usage)
                self._cut_off = delta.get("stop_reason") == "max_tokens"
            case {"type": "message_stop"}:
                # Unlike Responses, input_tokens excludes both kinds of cache usage.
                read = self._usage.get("cache_read_input_tokens") or 0
                written = self._usage.get("cache_creation_input_tokens") or 0
                return Done(
                    input_tokens=(self._usage.get("input_tokens") or 0) + read + written,
                    output_tokens=self._usage.get("output_tokens") or 0,
                    cut_off=self._cut_off,
                    cached_tokens=read,
                    cache_write_tokens=written,
                )
            case {"type": "error", "error": {"message": _} as error}:
                # Servers can fail after sending 200.
                raise api_error(error)
            case _:
                pass
        return None
