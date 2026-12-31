"""The OpenAI Chat Completions API, which most services with an API key have.

Services differ in small ways, mostly in how they name and want back the model's
reasoning. A provider says so in its own file; see `opencode.py`.
https://platform.openai.com/docs/api-reference/chat
"""

from collections.abc import AsyncGenerator, Iterable, Iterator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any, ClassVar
from uuid import uuid4

import httpx

from ferrite import __version__, tools
from ferrite.backends import cache, service, sse
from ferrite.backends.http import MODELS_TIMEOUT, LazyClient, api_error, check, parse
from ferrite.backends.service import Traits
from ferrite.errors import FerriteError
from ferrite.keys import KeyAuth, KeyService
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
    Reasoning,
    Request,
    Sealed,
    Thinking,
    ToolResult,
    ToolUse,
    UserText,
    Verbatim,
)

END_OF_REPLY: Json = {"end": True}
"""Stands for the line that ends a reply, which is not JSON."""
_SESSION = "session"
"""Carries the name of the conversation to the client, which takes it out."""


class Client(service.Client):
    """A provider only has to say where it is, and what its models can do."""

    service: ClassVar[KeyService]
    url: ClassVar[str]
    """What comes before `/chat/completions` and `/models`."""

    def __init__(self, http: httpx.AsyncClient | LazyClient, auth: KeyAuth) -> None:
        super().__init__(http, self.url)
        self.auth = auth
        self._entries: dict[str, Model] = {}

    def cache_path(self) -> Path | None:
        key = self.auth.find()
        return cache.path(self.service.provider, self._base_url, key) if key else None

    def restore(self, models: list[Model]) -> None:
        self._entries = {model.id: model for model in models}

    async def models(self) -> list[Model]:
        if not self.auth.find():
            return []
        async with self._send("GET", "/models", timeout=MODELS_TIMEOUT) as response:
            listed = parse(await response.aread())
        models = [model for entry in listed["data"] if (model := self.model(entry))]
        self.restore(models)
        return models

    def model(self, entry: Json) -> Model | None:
        """What an entry of the list says, or `None` to leave it out. The format
        only has an `id`, so most services need their own."""
        return Model(
            self.service.provider,
            entry["id"],
            entry.get("name") or entry["id"],
            entry.get("context_length") or entry.get("context_window"),
            # With just one level, requests do not mention it.
            (Effort.HIGH,),
        )

    def headers(self, session: str) -> dict[str, str]:
        """More of them for a reply. `session` is the same all through a chat."""
        return {}

    async def _request_headers(self, body: Json | None) -> dict[str, str]:
        return {
            "authorization": f"Bearer {self.auth.key()}",
            "user-agent": f"ferrite/{__version__}",
        }

    async def _check(self, response: httpx.Response) -> None:
        if response.status_code == 401:
            raise FerriteError(f"{self.service.name} does not accept the key; use /login")
        await check(response)

    @asynccontextmanager
    async def reply(self, body: Json) -> AsyncGenerator[httpx.Response]:
        payload = body.copy()
        session = payload.pop(_SESSION) or str(uuid4())
        if model := self._entries.get(body["model"]):
            if len(model.efforts) == 1:
                payload.pop("reasoning_effort", None)
            if model.max_tokens:
                payload["max_tokens"] = min(payload["max_tokens"], model.max_tokens)
        path, headers = "/chat/completions", self.headers(session)
        async with self._send("POST", path, json=payload, headers=headers) as response:
            yield response

    async def events(self, body: Json) -> AsyncGenerator[Json]:
        async with self.reply(body) as response:
            async for data in sse.events(response.aiter_bytes()):
                if data == b"[DONE]":
                    break
                yield parse(data)
            # Some just hang up. Whether the reply is complete, the decoder knows.
            yield END_OF_REPLY


def traits(*, reasoning: str | None = "reasoning_content") -> Traits:
    """`reasoning` is the field that brings earlier reasoning back to the model,
    or `None` for services that refuse to get any."""
    write = partial(body, reasoning=reasoning)
    return Traits(
        body=write,
        with_effort=with_effort,
        decoder=lambda: Decoder().decode,
        handoff=service.asking_on(write),
        keeps_thinking=reasoning is not None,
    )


def body(request: Request, *, reasoning: str | None = "reasoning_content") -> Json:
    room = request.max_tokens
    if not request.cache and request.effort != Effort.OFF:
        # A short answer still needs its thinking. Prompts leave twice the reply free.
        room += max(room, 4096)
    body: Json = {
        "model": request.model,
        "messages": messages(request.items, request.system, reasoning=reasoning),
        "max_tokens": room,
        "stream": True,
        "stream_options": {"include_usage": True},
        _SESSION: request.cache,
    }
    definitions = tools.ALL if request.definitions is None else request.definitions
    if request.tools and definitions:
        # Many models only know the default `tool_choice`, so there is never another.
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in definitions
        ]
    return with_effort(body, request.effort)


def with_effort(body: Json, effort: Effort) -> Json:
    return body | {"reasoning_effort": "none" if effort == Effort.OFF else effort}


def messages(
    items: Iterable[Item], system: str | None = None, *, reasoning: str | None = "reasoning_content"
) -> list[Json]:
    messages: list[Json] = []
    pictures: list[Json] = []
    """What tools found. Their own messages only take text."""
    extras: dict[str, Json] = {}
    if system is not None:
        messages.append({"role": "system", "content": system})

    def reply(*without: str) -> Json:
        """The model's message to add to, one that has none of these yet."""
        last = messages[-1] if messages else {}
        if last.get("role") != "assistant" or any(last.get(name) for name in without):
            messages.append({"role": "assistant", "content": ""})
        return messages[-1]

    def show() -> None:
        if pictures:
            messages.append({"role": "user", "content": pictures.copy()})
            pictures.clear()

    for item in items:
        if not isinstance(item, ToolResult):
            # All results have to come first.
            show()
        match item:
            case UserText(text, files):
                content: list[Json] = []
                for file in files:
                    content += _parts(file.parts(documents=False))
                if content and text:
                    content.append({"type": "text", "text": text})
                messages.append({"role": "user", "content": content or text})
            case AssistantText(text):
                reply("content", "tool_calls")["content"] = text
            case Reasoning(text, sealed):
                extras.update((x["tool_call"], x["extra"]) for x in sealed if "tool_call" in x)
                message = reply("content", "tool_calls", reasoning or "")
                if reasoning:
                    message[reasoning] = text
            case ToolUse(call):
                message = reply()
                if reasoning:
                    # DeepSeek refuses calls without it, also those of other models.
                    message.setdefault(reasoning, "")
                function = {"name": call.name, "arguments": call.arguments or "{}"}
                message.setdefault("tool_calls", []).append(
                    {"id": call.id, "type": "function", "function": function}
                    | extras.get(call.id, {})
                )
            case ToolResult(call, files):
                messages.append({"role": "tool", "tool_call_id": call.id, "content": item.text})
                if files:
                    pictures += (
                        part
                        for part in _parts(item.parts(documents=False))
                        if part["type"] != "text"
                    )
            case Verbatim():
                # Only for the service that wrote it.
                pass
    show()
    return messages


def _parts(parts: Iterable[tuple[str, str]]) -> list[Json]:
    return [
        {"type": "text", "text": data}
        if mime == "text/plain"
        else {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}
        for mime, data in parts
    ]


class Decoder:
    """Makes sense of a reply's events."""

    def __init__(self) -> None:
        self._calls: list[tuple[Any, Call, Json]] = []
        """The tool calls so far: which one it is for the service, the call, and
        what else the service said of it."""
        self._usage: Json = {}
        self._reason: str | None = None

    def decode(self, event: Json) -> Iterator[Event]:
        match event:
            # Services can fail after sending 200.
            case {"error": {"message": _} as error}:
                raise api_error(error)
            case {"error": error} if error:
                raise api_error({"message": str(error)})
            case _:
                pass
        if event is END_OF_REPLY:
            yield from self._end()
            return
        self._usage = event.get("usage") or self._usage
        for choice in event.get("choices") or ():
            delta: Json = choice.get("delta") or {}
            # Some send the same in both.
            if thought := delta.get("reasoning_content") or delta.get("reasoning"):
                yield Thinking(thought)
            if text := delta.get("content") or delta.get("refusal"):
                yield Answer(text)
            for part in delta.get("tool_calls") or ():
                self._add(part)
            self._reason = choice.get("finish_reason") or self._reason

    def _add(self, part: Json) -> None:
        index, id = part.get("index"), part.get("id")
        function: Json = part.get("function") or {}
        extra = {k: v for k, v in part.items() if k not in ("index", "id", "type", "function")}
        for known, call, more in reversed(self._calls):
            # Some number all calls alike, and only their ids differ.
            if known == index and id in (None, "", call.id):
                call.name += function.get("name") or "" if not call.name else ""
                call.arguments += function.get("arguments") or ""
                more.update(extra)
                return
        call = Call(
            id=id or f"call_{uuid4().hex}",
            name=function.get("name") or "",
            arguments=function.get("arguments") or "",
        )
        self._calls.append((index, call, extra))

    def _end(self) -> Iterator[Event]:
        if self._reason is None:
            # The connection broke.
            return
        if self._reason == "content_filter":
            raise FerriteError("the service ended the reply early: content_filter")
        cut_off = self._reason == "length"
        # The last call of a reply that was cut off is not complete.
        for _, call, extra in () if cut_off else self._calls:
            if extra:
                # Gemini wants its signature back.
                yield Sealed({"tool_call": call.id, "extra": extra})
            yield CallMade(call)
        read: Json = self._usage.get("prompt_tokens_details") or {}
        written: Json = self._usage.get("completion_tokens_details") or {}
        yield Done(
            input_tokens=self._usage.get("prompt_tokens") or 0,
            output_tokens=self._usage.get("completion_tokens") or 0,
            reasoning_tokens=written.get("reasoning_tokens"),
            cut_off=cut_off,
            cached_tokens=read.get("cached_tokens") or 0,
        )
