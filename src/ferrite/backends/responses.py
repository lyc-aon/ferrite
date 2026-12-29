"""The OpenAI Responses API, on the user's ChatGPT plan.

https://developers.openai.com/siwc/token-sharing-open-source
"""

from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from ferrite import tools
from ferrite.auth import Auth
from ferrite.backends import cache
from ferrite.backends.http import MODELS_TIMEOUT, LazyClient, api_error, check, transport_error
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
    Sealed,
    Thinking,
    ToolResult,
    ToolUse,
    UserText,
)

USAGE_URL = "https://chatgpt.com/settings/usage"
"""Where users see and limit what ferrite uses of their plan."""

_EXPLANATIONS = {
    "subscription_sharing_usage_limit_exceeded": (
        "ChatGPT usage limit reached. It may be your plan's, or the one set for ferrite: "
        + USAGE_URL
    ),
    "subscription_sharing_user_not_eligible": (
        "this ChatGPT account or workspace does not allow using its plan in other apps"
    ),
    "subscription_sharing_usage_unavailable": (
        "OpenAI could not check your ChatGPT plan just now; try again in a moment"
    ),
    "subscription_sharing_user_unavailable": (
        "OpenAI could not check your ChatGPT plan just now; try again in a moment"
    ),
    "subscription_sharing_invalid_user": "OpenAI rejected the sign-in; run /login again",
}
"""What to do about errors whose own message does not say."""


class _Level(BaseModel):
    effort: str


class _Entry(BaseModel):
    slug: str
    display_name: str
    visibility: str | None = None
    context_window: int | None = None
    supported_reasoning_levels: list[_Level] = []


class _Models(BaseModel):
    models: list[_Entry]


class Client:
    def __init__(self, http: httpx.AsyncClient | LazyClient, base_url: str, auth: Auth) -> None:
        self._http = http
        self._base_url = base_url
        self.auth = auth

    def cache_path(self) -> Path | None:
        scope = self.auth.cache_scope()
        return cache.path(Provider.CHATGPT, self._base_url, scope) if scope else None

    async def models(self) -> list[Model]:
        """The account's models; none when signed out."""
        if self.auth.email() is None:
            return []
        async with self._send("GET", "/models", timeout=MODELS_TIMEOUT) as response:
            listed = _Models.model_validate_json(await response.aread())
        return [
            Model(
                provider=Provider.CHATGPT,
                id=entry.slug,
                name=entry.display_name,
                context_len=entry.context_window,
                efforts=_efforts(entry.supported_reasoning_levels),
            )
            for entry in listed.models
            if entry.visibility == "list"
        ]

    @asynccontextmanager
    async def reply(self, body: Json) -> AsyncGenerator[httpx.Response]:
        async with self._send("POST", "/responses", json=body) as response:
            yield response

    @asynccontextmanager
    async def _send(self, method: str, path: str, **options: Any) -> AsyncGenerator[httpx.Response]:
        headers = {"authorization": f"Bearer {await self.auth.token()}"}
        if key := options.get("json", {}).get("prompt_cache_key"):
            # On a ChatGPT plan only this leads back to the machine with the
            # cache. The key in the body does not, whatever the API docs say.
            headers["session_id"] = key
        request = self._http.stream(method, self._base_url + path, headers=headers, **options)
        connected = False
        try:
            async with request as response:
                connected = True
                await check(response, _EXPLANATIONS.get)
                yield response
        except httpx.TransportError as error:
            message = "reply interrupted" if connected else "cannot reach OpenAI"
            raise transport_error(message, error) from error


def _efforts(levels: list[_Level]) -> tuple[Effort, ...]:
    names = {"off" if level.effort == "none" else level.effort for level in levels}
    # What every current model takes, if it does not say.
    names = names & set(Effort) or {"low", "medium", "high"}
    return tuple(effort for effort in Effort if effort in names)


def body(request: Request) -> Json:
    """The plan route takes no reply limit, so `max_tokens` is left out."""
    body: Json = {
        "model": request.model,
        "input": _input(request.items),
        # Lets the model pick up its reasoning after using a tool.
        "include": ["reasoning.encrypted_content"],
        "tools": [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
                "strict": False,
            }
            for tool in (tools.ALL if request.definitions is None else request.definitions)
        ],
        "tool_choice": "auto" if request.tools else "none",
        "reasoning": {
            "effort": "none" if request.effort == Effort.OFF else request.effort,
            "summary": "auto",
        },
        "store": False,
        "stream": True,
    }
    if request.cache:
        body["prompt_cache_key"] = request.cache
    if request.system is not None:
        if request.cache:
            # Models since GPT-6.2 read `instructions` last and never cache them.
            body["input"].insert(0, {"role": "developer", "content": request.system})
        else:
            body["instructions"] = request.system
    return body


def handoff(request: Request, end: str, instructions: str, effort: Effort) -> Json:
    """Asks for a note at the end of the conversation, leaving what is cached of
    it as it was. `tool_choice` is not part of that, but the effort is."""
    payload = body(request)
    payload["tool_choice"] = "none"
    if effort != request.effort and request.model.startswith("gpt-6"):
        update = {"type": "configuration_update", "reasoning": {"effort": effort}}
        payload["input"].append(update)
    payload["input"] += [
        {"role": "user", "content": end},
        {"role": "developer", "content": instructions},
    ]
    return payload


def _input(items: Iterable[Item]) -> list[Json]:
    entries: list[Json] = []
    for item in items:
        match item:
            case UserText(text, files) if files:
                content = [
                    part for file in files for part in _parts(file.parts(documents=True), file.name)
                ]
                if text:
                    content.append({"type": "input_text", "text": text})
                entries.append({"role": "user", "content": content})
            case UserText(text):
                entries.append({"role": "user", "content": text})
            case AssistantText(text):
                entries.append({"role": "assistant", "content": text})
            case Reasoning(sealed=sealed):
                entries.extend(sealed)
            case ToolUse(call):
                entries.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                )
            case ToolResult(call, files):
                output = _parts(item.parts(documents=True), files[0].name) if files else item.text
                entries.append(
                    {"type": "function_call_output", "call_id": call.id, "output": output}
                )
    return entries


def _parts(parts: Iterable[tuple[str, str]], name: str) -> list[Json]:
    """`name` is that of the document, if there is one."""
    made: list[Json] = []
    for mime, data in parts:
        url = f"data:{mime};base64,{data}"
        match mime:
            case "text/plain":
                made.append({"type": "input_text", "text": data})
            case "application/pdf":
                made.append({"type": "input_file", "filename": name, "file_data": url})
            case _:
                made.append({"type": "input_image", "image_url": url})
    return made


class Decoder:
    """Makes sense of a reply's events."""

    def __init__(self) -> None:
        self._summarized = False
        """A summary part has been shown, so the next one starts a paragraph."""

    def decode(self, event: Json) -> Event | None:
        """`None` for events that say nothing about the reply."""
        match event:
            case {"type": "response.output_item.added", "item": {"type": "reasoning"}}:
                # The first summary can take ten seconds more, and may never come.
                return Thinking("")
            case {"type": "response.output_item.done", "item": {"type": "reasoning"} as item}:
                return Sealed(item)
            case {"type": "response.output_item.done", "item": {"type": "function_call"} as item}:
                return CallMade(
                    Call(
                        id=item.get("call_id", ""),
                        name=item.get("name", ""),
                        arguments=item.get("arguments", ""),
                    )
                )
            case {"type": "response.reasoning_summary_part.added"} if self._summarized:
                return Thinking("\n\n")
            case {"type": "response.reasoning_summary_text.delta", "delta": str(text)}:
                self._summarized = True
                return Thinking(text)
            case {
                "type": "response.output_text.delta" | "response.refusal.delta",
                "delta": str(text),
            }:
                return Answer(text)
            case {"type": "response.completed", "response": {**response}}:
                return _done(response, cut_off=False)
            case {
                "type": "response.incomplete",
                "response": {"incomplete_details": {"reason": str(reason)}},
            } if reason != "max_output_tokens":
                raise FerriteError(f"OpenAI ended the reply early: {reason}")
            case {"type": "response.incomplete", "response": {**response}}:
                return _done(response, cut_off=True)
            case {"type": "error", "message": str()}:
                raise api_error(event, _EXPLANATIONS.get)
            case {"type": "response.failed", "response": {"error": {"message": _} as error}} | {
                "type": "error",
                "error": {"message": _} as error,
            }:
                raise api_error(error, _EXPLANATIONS.get)
            case {"type": "response.failed" | "error"}:
                raise FerriteError("OpenAI could not finish the reply")
            case _:
                return None


def _done(response: Json, *, cut_off: bool) -> Done:
    usage: Json = response.get("usage") or {}
    inputs: Json = usage.get("input_tokens_details") or {}
    details: Json = usage.get("output_tokens_details") or {}
    return Done(
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        reasoning_tokens=details.get("reasoning_tokens"),
        cut_off=cut_off,
        cached_tokens=inputs.get("cached_tokens") or 0,
    )
