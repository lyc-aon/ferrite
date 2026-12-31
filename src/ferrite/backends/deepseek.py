"""DeepSeek's own API, in the Anthropic Messages format.

It caches by itself. What is cached belongs to one effort level, and is lost if
`tool_choice` changes or earlier thinking is left out.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import httpx
from pydantic import BaseModel

from ferrite.backends import anthropic, cache
from ferrite.backends.http import MODELS_TIMEOUT, LazyClient, check
from ferrite.backends.service import MAX_SHOWN, Traits, asking_on, single
from ferrite.keys import KeyAuth, KeyService
from ferrite.models import Effort, Json, Model, Provider

_LEVELS = [effort for effort in Effort if effort not in (Effort.AUTO, Effort.OFF)]
_EXPLANATIONS = {"authentication_error": "DeepSeek does not accept the key; use /login"}


class _Levels(BaseModel):
    supported_levels: list[str] = []


class _Entry(BaseModel):
    id: str
    name: str | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None
    effort: _Levels = _Levels()


class _Models(BaseModel):
    data: list[_Entry]


class Client(anthropic.Client):
    url = "https://api.deepseek.com"
    service = KeyService(
        Provider.DEEPSEEK,
        page="https://platform.deepseek.com/api_keys",
        check=f"{url}/v1/models",
        variable="DEEPSEEK_API_KEY",
    )

    def __init__(self, http: httpx.AsyncClient | LazyClient, auth: KeyAuth) -> None:
        super().__init__(http, self.url)
        self.auth = auth

    def cache_path(self) -> Path | None:
        key = self.auth.find()
        return cache.path(Provider.DEEPSEEK, self._base_url, key) if key else None

    async def _request_headers(self, body: Json | None) -> dict[str, str]:
        return {**self._headers, "authorization": f"Bearer {self.auth.key()}"}

    async def _check(self, response: httpx.Response) -> None:
        await check(response, _EXPLANATIONS.get)

    async def models(self) -> list[Model]:
        if not self.auth.find():
            return []
        async with self._send("GET", "/v1/models", timeout=MODELS_TIMEOUT) as response:
            listed = _Models.model_validate_json(await response.aread())
        return [
            Model(
                provider=Provider.DEEPSEEK,
                id=entry.id,
                name=entry.name or entry.id,
                context_len=entry.context_window,
                efforts=(
                    Effort.OFF,
                    *(x for x in _LEVELS if x in entry.effort.supported_levels),
                ),
                max_tokens=entry.max_output_tokens,
            )
            for entry in listed.data
        ]

    @asynccontextmanager
    async def reply(self, body: Json) -> AsyncGenerator[httpx.Response]:
        async with self._send("POST", "/anthropic/v1/messages", json=body) as response:
            yield response


_body = partial(anthropic.body, signed=True)
TRAITS = Traits(
    body=_body,
    with_effort=anthropic.with_effort,
    decoder=lambda: single(anthropic.Decoder().decode),
    handoff=asking_on(_body),
    keeps_thinking=True,
    pictures=lambda _: (MAX_SHOWN, 600),
)
