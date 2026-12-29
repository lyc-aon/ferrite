"""What the services have in common: failing, and saying so."""

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx

from ferrite.errors import FerriteError, TooLongError

MODELS_TIMEOUT = 10.0
"""Keeps a hanging service from holding up the list of models."""

type Explain = Callable[[str], str | None]
"""What to tell the user about an error code, if it is a known one."""


def client() -> httpx.AsyncClient:
    # A model may think for as long as it likes before it says anything.
    return httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))


class LazyClient:
    """Share one connection pool, but don't load TLS roots before the first frame."""

    _opening: asyncio.Task[httpx.AsyncClient] | None = None

    async def _pool(self) -> httpx.AsyncClient:
        if self._opening is None:
            self._opening = asyncio.create_task(asyncio.to_thread(client))
        # An interrupted request mustn't cancel another provider's connection.
        return await asyncio.shield(self._opening)

    @asynccontextmanager
    async def stream(self, method: str, url: str, **options: Any) -> AsyncGenerator[httpx.Response]:
        pool = await self._pool()
        async with pool.stream(method, url, **options) as response:
            yield response

    async def get(self, url: str, **options: Any) -> httpx.Response:
        pool = await self._pool()
        return await pool.get(url, **options)

    async def post(self, url: str, **options: Any) -> httpx.Response:
        pool = await self._pool()
        return await pool.post(url, **options)

    async def aclose(self) -> None:
        if self._opening is not None:
            pool = await self._opening
            await pool.aclose()


def parse(data: bytes) -> Any:
    """Parses one event's JSON."""
    try:
        return json.loads(data)
    except ValueError:
        text = data.decode(errors="replace")
        raise FerriteError(f"unexpected event: {text}") from None


async def check(response: httpx.Response, explain: Explain = lambda _: None) -> None:
    """Turns an unsuccessful response into an error with the service's own
    explanation."""
    if response.is_success:
        return
    status = f"{response.status_code} {response.reason_phrase}"
    text = (await response.aread()).decode(errors="replace")
    try:
        body = json.loads(text)
    except ValueError:
        body = None
    match body:
        case {"error": {"message": str()} as error}:
            raise api_error(error, explain, status)
        case {"detail": str(detail)}:
            raise FerriteError(f"{status}: {detail}")
        case _:
            raise FerriteError(f"{status}: {text}")


def api_error(
    error: dict[str, Any], explain: Explain = lambda _: None, status: str | None = None
) -> FerriteError:
    """An error for the user from one that a service describes."""
    message = str(error["message"])
    # Some servers send the HTTP status as a number.
    code = error.get("code")
    code = code if isinstance(code, str) else ""
    # Servers without codes only say so in words.
    too_long = ("maximum context length", "prompt is too long")
    if code == "context_length_exceeded" or any(words in message for words in too_long):
        return TooLongError(message)
    if explanation := explain(code):
        return FerriteError(explanation)
    return FerriteError(f"{status}: {message}" if status else message)
