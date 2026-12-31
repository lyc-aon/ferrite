"""What the services have in common: failing, and saying so."""

import asyncio
import json
import math
import ssl
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from ferrite.backends.retry import TransientError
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
    text = (await response.aread()).decode(errors="replace")
    try:
        body = json.loads(text)
    except ValueError:
        body = None
    match body:
        case {"error": {**error}}:
            error.setdefault("message", text)
        case {"message": str()}:
            error = body
        case {"detail": str(detail)}:
            error = {"message": detail}
        case _:
            error = {"message": text}
    raise api_error(error, explain, response)


def transport_error(message: str, error: httpx.TransportError) -> FerriteError:
    cause: BaseException | None = error
    while cause:
        if isinstance(cause, ssl.SSLCertVerificationError) or "certificate verify failed" in str(
            cause
        ).lower().replace("_", " "):
            return FerriteError(message)
        cause = cause.__cause__
    if isinstance(error, httpx.NetworkError | httpx.TimeoutException | httpx.RemoteProtocolError):
        return TransientError(message)
    return FerriteError(message)


def retry_after(headers: httpx.Headers) -> float | None:
    for key, divisor in (("retry-after-ms", 1000), ("retry-after", 1)):
        if value := headers.get(key):
            try:
                delay = float(value) / divisor
            except ValueError:
                if divisor != 1:
                    continue
                try:
                    delay = parsedate_to_datetime(value).timestamp() - time.time()
                except (ValueError, OverflowError, OSError):
                    continue
            if math.isfinite(delay) and delay >= 0:
                return delay
    return None


_TRANSIENT = {408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}
_STREAM_ERRORS = {
    "rate_limit_error": 429,
    "rate_limit_exceeded": 429,
    "server_error": 500,
    "api_error": 500,
    "overloaded_error": 529,
    "timeout_error": 408,
}


def api_error(
    error: dict[str, Any], explain: Explain = lambda _: None, response: httpx.Response | None = None
) -> FerriteError:
    """HTTP errors and errors arriving inside a successful event stream."""
    message = str(error["message"])
    lower = message.lower()
    code = str(error.get("code") or error.get("type") or "")
    if code == "context_length_exceeded" or any(
        words in lower
        for words in (
            "maximum context length",
            "prompt is too long",
            "context window",
            "model token limit",
        )
    ):
        return TooLongError(message)
    if explanation := explain(code):
        return FerriteError(explanation)
    after = None
    if response is not None:
        status = response.status_code
        message = f"{status} {response.reason_phrase}: {message}"
        after = retry_after(response.headers)
    else:
        status = _STREAM_ERRORS.get(code)
        if code.isascii() and len(code) == 3 and code.isdigit():
            status = int(code)
        if code in ("", "error") and any(
            part in lower
            for part in ("upstream connect error", "reset before headers", "overloaded")
        ):
            status = 503
    if status not in _TRANSIENT:
        return FerriteError(message)
    # A 429 can also mean the subscription or billing period is exhausted.
    limits = ("quota", "usage limit", "monthly limit", "weekly limit", "credit balance")
    detail = f"{code} {error.get('type', '')} {lower}".lower().replace("_", " ")
    if any(limit in detail for limit in limits) or code in {
        "authentication_error",
        "permission_error",
        "invalid_request_error",
        "billing_hard_limit_reached",
        "model_not_found",
        "invalid_api_key",
    }:
        return FerriteError(message)
    if after is not None:
        message += f" · retry in {math.ceil(after)}s"
    return TransientError(message, status=status, after=after or 0)
