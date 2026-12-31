"""What every provider brings along: how to reach it, and what the chat has to
know about it. Each has a file here that says all of this in one place."""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable, Iterable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx

from ferrite.backends import sse
from ferrite.backends.http import LazyClient, check, parse, transport_error
from ferrite.errors import FerriteError
from ferrite.models import Effort, Event, Json, Model, Request, UserText

type Decode = Callable[[Json], Iterable[Event]]
"""Makes sense of one event of a reply. It ends with `Done`."""
type Handoff = Callable[[Request, str, str, Effort], Json]
"""Asks for a note at the end of a conversation, given what marks that end, the
instructions and the effort that would do."""

MAX_SHOWN = 16 * 1024 * 1024
"""The most that pictures and documents the model looked up may add to a request,
in bytes. Services refuse requests that are too large."""
_THINKING_ROOM = 32_768
"""What thinking about a long chat may need where it counts toward the reply."""


def _room(_: Model) -> tuple[int, int]:
    return MAX_SHOWN, 1000


@dataclass(frozen=True)
class Traits:
    """What sets a provider apart once it can be reached."""

    body: Callable[[Request], Json]
    """A request in its format."""
    with_effort: Callable[[Json, Effort], Json]
    """The same request with another effort."""
    decoder: Callable[[], Decode]
    """A new one for each reply."""
    handoff: Handoff | None = None
    """This has to leave what is cached as it was. `None` for services that lose
    little by starting over, such as a local server: then older reasoning is left out."""
    keeps_thinking: bool = False
    """It wants the thinking before plain answers back, not only before tool calls."""
    verbatim: bool = False
    """Replies go back to it just as it gave them."""
    pictures: Callable[[Model], tuple[int, int]] = _room
    """How much looked up pictures may take, in bytes, and how many there may be."""
    effort_notes: Callable[[str], bool] = lambda _: False
    """Whether the effort of a model can change with a note in the conversation."""


def single(decode: Callable[[Json], Event | None]) -> Decode:
    """For formats whose events never say more than one thing."""

    def each(data: Json) -> Iterable[Event]:
        event = decode(data)
        return () if event is None else (event,)

    return each


def asking_on(body: Callable[[Request], Json]) -> Handoff:
    """A handoff that only adds to the conversation. Forbidding tools or lowering
    the effort would lose what many services have cached."""

    def handoff(request: Request, end: str, instructions: str, _: Effort) -> Json:
        instructions += "\nDo not call tools. Return only the note."
        items = [*request.items, UserText(end), UserText(instructions)]
        spare = _THINKING_ROOM if request.spare is None else min(request.spare, _THINKING_ROOM)
        return body(replace(request, items=items, max_tokens=request.max_tokens + spare))

    return handoff


class Source(ABC):
    """Where models come from."""

    @abstractmethod
    def cache_path(self) -> Path | None:
        """Where to keep the list of models. `None` when signed out."""

    @abstractmethod
    async def models(self) -> list[Model]:
        """None when signed out."""

    @abstractmethod
    def events(self, body: Json) -> AsyncGenerator[Json]:
        """The events of a reply."""

    def restore(self, models: list[Model]) -> None:
        """Takes the models of an earlier list until there is a new one."""
        return None


class Client(Source):
    """One that is asked over plain HTTP."""

    def __init__(self, http: httpx.AsyncClient | LazyClient, base_url: str) -> None:
        self._http = http
        self._base_url = base_url.rstrip("/")

    async def _request_headers(self, body: Json | None) -> dict[str, str]:
        return {}

    async def _check(self, response: httpx.Response) -> None:
        await check(response)

    @abstractmethod
    def reply(self, body: Json) -> AbstractAsyncContextManager[httpx.Response]: ...

    async def events(self, body: Json) -> AsyncGenerator[Json]:
        async with self.reply(body) as response:
            async for data in sse.events(response.aiter_bytes()):
                yield parse(data)

    @asynccontextmanager
    async def _send(self, method: str, path: str, **options: Any) -> AsyncGenerator[httpx.Response]:
        headers = await self._request_headers(options.get("json")) | options.pop("headers", {})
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
