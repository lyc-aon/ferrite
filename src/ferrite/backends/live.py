"""A connection to the Responses API that stays open between the requests of a chat.

The service remembers what was said on it. So a request only has to say what is
new, and a message can reach the model while it works.
https://developers.openai.com/api/docs/guides/websocket-mode
https://developers.openai.com/api/docs/guides/steering
"""

import asyncio
import json
import time
from collections.abc import AsyncGenerator

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.protocol import State

from ferrite.backends.retry import TransientError
from ferrite.models import Json

_MAX_AGE = 55 * 60
"""The service hangs up after an hour."""
_TRUSTED = 20
"""After this many seconds of silence, first see whether anyone is still there."""
_PATIENCE = 10
"""How long to wait for the word on a message, in seconds."""
_GONE = ("previous_response_not_found", "websocket_connection_limit_reached")
ENDS = ("response.completed", "response.incomplete", "response.failed", "error")

type Owner = tuple[str | None, str]
"""The account and the chat."""


class LostError(TransientError):
    """The connection went before it brought anything of the reply. The same
    request can go out in full on another."""


class Line:
    def __init__(self, socket: ClientConnection, owner: Owner) -> None:
        self.owner = owner
        self.headers = socket.response.headers if socket.response else None
        self._socket = socket
        self._opened = self._used = time.monotonic()
        self._last: str | None = None
        """The reply that the next request can go on from."""
        self._known: list[Json] = []
        """All that was said up to there, as a full request has it."""
        self._settings: tuple[object, ...] = ()
        self._asked = False
        """Whether it has been used."""
        self._current: str | None = None
        """The reply on its way."""
        self._offer: tuple[Json, asyncio.Future[bool]] | None = None
        """A message for it that the service has not answered yet."""
        self._taken: Json | None = None
        """One that it took. The model gets it next, without being asked again."""

    @classmethod
    async def open(cls, url: str, headers: dict[str, str], owner: Owner) -> "Line | None":
        """`None` if that does not work here."""
        agent = headers.pop("user-agent")
        headers["openai-beta"] = "responses_websockets=2026-02-06"
        try:
            socket = await connect(
                url, additional_headers=headers, user_agent_header=agent, max_size=None
            )
        except (OSError, TimeoutError, WebSocketException):
            return None
        return cls(socket, owner)

    def hang_up(self) -> None:
        """At once, which makes the service stop as well."""
        self._socket.transport.abort()

    async def takes(self, body: Json) -> bool:
        """Whether `body` can go out here."""
        now = time.monotonic()
        if now - self._opened > _MAX_AGE or self._socket.state is not State.OPEN:
            return False
        # It only takes a new document as the first thing on a connection.
        known, said = len(self._known), body["input"]
        if said[:known] == self._known:
            said = said[known:]
        if self._asked and any(map(_has_document, said)):
            return False
        # The service goes on with a message it took, whatever comes next.
        if self._taken is not None and self._news(body) is None:
            return False
        if now - self._used > _TRUSTED:
            try:
                async with asyncio.timeout(2):
                    await (await self._socket.ping())
            except (TimeoutError, ConnectionClosed):
                return False
        return True

    def _news(self, body: Json) -> list[Json] | None:
        """What `body` says beyond what is known here, without the message that
        was taken. `None` if it is not a continuation."""
        known, said = len(self._known), body["input"]
        if (
            self._last is None
            or _settings(body) != self._settings
            or said[:known] != self._known
            or len(said) == known
        ):
            return None
        news: list[Json] = said[known:]
        if self._taken is not None:
            if self._taken not in news:
                return None
            news.remove(self._taken)
            # Without results to wait for, the service has gone on already.
            if news and not any(str(x.get("type")).endswith("_output") for x in news):
                return None
        return news

    async def reply(self, body: Json) -> AsyncGenerator[Json]:
        """The events of the reply to `body`, up to one of `ENDS`."""
        news, last, taken = self._news(body), self._last, self._taken
        self._last = self._taken = None
        self._asked = True
        request = {k: v for k, v in body.items() if k != "stream"} | {"type": "response.create"}
        if news is not None:
            request |= {"previous_response_id": last, "input": news}
        output: list[Json] = []
        started = False
        try:
            if news != []:
                await self._socket.send(json.dumps(request))
            while True:
                event = await self._receive()
                match event:
                    case {"type": "response.steer.failed"} if taken and not started:
                        # It could not go on by itself after all.
                        if news == []:
                            await self._socket.send(json.dumps(request | {"input": [taken]}))
                        taken = None
                        continue
                    case {"type": str(kind)} if kind.startswith("response.steer."):
                        continue
                    case {"type": "error", "error": {"code": code}} if (
                        code in _GONE and not started
                    ):
                        raise LostError("the connection has run out")
                    case {"type": "response.created", "response": {"id": str(id)}}:
                        started, self._current = True, id
                    case {"type": "response.output_item.done", "item": {**item}}:
                        output.append(item)
                    case {"type": "response.completed" | "response.incomplete"}:
                        id, self._current = self._current, None
                        await self._settle()
                        self._last, self._known = id, [*body["input"], *output]
                        self._settings, self._used = _settings(body), time.monotonic()
                    case _:
                        pass
                yield event
                if event.get("type") in ENDS:
                    return
        except ConnectionClosed as error:
            if not started:
                raise LostError("the connection was lost") from error
            raise TransientError("reply interrupted") from error
        finally:
            self._current = None
            self._answer(taken=False)

    async def _receive(self) -> Json:
        event = json.loads(await self._socket.recv())
        match event:
            case {"type": "response.steer.accepted"}:
                self._answer(taken=True)
            case {"type": "response.steer.failed"}:
                self._answer(taken=False)
            case _:
                pass
        return event

    async def _settle(self) -> None:
        """The word on a message can come after the reply it was for."""
        try:
            async with asyncio.timeout(_PATIENCE):
                while self._offer:
                    await self._receive()
        except TimeoutError:
            # It may have been taken or not. A new connection leaves no doubt.
            self._opened = -_MAX_AGE

    def _answer(self, *, taken: bool) -> None:
        if self._offer:
            (item, answer), self._offer = self._offer, None
            if taken:
                self._taken = item
            if not answer.done():
                answer.set_result(taken)

    async def steer(self, item: Json) -> bool:
        """Gives the model a message while it replies. Returns whether the service
        took it: then the next request has to have it too."""
        if self._current is None or self._offer or self._taken is not None or _has_document(item):
            return False
        answer = asyncio.get_running_loop().create_future()
        self._offer = item, answer
        steer = {"type": "response.steer", "previous_response_id": self._current, "input": [item]}
        try:
            await self._socket.send(json.dumps(steer))
        except ConnectionClosed:
            return False
        return await answer


def _has_document(item: Json) -> bool:
    parts: list[Json] | str | None = item.get("content", item.get("output"))
    return isinstance(parts, list) and any(part.get("type") == "input_file" for part in parts)


def _settings(body: Json) -> tuple[object, ...]:
    return body["model"], body["tools"]
