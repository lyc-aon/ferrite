"""The services models can come from."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable
from contextlib import aclosing
from dataclasses import dataclass, field

import httpx
from pydantic import BaseModel, ValidationError

from ferrite.auth import Auth
from ferrite.backends import anthropic, http, responses, sse
from ferrite.errors import FerriteError
from ferrite.models import Answer, Done, Effort, Event, Json, Model, Provider, Request


class Settings(BaseModel):
    """What ferrite remembers between runs."""

    model: tuple[Provider, str] | None = None
    suggest: bool | None = None
    """Whether to suggest the next message; yes if never set."""

    @property
    def suggests(self) -> bool:
        return self.suggest is not False


@dataclass
class Catalog:
    models: list[Model] = field(default_factory=list[Model])
    problems: list[str] = field(default_factory=list[str])
    """Why some models may be missing."""

    def find(self, provider: Provider, id: str) -> Model | None:
        found = (model for model in self.models if (model.provider, model.id) == (provider, id))
        return next(found, None)

    def choose(self, wanted: str | None, settings: Settings) -> Model:
        """The model to start with: the one asked for, else the last one used,
        else the first."""
        if wanted is not None:
            # Some servers answer requests for unknown models anyway.
            for model in self.models:
                if model.id == wanted:
                    return model
            raise self._missing(f"no model called {wanted}")
        if settings.model and (model := self.find(*settings.model)):
            return model
        if not self.models:
            raise self._missing("no models found")
        return self.models[0]

    def _missing(self, error: str) -> FerriteError:
        return FerriteError("; ".join([error, *self.problems]))


@dataclass
class Backends:
    server: anthropic.Client
    chatgpt: responses.Client
    claude: anthropic.Subscription

    @property
    def accounts(self) -> tuple[Auth, ...]:
        return self.chatgpt.auth, self.claude.auth

    async def catalog(self) -> Catalog:
        """Every model on offer."""
        catalog = Catalog()

        async def listed(name: str, models: Awaitable[list[Model]]) -> list[Model]:
            try:
                return await models
            except ValidationError:
                catalog.problems.append(f"{name}: unexpected answer")
            except (FerriteError, httpx.TransportError) as error:
                catalog.problems.append(f"{name}: {error}")
            return []

        for models in await asyncio.gather(
            listed("model server", self.server.models()),
            listed("ChatGPT", self.chatgpt.models()),
            listed("Anthropic", self.claude.models()),
        ):
            catalog.models += models
        return catalog

    async def stream(self, provider: Provider, body: Json) -> AsyncGenerator[Event]:
        """Asks for a reply. It is complete only once `Done` arrives, so a
        connection that closes before then is an error. Closing the generator
        closes the connection, which makes the server stop generating."""
        match provider:
            case Provider.SERVER:
                reply, decoder = self.server.reply(body), anthropic.Decoder()
            case Provider.ANTHROPIC:
                reply, decoder = self.claude.reply(body), anthropic.Decoder(subscription=True)
            case Provider.CHATGPT:
                reply, decoder = self.chatgpt.reply(body), responses.Decoder()
        try:
            async with reply as response:
                async for data in sse.events(response.aiter_bytes()):
                    event = decoder.decode(http.parse(data))
                    if event is not None:
                        yield event
                    if isinstance(event, Done):
                        return
        except httpx.TransportError as error:
            raise FerriteError("reply interrupted") from error
        raise FerriteError("server closed the connection mid-reply")

    async def text(self, provider: Provider, body: Json) -> tuple[str, bool]:
        """The whole answer, and whether it was cut off."""
        answer = ""
        async with aclosing(self.stream(provider, body)) as events:
            async for event in events:
                match event:
                    case Answer(text):
                        answer += text
                    case Done(cut_off=cut_off):
                        return answer, cut_off
                    case _:
                        pass
        raise AssertionError("a reply ends with `Done` or an error")


def request_body(provider: Provider, request: Request) -> Json:
    """The request in the service's format."""
    match provider:
        case Provider.SERVER:
            return anthropic.body(request)
        case Provider.ANTHROPIC:
            return anthropic.body(request, subscription=True)
        case Provider.CHATGPT:
            return responses.body(request)


def with_effort(provider: Provider, body: Json, effort: Effort) -> Json:
    """The same request with another effort."""
    match provider:
        case Provider.SERVER | Provider.ANTHROPIC:
            changed = {"output_config": {"effort": effort}}
        case Provider.CHATGPT:
            changed = {"reasoning": {**body["reasoning"], "effort": effort}}
    return body | changed
