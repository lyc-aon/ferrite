"""The services models can come from."""

import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from dataclasses import dataclass, field

import httpx
from pydantic import ValidationError

from ferrite.auth import Auth
from ferrite.backends import anthropic, cache, deepseek, responses, retry
from ferrite.errors import FerriteError
from ferrite.keys import KeyAuth
from ferrite.models import (
    Answer,
    CallMade,
    Done,
    Effort,
    Event,
    Json,
    Model,
    Provider,
    Request,
    UserText,
)
from ferrite.preferences import Settings as Settings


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
        if model := self.preferred(wanted, settings):
            return model
        if wanted is not None:
            raise self._missing(f"no model called {wanted}")
        if not self.models:
            raise self._missing("no models found")
        return self.models[0]

    def preferred(self, wanted: str | None, settings: Settings) -> Model | None:
        """Never substitute a different model on a partial or cached list."""
        if wanted is not None:
            return next((m for m in self.models if m.id == wanted), None)
        if settings.model:
            return self.find(*settings.model)
        return self.models[0] if self.models else None

    def startup(
        self, wanted: str | None, settings: Settings, *, explicit_server: bool
    ) -> Model | None:
        model = self.preferred(wanted, settings)
        # Don't use a cloud default while a newly specified server is still unknown.
        if (
            explicit_server
            and model
            and model.provider != Provider.SERVER
            and not any(m.provider == Provider.SERVER for m in self.models)
        ):
            return None
        return model

    def _missing(self, error: str) -> FerriteError:
        return FerriteError("; ".join([error, *self.problems]))


@dataclass
class Backends:
    server: anthropic.Client
    chatgpt: responses.Client
    claude: anthropic.Subscription
    deepseek: deepseek.Client
    ratings: dict[tuple[Model, bytes], Effort] = field(
        default_factory=dict[tuple[Model, bytes], Effort]
    )
    """Recent auto decisions for this run. Keys contain digests, not prompts."""

    @property
    def accounts(self) -> tuple[Auth | KeyAuth, ...]:
        return self.chatgpt.auth, self.claude.auth, self.deepseek.auth

    @property
    def _sources(self) -> dict[Provider, anthropic.Client | responses.Client]:
        return {
            Provider.SERVER: self.server,
            Provider.CHATGPT: self.chatgpt,
            Provider.ANTHROPIC: self.claude,
            Provider.DEEPSEEK: self.deepseek,
        }

    def cached(self) -> Catalog:
        """A provisional list for the first frame, scoped to the current accounts."""
        catalog = Catalog()
        for provider, source in self._sources.items():
            try:
                file = source.cache_path()
            except FerriteError:
                continue  # Report the broken account during discovery.
            models = cache.read(file, provider) if file else []
            if provider == Provider.ANTHROPIC:
                self.claude.restore(models)
            catalog.models.extend(models)
        return catalog

    async def catalog(
        self, ready: Callable[[Provider, list[Model]], None] | None = None
    ) -> Catalog:
        """Refresh independently, preserving provider priority in the final list."""
        catalog = Catalog()
        sources = self._sources

        async def listed(provider: Provider) -> list[Model]:
            source = sources[provider]
            name = "model server" if provider == Provider.SERVER else provider.source
            try:
                file = source.cache_path()
                models = await retry.run(source.models, scope=source.cache_path)
                # A different window may have changed accounts during the request.
                if file != source.cache_path():
                    raise FerriteError("account changed; refresh with /model")
            except ValidationError:
                catalog.problems.append(f"{name}: unexpected answer")
            except (FerriteError, httpx.TransportError) as error:
                catalog.problems.append(f"{name}: {error}")
            else:
                if ready:
                    ready(provider, models)
                if file:
                    await asyncio.to_thread(cache.save, file, models)
                return models
            return []

        for models in await asyncio.gather(*(listed(p) for p in sources)):
            catalog.models.extend(models)
        return catalog

    async def stream(self, provider: Provider, body: Json) -> AsyncGenerator[Event]:
        """Asks for a reply. It is complete only once `Done` arrives, so a
        connection that closes before then is an error. Closing the generator
        closes the connection, which makes the server stop generating."""
        match provider:
            case Provider.SERVER:
                events, decoder = self.server.events(body), anthropic.Decoder()
            case Provider.ANTHROPIC:
                events, decoder = self.claude.events(body), anthropic.Decoder(subscription=True)
            case Provider.CHATGPT:
                events, decoder = self.chatgpt.events(body), responses.Decoder()
            case Provider.DEEPSEEK:
                events, decoder = self.deepseek.events(body), anthropic.Decoder()
        async with aclosing(events):
            async for data in events:
                event = decoder.decode(data)
                if event is not None:
                    yield event
                if isinstance(event, Done):
                    return
        raise retry.TransientError("server closed the connection mid-reply")

    async def steer(self, provider: Provider, message: UserText) -> bool:
        """Gives the model a message while it replies, where that is possible.
        Returns whether it will get it: then the next request needs it too."""
        return provider == Provider.CHATGPT and await self.chatgpt.steer(message)

    def scope(self, provider: Provider) -> Callable[[], str | None] | None:
        match provider:
            case Provider.CHATGPT:
                return self.chatgpt.auth.cache_scope
            case Provider.ANTHROPIC:
                return self.claude.auth.cache_scope
            case Provider.DEEPSEEK:
                return self.deepseek.auth.find
            case Provider.SERVER:
                return None

    async def text(
        self,
        provider: Provider,
        body: Json,
        *,
        retries: int = 1,
        notify: retry.Notify | None = None,
    ) -> tuple[str, bool]:
        """An unpublished one-shot answer. Even partial text can be discarded."""
        return await retry.run(
            lambda: self._text(provider, body),
            retries=retries,
            notify=notify,
            scope=self.scope(provider),
        )

    async def _text(self, provider: Provider, body: Json) -> tuple[str, bool]:
        answer = ""
        async with aclosing(self.stream(provider, body)) as events:
            async for event in events:
                match event:
                    case Answer(text):
                        answer += text
                    case CallMade():
                        # Never run calls here, or accept their preamble as a summary.
                        return "", False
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
        case Provider.DEEPSEEK:
            return deepseek.body(request)


def with_effort(provider: Provider, body: Json, effort: Effort) -> Json:
    """The same request with another effort."""
    match provider:
        case Provider.SERVER | Provider.ANTHROPIC | Provider.DEEPSEEK:
            return anthropic.with_effort(body, effort)
        case Provider.CHATGPT:
            return body | {"reasoning": {**body["reasoning"], "effort": effort}}
