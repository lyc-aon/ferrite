"""Startup with temporary model lists and deliberately blocked discovery."""

import asyncio
import json
import time
from pathlib import Path

import httpx
import pytest
from conftest import STOP, Serve, events, make_model, text
from test_login import account
from test_tui import answer, until, write

from ferrite import store
from ferrite.app import App, Start
from ferrite.auth import Saved
from ferrite.backends import Catalog, Settings, anthropic, cache, http
from ferrite.chat import Chat
from ferrite.cli import _backends  # pyright: ignore[reportPrivateUsage]
from ferrite.errors import FerriteError
from ferrite.models import Effort, Model, Provider
from ferrite.tui import Tui


async def test_cached_chat_can_finish_before_refresh(serve: Serve, monkeypatch: pytest.MonkeyPatch):
    backends = serve(answer)
    [original] = (await backends.catalog()).models
    fresh = serve(answer)
    blocked = asyncio.Event()

    async def refresh() -> list[Model]:
        await blocked.wait()
        return [make_model(original.id, context_len=64_000)]

    monkeypatch.setattr(fresh.server, "models", refresh)
    app = App(fresh, Chat(), Settings(suggest=False))
    tui = Tui(app, Start.NEW)
    async with tui.run_test() as user:
        app.session.set_name("Test", own=True)
        assert app.chat.model == original and app.is_loading
        await write(user, tui, "hello")
        await until(user, lambda: bool(app.chat.turns) and not app.is_busy)
        assert app.chat.turns[0].answer == "You said hello" and app.is_loading
        blocked.set()
        await until(user, lambda: not app.is_loading)
        assert app.chat.model and app.chat.model.context_len == 64_000


async def test_cold_preference_does_not_wait_for_unrelated_provider(
    serve: Serve, monkeypatch: pytest.MonkeyPatch
):
    backends = serve(answer)
    blocked = asyncio.Event()

    async def slow() -> list[Model]:
        await blocked.wait()
        return []

    monkeypatch.setattr(backends.chatgpt, "models", slow)
    app = App(backends, Chat(), Settings(model=(Provider.SERVER, "org/m")))
    async with Tui(app, Start.NEW).run_test() as user:
        await until(user, lambda: app.chat.model is not None)
        assert app.is_loading and app.chat.model and app.chat.model.id == "org/m"
        blocked.set()
        await until(user, lambda: not app.is_loading)


async def test_removed_model_never_silently_switches_a_draft(
    serve: Serve, monkeypatch: pytest.MonkeyPatch
):
    backends = serve(answer)
    await backends.catalog()

    async def changed() -> list[Model]:
        return [make_model("different")]

    monkeypatch.setattr(backends.server, "models", changed)
    app = App(backends, Chat(), Settings())
    async with Tui(app, Start.NEW).run_test() as user:
        await until(user, lambda: not app.is_loading)
        assert app.chat.model is None and app.notice and "/model" in app.notice
        assert backends.cached().models == [make_model("different")]


async def test_changed_limits_wait_for_a_running_turn(
    serve: Serve, monkeypatch: pytest.MonkeyPatch
):
    original = make_model("m")
    fresh = make_model("m", context_len=64_000)
    release = asyncio.Event()
    refresh = asyncio.Event()

    async def models() -> list[Model]:
        await refresh.wait()
        return [fresh]

    async def stream():
        await release.wait()
        yield events(text("done"), STOP).encode()

    backends = serve(lambda _: httpx.Response(200, content=stream()))
    file = backends.server.cache_path()
    assert file
    cache.save(file, [original])
    monkeypatch.setattr(backends.server, "models", models)
    app = App(backends, Chat(), Settings(suggest=False))
    tui = Tui(app, Start.NEW)
    async with tui.run_test() as user:
        app.session.set_name("Test", own=True)
        await write(user, tui, "hello")
        await until(user, lambda: bool(app.chat.turns))
        refresh.set()
        await until(user, lambda: not app.is_loading)
        assert app.chat.model == original and app.is_busy
        release.set()
        await until(user, lambda: app.chat.model == fresh and not app.is_busy)
        assert app.chat.turns[0].answer == "done"


async def test_expiry_corruption_and_provider_scope(serve: Serve):
    backends = serve(answer)
    file = backends.server.cache_path()
    assert file is not None
    model = make_model()
    cache.save(file, [model])
    assert backends.cached().models == [model]
    assert file.stat().st_mode & 0o077 == 0
    assert not cache.read(file, Provider.CHATGPT)
    store.write(file, cache.Snapshot(saved=time.time() - 86401, models=[model]))
    assert not backends.cached().models
    file.write_text("invalid")
    assert not backends.cached().models
    await backends.catalog()
    assert backends.cached().models
    async with httpx.AsyncClient() as client:
        for url, key in (("http://other", None), ("http://server", "secret-key")):
            path = anthropic.Client(client, url, key).cache_path()
            assert path and not path.exists() and "secret-key" not in str(path)


async def test_account_cache_is_private_and_restores_claude_limits(
    config: Path, monkeypatch: pytest.MonkeyPatch
):
    path = config / "anthropic.json"
    saved = Saved(account=account(1), others=[account(2)])
    store.write(path, saved)
    sent: list[bytes] = []

    def reply(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/messages":
            sent.append(request.content)
            return httpx.Response(200, text=events(text("ok"), STOP))
        if request.url.host == "local":
            return httpx.Response(200, json={"data": []})
        entry = {
            "id": "claude",
            "max_tokens": 900,
            "capabilities": {
                "effort": {"high": {"supported": True}},
                "thinking": {"types": {"adaptive": {"supported": True}}},
            },
        }
        return httpx.Response(200, json={"data": [entry]})

    def client() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(reply))

    monkeypatch.setattr(http, "client", client)
    async with _backends("http://local") as first:
        [model] = (await first.catalog()).models
        file = first.claude.cache_path()
        assert file and "me@example.com" not in file.read_text()
        assert "access-1" not in file.read_text()
    async with _backends("http://local") as second:
        assert second.cached().models == [model]
        assert model.efforts == (Effort.HIGH,)
        body = {"model": model.id, "max_tokens": 1000, "output_config": {"effort": "high"}}
        assert await second.text(model.provider, body) == ("ok", False)
        payload = json.loads(sent[0])
        assert payload["max_tokens"] == 900
        assert payload["thinking"] == {"type": "adaptive", "display": "summarized"}
        await second.claude.auth.select(2)
        assert not second.cached().models
        await second.claude.auth.select(1)
        assert second.cached().models == [model]
        await second.claude.auth.sign_out()
        assert not second.cached().models


def test_partial_lists_obey_explicit_selection():
    cloud = make_model("cloud", provider=Provider.CHATGPT)
    partial = Catalog([cloud])
    assert not partial.startup(None, Settings(), explicit_server=True)
    assert not partial.startup("other", Settings(), explicit_server=False)
    local = Settings(model=(Provider.SERVER, "cloud"))
    assert not partial.startup(None, local, explicit_server=False)
    assert partial.startup("cloud", Settings(), explicit_server=False) == cloud


async def test_failed_discovery_does_not_erase_cache(serve: Serve, monkeypatch: pytest.MonkeyPatch):
    backends = serve(answer)
    previous = await backends.catalog()

    async def unavailable() -> list[Model]:
        raise FerriteError("temporarily down")

    monkeypatch.setattr(backends.server, "models", unavailable)
    assert (await backends.catalog()).problems
    assert backends.cached() == previous


async def test_pool_is_lazy_shared_and_closed(monkeypatch: pytest.MonkeyPatch):
    opened: list[httpx.AsyncClient] = []

    def client() -> httpx.AsyncClient:
        pool = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200)))
        opened.append(pool)
        return pool

    monkeypatch.setattr(http, "client", client)
    async with _backends("http://unused"):
        assert not opened
    pool = http.LazyClient()
    assert not opened
    await asyncio.gather(pool.get("http://one"), pool.post("http://two"))
    await pool.aclose()
    assert len(opened) == 1 and opened[0].is_closed
