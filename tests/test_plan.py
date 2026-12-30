"""Using a ChatGPT plan through the service Codex uses, and showing what is left of it."""

import json
import time
from pathlib import Path

import httpx
import pytest
from conftest import Serve, events, make_model
from test_tui import running, until

from ferrite import store
from ferrite.app import App, short_wait
from ferrite.auth import CHATGPT, Account, Auth, Saved, Tokens
from ferrite.backends import responses
from ferrite.backends.responses import CHATGPT_URL, Limit
from ferrite.chat import Chat, Prompt
from ferrite.errors import FerriteError
from ferrite.models import Json, Provider
from ferrite.preferences import Settings
from ferrite.tui import Chip

SOON = int(time.time()) + 2 * 3600 + 30
LATER = int(time.time()) + 6 * 86_400 + 3600


def window(used: float, seconds: int, reset: int) -> Json:
    return {"used_percent": used, "limit_window_seconds": seconds, "reset_at": reset}


class Codex:
    """Stands in for the service."""

    def __init__(self, path: Path) -> None:
        self.asked: list[httpx.Request] = []
        self.usage = httpx.Response(
            200,
            json={
                "plan_type": "pro",
                "rate_limit": {
                    "primary_window": window(40, 18_000, SOON),
                    "secondary_window": window(97.6, 604_800, LATER),
                },
            },
        )
        self.reply = httpx.Response(200, text="")
        self.http = httpx.AsyncClient(transport=httpx.MockTransport(self.answer))
        self.path = path
        self.sign_in("one")
        self.client = responses.Client(self.http, CHATGPT_URL, Auth(self.http, CHATGPT, path))

    def sign_in(self, workspace: str) -> None:
        tokens = Tokens(access=f"token-{workspace}", refresh="r", expires_at=2**40)
        account = Account(
            client_id=CHATGPT.client_id,
            subject="me",
            email="me@example.com",
            organization=workspace,
            tokens=tokens,
        )
        store.write(self.path, Saved(account=account))

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(request)
        assert request.url.host == "chatgpt.com"
        match request.url.path:
            case "/backend-api/codex/models":
                assert request.url.params["client_version"]
                entry = {
                    "slug": "gpt-6.3-astra",
                    "display_name": "GPT-6.3 Astra",
                    "visibility": "list",
                    "context_window": 272_000,
                    "supported_reasoning_levels": [{"effort": "low"}, {"effort": "high"}],
                }
                return httpx.Response(200, json={"models": [entry, entry | {"visibility": "hide"}]})
            case "/backend-api/wham/usage":
                return self.usage
            case "/backend-api/codex/responses":
                return self.reply
            case path:
                raise AssertionError(path)

    async def ask(self, body: Json) -> None:
        async with self.client.reply(body) as response:
            await response.aread()


@pytest.fixture
def codex(config: Path) -> Codex:
    return Codex(config / "codex.json")


async def test_requests_say_who_asks_and_for_which_workspace(codex: Codex):
    (model,) = await codex.client.models()
    assert (model.id, model.context_len) == ("gpt-6.3-astra", 272_000)
    chat = Chat(model=model)
    body = chat.ask(Prompt(prompt="hi")).body
    await codex.ask(body)
    for request in codex.asked:
        assert request.headers["authorization"] == "Bearer token-one"
        assert request.headers["chatgpt-account-id"] == "one"
        assert request.headers["originator"] == "ferrite"
        assert request.headers["user-agent"].startswith("ferrite/")
    assert codex.asked[-1].headers["session-id"] == body["prompt_cache_key"]
    assert json.loads(codex.asked[-1].content) == body


async def test_what_is_left_follows_every_reply(codex: Codex):
    assert codex.client.limits == ()
    await codex.client.models()
    five_hours, week = codex.client.limits
    assert (five_hours.name, five_hours.left) == ("5-hour", 60)
    assert (week.name, week.left, week.resets_at) == ("Weekly", 3, LATER)

    headers = {
        "x-codex-primary-used-percent": "99.5",
        "x-codex-primary-window-minutes": "10080",
        "x-codex-primary-reset-at": str(LATER),
        "x-codex-secondary-used-percent": "0",
        "x-codex-secondary-window-minutes": "0",
        "x-codex-secondary-reset-at": "",
    }
    codex.reply = httpx.Response(200, headers=headers)
    await codex.ask({})
    assert codex.client.limits == (Limit(99.5, 10_080, LATER),)
    assert codex.client.limits[0].left == 1, "not yet nothing"
    # A reply without them, or with nonsense, says nothing new.
    for other in ({}, {"x-codex-primary-used-percent": "nan"}):
        codex.reply = httpx.Response(200, headers=other)
        await codex.ask({})
        assert len(codex.client.limits) == 1

    # A refusal has them as well.
    error = {"error": {"type": "usage_limit_reached", "message": "no", "resets_at": LATER}}
    codex.reply = httpx.Response(
        429, headers=headers | {"x-codex-primary-used-percent": "100"}, json=error
    )
    with pytest.raises(FerriteError, match="usage limit reached") as raised:
        await codex.ask({})
    assert type(raised.value) is FerriteError, "waiting a little will not help"
    assert codex.client.limits[0].left == 0

    # They are neither for another account nor for the time after a reset.
    codex.sign_in("two")
    assert codex.client.limits == ()
    codex.reply = httpx.Response(200, headers=headers | {"x-codex-primary-reset-at": "1000"})
    await codex.ask({})
    assert codex.client.limits == ()


async def test_models_do_not_need_the_usage(codex: Codex):
    for usage in (httpx.Response(500, text="oops"), httpx.Response(200, json=[1])):
        codex.usage = usage
        assert len(await codex.client.models()) == 1
        assert codex.client.limits == ()


async def test_the_composer_shows_the_window_that_runs_out_first(codex: Codex, serve: Serve):
    backends = serve(lambda _: events())
    backends.chatgpt = codex.client
    app = App(backends, Chat(model=make_model()), Settings())
    assert app.plan is None, "a local model uses no plan"
    app.chat.model = make_model(provider=Provider.CHATGPT)
    assert app.plan == ("ChatGPT plan", "Manage usage in ChatGPT")
    await codex.client.models()
    assert app.plan == (
        "ChatGPT plan · 3% left",
        "5-hour: 60% left, resets in 2h 1m\nWeekly: 3% left, resets in 6d 1h",
    )

    async with running(backends) as (user, app, tui):
        await until(user, lambda: not app.is_loading)
        chip = tui.query_one("#plan", Chip)
        assert not chip.display
        app.pick_model(next(m for m in app.catalog.models if m.provider == Provider.CHATGPT))
        await until(user, lambda: bool(chip.display))
        assert "3% left" in str(chip.render())


def test_waits_are_short_to_read():
    now = time.time()
    assert [short_wait(now + s - 1) for s in (5, 3600, 86_400, 90_000)] == [
        "1m",
        "1h 0m",
        "1d 0h",
        "1d 1h",
    ]
