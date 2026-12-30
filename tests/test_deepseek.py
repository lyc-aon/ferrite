"""DeepSeek with an API key: signing in, and what keeps its cache."""

import asyncio
import json
from collections.abc import AsyncIterator
from itertools import pairwise
from pathlib import Path

import httpx
import pytest
from conftest import STOP, call, events, text, thinking, usage

from ferrite import cli
from ferrite.app import App, Start
from ferrite.auth import ANTHROPIC, CHATGPT, Auth
from ferrite.backends import Backends, anthropic, deepseek, responses, with_effort
from ferrite.chat import RESULTS, Chat, Prompt
from ferrite.errors import FerriteError
from ferrite.keys import DEEPSEEK, KeyAuth
from ferrite.login import Choice, Operation, choices
from ferrite.models import Effort, Json, Model, Output, Provider
from ferrite.preferences import Settings
from ferrite.tui import Tui
from ferrite.tui.dialogs import KeyDialog, ModelDialog

FLASH = Model(
    Provider.DEEPSEEK,
    "deepseek-flash",
    "Flash",
    1_048_576,
    (Effort.OFF, Effort.LOW, Effort.HIGH, Effort.MAX),
)


class DeepSeek:
    def __init__(self, folder: Path) -> None:
        self.sent: list[Json] = []
        self.replies: list[str] = []
        http = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))
        self.http = http
        self.auth = KeyAuth(http, DEEPSEEK, folder / "deepseek.json")
        self.backends = Backends(
            server=anthropic.Client(http, "http://local"),
            chatgpt=responses.Client(http, "http://openai", Auth(http, CHATGPT, folder / "c")),
            claude=anthropic.Subscription(http, Auth(http, ANTHROPIC, folder / "a")),
            deepseek=deepseek.Client(http, self.auth),
        )

    def _answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "local":
            assert "authorization" not in request.headers
            return httpx.Response(200, json={"data": []})
        assert request.url.host == "api.deepseek.com"
        if request.headers["authorization"] != "Bearer sk-good":
            error = {"message": "Your api key: ****bad is invalid", "type": "authentication_error"}
            return httpx.Response(401, json={"error": error})
        if request.url.path == "/v1/models":
            entry = {
                "id": "deepseek-flash",
                "name": "DeepSeek-V4.1-Flash",
                "context_window": 1_048_576,
                "effort": {"supported_levels": ["low", "high", "max"], "default_level": "high"},
            }
            return httpx.Response(200, json={"data": [entry]})
        assert request.url.path == "/anthropic/v1/messages"
        self.sent.append(json.loads(request.content))
        return httpx.Response(200, text=self.replies.pop(0))

    async def reply(self, chat: Chat, body: Json, *parts: Json) -> None:
        self.replies.append(events(*usage(20, 3), *parts, STOP))
        async for event in self.backends.stream(Provider.DEEPSEEK, body):
            chat.receive(event)


@pytest.fixture
async def service(config: Path) -> AsyncIterator[DeepSeek]:
    service = DeepSeek(config)
    yield service
    await service.http.aclose()


def thought(words: str) -> tuple[Json, ...]:
    signature = {"type": "signature_delta", "signature": "id"}
    return (
        {"type": "content_block_start", "content_block": {"type": "thinking"}},
        thinking(words),
        {"type": "content_block_delta", "delta": signature},
        {"type": "content_block_stop"},
    )


async def test_a_key_is_checked_before_it_is_saved(
    service: DeepSeek, monkeypatch: pytest.MonkeyPatch
):
    accounts = service.backends.accounts
    assert not (await service.backends.catalog()).models
    choice = choices(accounts, "login", ["deepseek"])
    assert isinstance(choice, Choice) and choice.operation == Operation.KEY
    for wrong in ("sk-bad", "two words", "k\u00e9y", ""):
        with pytest.raises(FerriteError) as error:
            await choice.run(print, wrong)
        assert not wrong or wrong not in str(error.value)
    assert not service.auth.is_saved

    await choice.run(print, " Bearer sk-good\n")
    path = service.auth._path  # pyright: ignore[reportPrivateUsage]
    assert path.stat().st_mode & 0o777 == 0o600
    catalog = await service.backends.catalog()
    (model,) = catalog.models
    assert (model.name, model.context_len) == ("DeepSeek-V4.1-Flash", 1_048_576)
    assert model.efforts == FLASH.efforts
    assert service.backends.cached().models == [model]

    # A saved key counts more than the one in the environment.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-other")
    assert service.auth.key() == "sk-good"
    logout = choices(accounts, "logout", ["deepseek"])
    assert isinstance(logout, Choice)
    assert "DEEPSEEK_API_KEY" in await logout.run(print)
    assert service.auth.key() == "sk-other"
    with pytest.raises(FerriteError, match="use /login"):
        await service.backends.deepseek.models()
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    assert not service.backends.cached().models


async def test_a_refused_key_never_reaches_the_message(service: DeepSeek):
    # As Textual does outside of tests.
    asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
    core = App(service.backends, Chat(), Settings(suggest=False))
    ui = Tui(core, Start.NEW)
    async with ui.run_test() as user:
        # The first one fails without waiting for anything.
        for key in ("sk-g\u00f6od", "sk-good"):
            core.submit("/login deepseek")
            await user.pause()
            assert isinstance(ui.screen, KeyDialog)
            await user.press(*key, "enter")
            async with asyncio.timeout(5):
                while core.is_loading or not core.notice:
                    await user.pause(0.01)
            assert key not in ui.draft + core.notice
            assert core.can_send("hi")
            core.notice = ""
        assert service.auth.is_saved and isinstance(ui.screen, ModelDialog)


def test_the_shell_does_not_show_the_key(
    config: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    saved: list[str] = []

    async def save(self: KeyAuth, key: str) -> None:
        saved.append(key)

    def typed(prompt: str) -> str:
        return "sk-good"

    monkeypatch.setattr(KeyAuth, "save", save)
    monkeypatch.setattr(cli, "getpass", typed)
    assert cli.main(["login", "deepseek"]) == 0
    assert saved == ["sk-good"] and "sk-good" not in capsys.readouterr().out


async def test_each_request_begins_with_all_of_the_one_before(service: DeepSeek):
    await service.auth.save("sk-good")
    chat = Chat(model=FLASH, wanted=Effort.HIGH)
    await service.reply(
        chat,
        chat.ask(Prompt(prompt="Look.")).body,
        *thought("a"),
        *call("t1", "read", {"path": "x"}),
    )
    chat.called(0, Output(text="word " * 9000, summary="", failed=False, took=0))
    # Thinking before a plain answer is cached too.
    await service.reply(chat, chat.ask(RESULTS).body, *thought("b"), text("Seen."))
    await service.reply(chat, chat.ask(Prompt(prompt="And?")).body, text("Done."))
    plan = chat.plan_compaction()
    assert plan.handoff

    bodies = [*service.sent, plan.handoff]
    for before, after in pairwise(bodies):
        for name in ("system", "tools", "tool_choice", "output_config"):
            assert before[name] == after[name]
    messages = service.sent[-1]["messages"]
    for body in service.sent:
        assert messages[: len(body["messages"])] == body["messages"]
    kinds = [[block["type"] for block in m["content"]] for m in messages]
    assert kinds == [
        ["text"],
        ["thinking", "tool_use"],
        ["tool_result"],
        ["thinking", "text"],
        ["text"],
    ]
    # What thinks in its reply needs more room than the note.
    assert plan.handoff["max_tokens"] > 32_000
    assert "cache_control" not in json.dumps(bodies)


def test_auto_effort_turns_thinking_on():
    body = Chat(model=FLASH, wanted=Effort.AUTO).ask(Prompt(prompt="hi")).body
    assert body["thinking"] == {"type": "disabled"}
    raised = with_effort(Provider.DEEPSEEK, body, Effort.HIGH)
    assert raised["output_config"] == {"effort": "high"} and "thinking" not in raised
