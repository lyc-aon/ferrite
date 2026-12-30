"""Settings change the current chat and are remembered by the next one."""

import json
from pathlib import Path

import pytest
from conftest import STOP, Serve, call, events, make_model, text
from pydantic import ValidationError
from test_tui import answer, running, until, write

from ferrite import store
from ferrite.agent import Agent
from ferrite.app import SETTINGS
from ferrite.backends import Settings
from ferrite.chat import Chat, Prompt
from ferrite.models import Effort, Json, Provider
from ferrite.tui.dialogs import ModelDialog, PreferencesDialog
from ferrite.tui.transcript import ThoughtsView


async def test_live_preferences_and_writes_from_another_window(serve: Serve, config: Path):
    path = config / SETTINGS
    async with running(serve(answer)) as (user, app, tui):
        await write(user, tui, "/settings")
        await until(user, lambda: isinstance(tui.screen, PreferencesDialog))
        store.write(path, Settings(parallel=2))
        await user.press("down", "left", "down", "enter", "down", "right")
        saved = store.read(path, Settings)
        assert not saved.suggests and saved.parallel == 2
        assert saved.effort == app.chat.wanted == Effort.MEDIUM
        assert saved.compact == 90 and app.chat.compact_at == 32_768 * 90 // 100
        await user.press("down", "enter", "down", "enter", "escape")
        await write(user, tui, "use tools")
        await until(user, lambda: not app.is_busy and len(app.chat.turns) == 2)
        await until(user, lambda: bool(tui.query(".output")))
        assert not tui.query(ThoughtsView)
        assert app.chat.turns[0].thoughts
        assert store.read(path, Settings).expand
        await write(user, tui, "/settings")
        await user.press("enter")
        await until(user, lambda: isinstance(tui.screen, ModelDialog))


@pytest.mark.parametrize("provider", list(Provider))
def test_only_enabled_tools_are_offered(provider: Provider):
    settings = Settings(access="Read only", web=False)
    chat = Chat(model=make_model(provider=provider), settings=settings)
    body = chat.ask(Prompt(prompt="go")).body
    names = [tool["name"].removeprefix("mcp__") for tool in body["tools"]]
    assert names == ["read", "todo", "ask"]
    chat.clear()
    settings.access = "Off"
    assert not chat.ask(Prompt(prompt="go")).body["tools"]


async def test_disabled_tools_cannot_be_called_even_by_name(serve: Serve, tmp_path: Path):
    target = tmp_path / "no"
    requests: list[Json] = []

    def reply(body: Json) -> str:
        requests.append(body)
        if len(requests) > 1:
            return events(text("done"), STOP)
        return events(
            *call("a", "write", {"path": str(target), "content": "oops"}),
            *call("b", "read", {"path": "https://example.org"}),
            *call("c", "search", {"query": "test"}),
            STOP,
        )

    chat = Chat(model=make_model(), settings=Settings(access="Read only", web=False))
    await Agent(serve(reply), chat).run(Prompt(prompt="go"))
    assert not target.exists()
    assert json.dumps(requests[1]["messages"]).count("disabled by /settings") == 3


def test_old_settings_still_work_and_invalid_limits_are_rejected():
    assert Settings.model_validate_json('{"suggest":null}').suggests
    with pytest.raises(ValidationError):
        Settings.model_validate({"parallel": 0})
