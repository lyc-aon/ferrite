"""The same saved chats in Tern and the text terminal."""

import os
from pathlib import Path

import pytest
from conftest import Serve
from tern_sdk import Key
from test_chat import chat_with_note
from test_tui import answer, running, until
from textual.widgets import OptionList

from ferrite import sessions
from ferrite.app import Start
from ferrite.errors import FerriteError
from ferrite.formats import short_path
from ferrite.tern.chats import Chats
from ferrite.tui.dialogs import ChatDialog


def save(name: str, modified: int) -> Path:
    session = sessions.Session()
    session.set_name(name, own=True)
    session.save(chat_with_note())
    session.close()
    assert session.path
    os.utime(session.path, (modified, modified))
    return session.path


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    here, there = tmp_path / "home", tmp_path / "project"
    here.mkdir()
    there.mkdir()
    monkeypatch.chdir(there)
    save("Away", 4)
    save("Earlier", 3)
    monkeypatch.chdir(here)
    save("Older", 1)
    save("Local", 2)
    return here, there


def test_tern_shows_other_folders_and_marks_only_other_instances(folders: tuple[Path, Path]):
    here, there = folders
    local, older, away, earlier = sessions.summaries()
    assert [s.title for s in (local, older, away, earlier)] == ["Local", "Older", "Away", "Earlier"]
    current = sessions.load(local.path).session
    other = sessions.load(away.path).session
    opened: list[Path] = []
    try:
        picker = Chats(current.path, on_open=opened.append, on_close=lambda: None)
        rows = picker.view().props["items"]
        assert [row["facts"]["folder"] for row in rows] == [short_path(here)] * 2 + [
            short_path(there)
        ] * 2
        assert [row.get("icon") for row in rows] == [None, None, "lock", None]
        with pytest.raises(FerriteError, match="another ferrite"):
            sessions.delete(away.path)
        picker.key(Key("tab"))
        assert [row["label"] for row in picker.view().props["items"]] == ["Local", "Older"]
        picker.key(Key("tab"))
        picker.key(Key("up"))
        picker.key(Key("enter"))
        assert opened == [earlier.path]
    finally:
        current.close()
        other.close()
    assert not any(chat.locked for chat in sessions.summaries())


async def test_terminal_switches_folders_and_resumes(serve: Serve, folders: tuple[Path, Path]):
    _, there = folders
    away = sessions.summaries()[2]
    other = sessions.load(away.path).session
    try:
        async with running(serve(answer), Start.RESUME) as (user, app, tui):
            await until(user, lambda: isinstance(tui.screen, ChatDialog))
            rows = tui.screen.query_one(OptionList)
            await until(user, lambda: rows.option_count == 4)
            assert "Local" in str(rows.options[0].prompt)
            assert "home" in str(rows.options[0].prompt)
            assert "🔒 Away" in str(rows.options[2].prompt)
            assert "project" in str(rows.options[2].prompt)
            await user.press("tab")
            assert rows.option_count == 2
            await user.press("tab", *"away")
            assert rows.option_count == 1
            # The other window can release the chat while the picker is open.
            other.close()
            await user.press("enter")
            await until(user, lambda: app.session.path == away.path)
            assert Path.cwd() == there
            assert app.chat.turns[-1].prompt == "second"
    finally:
        other.close()
