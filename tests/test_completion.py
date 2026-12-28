"""Editing a draft from a completion menu in either interface."""

import asyncio
from pathlib import Path

import pytest
from conftest import Serve
from test_tui import answer, running, until

from ferrite.completion import Completions
from ferrite.tern.composer import Composer
from ferrite.tui.composer import Composer as Field


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    for name in (
        "src/agent.py",
        "tests/test_agent.py",
        "My Notes.txt",
        "node_modules/test.js",
        ".git/config",
    ):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    (tmp_path / "loop").symlink_to(tmp_path)
    return tmp_path


async def test_fuzzy_files_insert_paths_in_place_and_undo(project: Path):
    editor = Composer()
    changed = asyncio.Event()
    menu = Completions(changed.set, editor.replace)
    editor.insert("mail@example.com")
    menu.update(editor.text, editor.caret)
    assert not menu.title
    editor.insert("\n📁 @ and more")
    editor.caret = editor.text.index(" and more")
    menu.update(editor.text, editor.caret)
    await asyncio.wait_for(changed.wait(), 2)
    assert {c.label for c in menu.choices} == {
        "src/",
        "src/agent.py",
        "tests/",
        "tests/test_agent.py",
        "My Notes.txt",
    }
    editor.insert("AgT")
    menu.update(editor.text, editor.caret)
    assert [c.label for c in menu.choices] == ["src/agent.py", "tests/test_agent.py"]
    assert menu.key("up") and menu.key("tab")
    assert editor.text.endswith("📁 tests/test_agent.py and more")
    assert editor.text[editor.caret :] == " and more"
    editor.undo()
    assert editor.text.endswith("📁 @AgT and more")


async def test_escape_while_loading_keeps_the_draft(project: Path):
    editor = Composer()
    menu = Completions(lambda: None, editor.replace)
    editor.insert("@src")
    menu.update(editor.text, editor.caret)
    assert menu.key("escape")
    menu.update(editor.text, editor.caret)
    await asyncio.sleep(0.08)
    assert not menu.title and not menu.choices
    assert not menu.key("enter") and editor.text == "@src"


async def test_pick_files_in_the_terminal(serve: Serve, project: Path):
    async with running(serve(answer)) as (user, app, tui):
        field = tui.query_one(Field)
        field.insert("Read @agt")
        await until(user, lambda: len(field.completions.choices) == 2)
        await user.press("down", "enter")
        assert field.text == "Read tests/test_agent.py "
        field.insert("@mn")
        await until(user, lambda: len(field.completions.choices) == 1)
        await user.press("tab")
        assert field.text.endswith(" 'My Notes.txt' ")
        assert not app.chat.turns and not app.attachments
        field.insert("@")
        await user.press("escape")
        await until(user, lambda: not tui.query_one("#completions").display)
        assert field.text.endswith("@")
