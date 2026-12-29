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
    # Scan only project files, not the test user's config and model cache.
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    for name in (
        "src/agent.py",
        "tests/test_agent.py",
        "My Notes.txt",
        "node_modules/test.js",
        ".git/config",
    ):
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    (root / "loop").symlink_to(root)
    return root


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


def test_command_completion_is_only_for_the_first_word():
    editor = Composer()
    menu = Completions(lambda: None, editor.replace)
    for text in ("look /re", "/etc/hosts", "/resume", "/rename /re", "/unknown"):
        menu.update(text, len(text))
        assert not menu.title and not menu.key("enter")
    editor.insert("/re keep this")
    menu.update(editor.text, 3)
    assert [choice.label for choice in menu.choices] == ["/resume", "/rename", "/rewind"]
    assert menu.key("down") and menu.key("tab")
    assert editor.text == "/rename keep this"
    assert not menu.key("enter")


async def test_command_picker_in_the_terminal(serve: Serve):
    async with running(serve(answer)) as (user, app, tui):
        field = tui.query_one(Field)
        menu = field.completions
        await user.press("/")
        assert menu.title == "Commands"
        assert len(menu.choices) > len(menu.rows)
        assert all(choice.detail for choice in menu.choices)
        await user.press("up")
        assert menu.rows[-1][0] == menu.marked == len(menu.choices) - 1
        await user.press("r", "e", "down", "enter")
        assert field.text == "/rename " and not app.chat.turns
        await user.press(*"Oranges", "enter")
        assert app.title.endswith("Oranges")
        await user.press("/", "h", "escape")
        assert field.text == "/h" and not menu.title
        await user.press("e", "l", "p", "enter")
        assert not field.text and app.notice and "find a command" in app.notice


async def test_tab_paths_in_place(project: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOME", str(project))
    for partial, complete in (
        ("~/sr", "~/src/"),
        ("./src/ag", "./src/agent.py"),
        (str(project / "te"), str(project / "tests") + "/"),
        ("My\\ No", "'My Notes.txt'"),
        ('"My N', "'My Notes.txt'"),
        (".gi", ".git/"),
    ):
        editor = Composer()
        changed = asyncio.Event()
        menu = Completions(changed.set, editor.replace)
        editor.insert("Look at " + partial + " please")
        editor.caret = len(editor.text) - len(" please")
        menu.update(editor.text, editor.caret)
        assert menu.key("tab")
        changed.clear()
        await asyncio.wait_for(changed.wait(), 2)
        menu.update(editor.text, editor.caret)
        assert editor.text == "Look at " + complete + " please"
        assert not menu.title


async def test_changed_draft_discards_a_late_path(project: Path):
    editor = Composer()
    changed = asyncio.Event()
    menu = Completions(changed.set, editor.replace)
    for text in ("", "See https://example.org", "look at "):
        menu.update(text, len(text))
        assert not menu.key("tab")
    editor.insert("./sr")
    menu.update(editor.text, editor.caret)
    assert menu.key("tab")
    changed.clear()
    await asyncio.wait_for(changed.wait(), 2)
    editor.insert("x")
    menu.update(editor.text, editor.caret)
    changed.clear()
    await asyncio.wait_for(changed.wait(), 2)
    assert not menu.choices and editor.text == "./srx"
    assert menu.key("escape") and not menu.title


async def test_directory_then_ambiguous_path_in_terminal(serve: Serve, project: Path):
    (project / "src" / "app.py").touch()
    async with running(serve(answer)) as (user, app, tui):
        field = tui.query_one(Field)
        field.insert("Read ./sr")
        await user.press("tab")
        await until(user, lambda: field.text == "Read ./src/")
        await user.press("a", "tab")
        await until(user, lambda: len(field.completions.choices) == 2)
        await user.press("p")
        await until(user, lambda: len(field.completions.choices) == 1)
        assert field.text == "Read ./src/ap"
        await user.press("tab")
        assert field.text == "Read ./src/app.py "
        assert not app.chat.turns
        await user.press("ctrl+t", "M", "y", "tab")
        await until(user, lambda: field.text == "/attach 'My Notes.txt' ")
        await user.press("enter")
        await until(user, lambda: bool(app.attachments))
        assert app.attachments[0].path == project / "My Notes.txt"
        assert field.text == "Read ./src/app.py "
