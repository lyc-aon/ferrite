"""Pick an earlier user message without sending it or changing the original."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from conftest import STOP, Serve, events, make_model, text
from tern_sdk import Key
from test_tui import answer, running, until, write
from textual.widgets import OptionList, Static

from ferrite import rewind, sessions
from ferrite.attachments import prepare
from ferrite.chat import CONTINUE, RESULTS, Chat, Input, Prompt
from ferrite.models import Answer, Call, CallMade, Done, Effort, Json, Output, Picked, Thinking
from ferrite.tern.rewind import Rewind
from ferrite.tui.dialogs import RewindDialog


def add(chat: Chat, prompt: Input, reply: str) -> None:
    chat.ask(prompt)
    chat.receive(Answer(reply))
    chat.receive(Done(100 * len(chat.turns), 20))


def test_pick_only_user_messages_by_search_number_and_context(tmp_path: Path):
    chat = Chat(model=make_model())
    path = tmp_path / "budget.csv"
    path.write_text("do not search file contents")
    add(chat, Prompt(prompt="What next?"), "Use the bus?")
    add(chat, Prompt(prompt="Go ahead", steering=True), "Looking")
    add(chat, RESULTS, "Result")
    add(chat, Prompt(prompt="background output", label="Job 1"), "Done")
    add(chat, CONTINUE, "Use the tram?")
    add(chat, Prompt(prompt="Go ahead"), "OK")
    add(chat, Prompt(prompt="", attachments=prepare([str(path)])), "These are fares.")
    add(chat, Prompt(prompt="Long\n" * 500 + "Saturday fares"), "OK")
    options = rewind.messages(chat.turns)
    assert [m.index for m in options] == [7, 6, 5, 1, 0]
    assert not rewind.search(options, "background") and not rewind.search(options, "contents")
    assert rewind.search(options, "#2") == [options[3]]
    assert options[3].heading == "Steer #2"
    assert "budget.csv" in rewind.search(options, "CSV")[0].preview("")
    assert "Saturday" in options[0].label("saturday")
    assert "Saturday" in options[0].preview("saturday")
    later, earlier = rewind.search(options, "AHEAD go")
    assert "tram" in later.hint and "bus" in earlier.hint
    picked: list[rewind.Message] = []
    picker = Rewind(options, picked.append, lambda: None)
    picker.key(Key("page_down"))
    assert picker.view().props["selected"] == "0"
    picker.key(Key("page_up"))
    assert picker.view().props["selected"] == "7"
    picker.key(Key("paste", "nothing"))
    picker.key(Key("enter"))
    assert not picker.view().props["items"] and not picked
    picker.key(Key("u", ctrl=True))
    picker.key(Key("paste", "GO ahead"))
    picker.key(Key("down"))
    assert picker.view().props["selected"] == "1"
    picker.key(Key("enter"))
    assert picked == [earlier]


def test_rewind_across_compactions_and_again_after_resume():
    chat = Chat(model=make_model())
    original = sessions.Session()
    for n in range(1, 6):
        add(chat, Prompt(prompt=f"ask {n}"), f"answer {n}")
        original.save(chat)
        if n in (3, 5):
            chat.compacted(f"summary {n}", n - 2)
            original.save(chat)
    copy = original.before(chat, 4, "Copy")
    original.close()
    assert copy.used == 420 and copy.compactions == chat.compactions[:1]
    assert copy.turns == chat.turns[:4]
    copy.session.close()
    assert copy.session.path
    loaded = sessions.load(copy.session.path)
    assert loaded.used == 420 and len(loaded.turns) == 4
    chat.turns, chat.compactions, chat.used = loaded.turns, loaded.compactions, loaded.used
    boundary = loaded.session.before(chat, 3, "At note")
    boundary.session.close()
    assert boundary.used == chat.compactions[0].after and boundary.compactions == chat.compactions
    early = loaded.session.before(chat, 1, "Before notes")
    loaded.session.close()
    early.session.close()
    assert early.session.path and not early.compactions
    assert "summary" not in early.session.path.read_text()
    reloaded = sessions.load(early.session.path)
    reloaded.session.close()
    assert reloaded.used == early.used == 120
    assert [t.prompt for t in reloaded.turns] == ["ask 1"]


async def test_search_preview_cancel_then_edit_in_a_separate_chat(serve: Serve, tmp_path: Path):
    requests: list[Json] = []

    def reply(body: Json) -> str:
        requests.append(body)
        return events(text("Changed"), STOP)

    path = tmp_path / "plan.md"
    path.write_text("snapshot")
    files = prepare([str(path)])
    async with running(serve(reply)) as (user, app, tui):
        chat = app.chat
        app.session.set_name("Future title", own=True)
        add(chat, Prompt(prompt="First"), "Try red?")
        app.save()
        chat.compacted("earlier note", 1)
        app.save()
        used = chat.used
        add(chat, Prompt(prompt="Yes\nplease", attachments=files), "Discard this answer")
        app.save()
        add(chat, Prompt(prompt="Later question"), "Try blue?")
        add(chat, Prompt(prompt="Yes\nplease"), "Last reply")
        app.save()
        chat.compacted("future note", 1)
        app.save()
        original = app.session.path
        assert original
        data = original.read_bytes()
        path.write_text("new file contents")
        await write(user, tui, "/rewind")
        assert isinstance(tui.screen, RewindDialog)
        await user.press(*"zzz", "enter")
        assert isinstance(tui.screen, RewindDialog)
        await user.press("escape")
        assert not tui.draft and len(chat.turns) == 4 and app.session.path == original
        await user.press("escape", "escape", *"yes")
        assert isinstance(tui.screen, RewindDialog)
        assert tui.screen.query_one(OptionList).option_count == 2
        preview = tui.screen.query_one("#preview", Static)
        assert "blue" in str(preview.content)
        await user.press("down")
        assert "red" in str(preview.content) and "plan.md" in str(preview.content)
        await user.press("enter")
        await until(user, lambda: tui.draft == "Yes\nplease")
        branch = app.session.path
        assert branch and branch != original and "Future" not in app.title
        assert not requests and app.attachments == files
        assert chat.used == used and len(chat.turns) == len(chat.compactions) == 1
        assert "future" not in branch.read_text() and "snapshot" not in branch.read_text()
        assert path.read_text() == "new file contents"
        assert {s.path for s in sessions.summaries(current=branch)} == {original, branch}
        app.submit("/suggest")  # no automatic requests after the edit either
        app.session.set_name("Copy", own=True)
        tui.put_draft("Try green instead")
        await user.press("enter")
        await until(user, lambda: not app.is_busy)
        (sent,) = requests
        body = str(sent["messages"])
        assert "earlier note" in body and "snapshot" in body and "Try green instead" in body
        for excluded in ("Yes", "Discard", "Later question", "future", "new file contents"):
            assert excluded not in body
        assert original.read_bytes() == data
        app.open_chat(original)
        assert chat.turns[-1].answer == "Last reply" and len(chat.compactions) == 2
        app.open_chat(branch)
        assert [t.prompt for t in chat.turns] == ["First", "Try green instead"]


async def test_first_message_attachment_only_empty_chat_and_draft_guard(
    serve: Serve, tmp_path: Path
):
    path = tmp_path / "first.txt"
    path.write_text("saved")
    files = prepare([str(path)])
    async with running(serve(answer)) as (user, app, tui):
        app.submit("/rewind")
        assert app.notice and "No messages" in app.notice
        add(app.chat, Prompt(prompt="", attachments=files), "answer")
        app.save()
        original = app.session.path
        path.unlink()
        await user.press("escape", "x", "backspace", "escape")
        assert not isinstance(tui.screen, RewindDialog)
        await user.press("y", "escape", "escape")
        assert tui.draft == "y" and not isinstance(tui.screen, RewindDialog)
        tui.put_draft("")
        app.attachments = files
        app.submit("/rewind")
        assert app.attachments == files and not isinstance(tui.screen, RewindDialog)
        app.attachments = ()
        await write(user, tui, "/rewind")
        await user.press(*"first", "enter")
        assert not app.chat.turns and not app.chat.used and not app.session.path
        assert not tui.draft and app.attachments == files and not path.exists()
        assert [s.path for s in sessions.summaries()] == [original]


async def test_rewinding_a_steer_keeps_tool_output_and_effort(serve: Serve):
    requests: list[Json] = []

    def reply(body: Json) -> str:
        requests.append(body)
        return events(text("Done"), STOP)

    async with running(serve(reply)) as (user, app, tui):
        app.submit("/suggest")
        chat = app.chat
        chat.ask(Prompt(prompt="Check the report"))
        chat.receive(Picked(Effort.HIGH))
        chat.receive(Thinking("compare"))
        chat.receive(CallMade(Call(id="a", name="read", arguments="{}")))
        chat.receive(Done(500, 10))
        chat.called(0, Output(text="saved report", summary="ok", failed=False, took=0))
        app.save()
        used = chat.used
        add(chat, Prompt(prompt="Check page 2", steering=True), "outdated")
        app.rewind_to(rewind.messages(chat.turns)[0])
        assert tui.draft == "Check page 2" and chat.used == used
        assert chat.turns[0].thoughts == "compare" and not requests
        app.session.set_name("Copy", own=True)
        tui.put_draft("Check page 3")
        await user.press("enter")
        await until(user, lambda: not app.is_busy)
        (sent,) = requests
        assert "saved report" in str(sent) and "outdated" not in str(sent)
        assert chat.turns[-1].picked == Effort.HIGH
        assert chat.turns[-1].input == Prompt(prompt="Check page 3", steering=True)


async def test_stop_does_not_arm_rewind_and_copy_failure_keeps_original(
    serve: Serve, monkeypatch: pytest.MonkeyPatch
):
    async def stream() -> AsyncIterator[bytes]:
        yield events(text("partial")).encode()
        await asyncio.Event().wait()

    async with running(serve(lambda _: httpx.Response(200, content=stream()))) as (user, app, tui):
        add(app.chat, Prompt(prompt="start"), "answer")
        app.save()
        await write(user, tui, "stop me")
        await until(user, lambda: bool(app.chat.live and app.chat.live.answer))
        await user.press("escape", "escape")
        assert not app.is_busy and not isinstance(tui.screen, RewindDialog)
        original = app.session

        def fail() -> None:
            raise OSError("no space")

        monkeypatch.setattr(sessions, "_create", fail)
        await write(user, tui, "/rewind")
        await user.press("enter")
        assert app.notice and "no space" in app.notice
        assert app.session is original and len(app.chat.turns) == 2 and not tui.draft
        assert original.path and "partial" in original.path.read_text()
