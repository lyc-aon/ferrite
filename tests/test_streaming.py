"""Streaming across frames, stopped turns and fresh chats."""

import asyncio
from unittest.mock import Mock

import pytest
from conftest import Serve, make_model
from tern_sdk import Session
from test_tui import answer, running, until
from textual.widgets import Markdown
from textual.widgets.markdown import MarkdownFence

from ferrite.app import App
from ferrite.backends import Settings
from ferrite.chat import Chat, Prompt
from ferrite.frames import Frames
from ferrite.models import Answer, Done
from ferrite.tern import Window
from ferrite.tern.transcript import Transcript


def test_native_diffs_leave_completed_steps_in_tern(serve: Serve):
    chat = Chat(model=make_model())
    app = App(serve(answer), chat, Settings())
    transcript = Transcript(Mock(spec=Session))
    assert "welcome" in str(transcript.changes(app, "sf"))
    chat.ask(Prompt(prompt="first"))
    chat.receive(Answer("one"))
    start = transcript.changes(app, "sf")
    assert ["del", "main.welcome"] in start
    chat.receive(Answer(" more"))
    assert transcript.changes(app, "sf") == [["text", "main.reply0.answer0", "append", " more"]]
    chat.receive(Done(1, 1))
    chat.ask(Prompt(prompt="second"))
    chat.receive(Answer("two"))
    # The new turn may begin before Tern sees the previous one finish.
    change = transcript.changes(app, "sf")
    assert ["set", "main.reply0.answer0", {"stream": False}] in change
    assert "main.prompt1" in str(change) and "main.reply1" in str(change)
    chat.stop()
    assert "Stopped" in str(transcript.changes(app, "sf"))
    assert transcript.changes(app, "sf") == []
    app.chats += 1  # A display preference changed, rebuild with the same keys.
    redraw = transcript.changes(app, "sf")
    assert redraw[0] == ["del", "main"]
    assert "one more" in str(redraw) and "two" in str(redraw)
    chat.clear()
    app.chats += 1
    reset = transcript.changes(app, "sf")
    assert reset[0] == ["del", "main"]
    assert "welcome" in str(reset) and "reply" not in str(reset)


async def test_only_pending_changes_need_a_frame_when_tern_returns_credit(serve: Serve):
    app = App(serve(answer), Chat(model=make_model()), Settings())
    session = Mock(spec=Session, closed=False)
    session.poll.return_value = None  # The SDK consumed the acknowledgement.
    window = Window(app, session)
    app.view = window
    surface = session.open.return_value
    surface.id = "sf"
    surface.blocked = True
    poll = window._poll  # pyright: ignore[reportPrivateUsage]
    drawing = asyncio.create_task(window._keep_drawing())  # pyright: ignore[reportPrivateUsage]
    try:
        window.changed()
        await asyncio.sleep(0)
        surface.send.assert_not_called()
        surface.blocked = False
        poll()
        await asyncio.sleep(0)
        surface.send.assert_called_once()
        surface.render.assert_called_once()
        poll()
        await asyncio.sleep(0.05)
        surface.render.assert_called_once()
    finally:
        drawing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await drawing


async def test_first_and_last_text_bypass_frame_throttle(serve: Serve):
    chat = Chat(model=make_model())
    app = App(serve(answer), chat, Settings())
    frames = Frames(app, 60)
    chat.ask(Prompt(prompt="go"))
    frames.changed()
    await frames.wait()
    frames.drawn()
    chat.receive(Answer("first"))
    frames.changed(transcript_only=True)
    await asyncio.wait_for(frames.wait(), 1)
    assert not frames.full
    frames.drawn()
    chat.receive(Answer(" second"))
    frames.changed(transcript_only=True)
    pending = asyncio.create_task(frames.wait())
    await asyncio.sleep(0)
    assert not pending.done()
    chat.receive(Done(1, 1))
    frames.changed()
    await asyncio.wait_for(pending, 1)
    assert frames.full


async def test_stream_updates_do_not_mask_a_pending_control_change(serve: Serve):
    app = App(serve(answer), Chat(model=make_model()), Settings())
    frames = Frames(app, 0)
    frames.changed()
    await frames.wait()
    frames.changed(transcript_only=True)
    frames.changed()
    frames.changed(transcript_only=True)
    await frames.wait()
    assert frames.full


@pytest.mark.parametrize("closed", [False, True])
async def test_streamed_code_regains_highlighting_even_on_stop(serve: Serve, closed: bool):
    async with running(serve(answer)) as (user, app, tui):
        chat = app.chat
        chat.ask(Prompt(prompt="code"))
        program = "print('test')\n" * 200
        chat.receive(Answer("Intro\n\n```python\n" + program))
        app.view.changed()
        await until(user, lambda: bool(tui.query(MarkdownFence)))
        fence = tui.query_one(MarkdownFence)
        assert fence.lexer == "text" and fence.code == program.rstrip()
        if closed:
            chat.receive(Answer("```\n\nDone."))
            chat.receive(Done(1, 1))
        else:
            chat.stop()
        app.view.changed()
        await until(user, lambda: fence.lexer == "python")
        assert fence.code == program.rstrip()
        assert tui.query_one(".answer", Markdown).source == chat.turns[-1].answer
        assert len(tui.query(MarkdownFence)) == 1
