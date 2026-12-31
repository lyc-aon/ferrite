"""The chat in a terminal, as a user drives it."""

import asyncio
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager

import httpx
import pytest
from conftest import STOP, TOO_LONG, Serve, call, events, text, thinking, usage
from textual.pilot import Pilot
from textual.widgets import Markdown

from ferrite import sessions
from ferrite.app import App, Start
from ferrite.backends import Backends, Settings
from ferrite.chat import Chat, Phase, Prompt
from ferrite.models import Answer, Done, Json
from ferrite.tui import Tui
from ferrite.tui.composer import Composer
from ferrite.tui.dialogs import ChatDialog, ModelDialog
from ferrite.tui.transcript import CallView, Fold, NoteView, Transcript

type User = Pilot[None]


def answer(body: Json) -> str:
    block = body["messages"][-1]["content"][-1]
    if block["type"] == "tool_result":
        return events(*usage(200, 5), text("All **done**."), STOP)
    asked = block["text"]
    if "suggest-next-message" in asked:
        return events(text("and then?"), STOP)
    if "ICON WORDS" in asked:
        return events(text("WORDS: dog\nCODE: DOG\nNAME: Barking"), STOP)
    if "tools" in asked:
        command = {"command": "echo one; echo two"}
        return events(thinking("hm"), text("Look."), *call("c", "bash", command), STOP)
    return events(*usage(100, 5), text(f"You said {asked}"), STOP)


@asynccontextmanager
async def running(
    backends: Backends, start: Start = Start.NEW
) -> AsyncGenerator[tuple[User, App, Tui]]:
    app = App(backends, Chat(), Settings())
    tui = Tui(app, start)
    async with tui.run_test(size=(80, 24)) as user:
        await until(user, lambda: app.chat.model is not None)
        yield user, app, tui


async def until(user: User, condition: Callable[[], bool]) -> None:
    began = time.monotonic()
    while not condition():
        assert time.monotonic() - began < 5, "waited in vain"
        await user.pause(0.02)


async def write(user: User, tui: Tui, message: str) -> None:
    tui.screen_stack[0].query_one(Composer).insert(message)
    await user.press("enter")


async def test_a_task_with_tools(serve: Serve):
    async with running(serve(answer)) as (user, app, tui):
        await write(user, tui, "use tools")
        await until(user, lambda: app.suggestion is not None and len(app.chat.turns) == 2)
        assert all(turn.phase == Phase.DONE for turn in app.chat.turns)
        await until(user, lambda: len(tui.query(Fold)) == 2)
        assert [each.source for each in tui.query(".answer").results(Markdown)] == [
            "Look.",
            "All **done**.",
        ]

        # The call unfolds to its output, and folds again.
        call_view = tui.query_one(CallView)
        assert not call_view.query(".output")
        await user.click(call_view)
        await until(user, lambda: bool(call_view.query(".output")))
        await user.press("ctrl+o")
        await user.press("ctrl+o")
        await until(user, lambda: not call_view.query(".output"))

        # The suggestion goes into the composer.
        composer = tui.query_one(Composer)
        await until(user, lambda: "and then?" in str(composer.placeholder))
        await user.press("tab")
        assert composer.text == "and then?"
        await until(user, lambda: app.title.endswith("DOG: Barking"))


async def test_nothing_is_lost_while_a_reply_streams(serve: Serve):
    words = "".join(f"word{number} **bold** | `code`\n\n" for number in range(200))

    async def stream() -> AsyncGenerator[bytes]:
        for start in range(0, len(words), 7):
            yield events(text(words[start : start + 7])).encode()
            await asyncio.sleep(0.001)
        yield events(STOP).encode()

    backends = serve(lambda _: httpx.Response(200, content=stream()))
    async with running(backends) as (user, app, tui):
        await write(user, tui, "go")
        await until(user, lambda: bool(app.chat.turns) and not app.is_busy)
        shown = tui.query_one(".answer", Markdown)
        await until(user, lambda: shown.source == words)
        # The last block drawn is the last one there is.
        transcript = tui.query_one(Transcript)
        await until(user, lambda: transcript.scroll_y == transcript.max_scroll_y > 0)


async def test_a_short_chat_starts_at_the_top(serve: Serve):
    async with running(serve(answer)) as (user, app, tui):
        await write(user, tui, "hi")
        # Also while it is being written.
        while not app.chat.turns or app.is_busy:
            await user.pause(0.02)
            assert all(prompt.region.y in (0, 1) for prompt in tui.query(".prompt"))
        await user.pause(0.1)
        assert tui.query_one(".prompt").region.y == 1


async def test_long_chats_show_their_end_first(serve: Serve):
    async with running(serve(answer)) as (user, app, tui):
        for number in range(70):
            app.chat.ask(Prompt(prompt=f"q{number}"))
            app.chat.receive(Answer(f"a{number}"))
            app.chat.receive(Done(1, 1))
        app.view.changed()

        def prompts() -> list[str]:
            return [str(prompt.render()) for prompt in tui.query(".prompt")]

        await until(user, lambda: prompts() == [f"q{number}" for number in range(45, 70)])
        transcript = tui.query_one(Transcript)
        for first in (20, 0):
            transcript.scroll_home(animate=False)
            await user.pause()
            await user.press("pageup")
            await until(user, lambda first=first: prompts()[0] == f"q{first}")
        assert len(prompts()) == 70
        assert not tui.query_one("#earlier").display
        # New ones push the old ones out again once the user is back at the end.
        transcript.scroll_end(animate=False)
        await write(user, tui, "last")
        await until(user, lambda: prompts()[-1] == "last" and len(prompts()) < 30)


async def test_a_turn_that_is_sent_again_shows_once(serve: Serve):
    refused = False

    def reply(body: Json) -> httpx.Response | str:
        nonlocal refused
        asked = body["messages"][-1]["content"][-1]["text"]
        if "note" in asked:
            return events(text("the note"), STOP)
        if asked == "again" and not refused:
            refused = True
            return httpx.Response(400, json={"error": {"message": TOO_LONG}})
        return events(*usage(5_000), text("x" * 6_000), STOP)

    async with running(serve(reply)) as (user, app, tui):
        app.submit("/suggest")
        for asked in ("one", "two", "again"):
            await write(user, tui, asked)
            await until(user, lambda: not app.is_busy)
        await until(user, lambda: len(tui.query(NoteView)) == 1)
        assert [str(prompt.render()) for prompt in tui.query(".prompt")] == ["one", "two", "again"]


async def test_keys_of_the_composer(serve: Serve):
    async with running(serve(answer)) as (user, app, tui):
        composer = tui.query_one(Composer)
        await write(user, tui, "first")
        await until(user, lambda: not app.is_busy and bool(app.chat.turns))
        await user.press("d", "alt+enter", "e")
        assert composer.text == "d\ne"
        # Up goes to the line above, and from there to earlier messages.
        await user.press("up", "up")
        assert composer.text == "first"
        await user.press("down")
        assert composer.text == "d\ne"
        await user.press("ctrl+c")
        assert composer.text == ""

        before = app.chat.effort
        await user.press("shift+tab")
        assert app.chat.effort != before
        assert composer.has_focus


async def test_choosing_a_model(serve: Serve):
    async with running(serve(answer)) as (user, app, tui):
        await user.press("ctrl+l")
        await until(user, lambda: isinstance(tui.screen, ModelDialog))
        await until(user, lambda: not app.is_loading)
        # What is typed goes on with the message.
        await user.press("x")
        await until(user, lambda: not isinstance(tui.screen, ModelDialog))
        assert app.view.draft == "x"
        await user.press("ctrl+l")
        await until(user, lambda: isinstance(tui.screen, ModelDialog) and not app.is_loading)
        app.chat.model = None
        await user.pause(0.1)
        await user.press("enter")
        await until(user, lambda: app.chat.model is not None)


async def test_stopping_and_quitting(serve: Serve):
    slow = {"command": "sleep 30"}
    backends = serve(lambda _: events(*call("c", "bash", slow), STOP))
    async with running(backends) as (user, app, tui):
        await write(user, tui, "go")
        await until(user, lambda: bool(app.chat.pending_calls))
        # A pending steer comes back on stop.
        await write(user, tui, "next")
        assert not app.view.draft
        assert app.agent.queued[0].prompt.prompt == "next"
        await user.press("enter")  # A double tap must not kill a running command.
        assert app.chat.pending_calls and app.agent.queued
        await until(user, lambda: len(app.chat.turns) > 1 and bool(app.chat.pending_calls))
        assert app.chat.turns[0].calls[0].result.startswith("[this goes on as job 1")
        assert app.agent.jobs.running
        await write(user, tui, "next")
        await user.press("escape")
        assert app.view.draft == "next"
        assert app.chat.turns[-1].phase == Phase.STOPPED
        await user.press("ctrl+c")
        assert app.view.draft == ""
        await user.press("ctrl+c")
        await until(user, lambda: not tui.is_running)


@pytest.mark.parametrize("partial", [False, True])
async def test_empty_enter_interrupts_the_stream_with_a_pending_steer(serve: Serve, partial: bool):
    started, closed = asyncio.Event(), asyncio.Event()
    requests: list[Json] = []

    async def stream() -> AsyncGenerator[bytes]:
        try:
            if partial:
                yield events(text("partway")).encode()
            started.set()
            await asyncio.Event().wait()  # Only cancellation can finish this reply.
        finally:
            closed.set()

    def reply(body: Json) -> httpx.Response | str:
        requests.append(body)
        if len(requests) == 1:
            return httpx.Response(200, content=stream())
        return events(text("received"), STOP)

    async with running(serve(reply)) as (user, app, tui):
        app.submit("/suggest")
        app.session.set_name("named", own=True)
        await write(user, tui, "original")
        await until(user, started.is_set)
        app.view.put_draft("later")
        await user.press("ctrl+enter", "enter")
        assert not closed.is_set()  # Follow-ups alone never interrupt.
        app.view.put_draft("test")
        await user.press("enter")
        if partial:
            # Even after the old double-tap window, with a newer follow-up.
            app.view.put_draft("last")
            await user.press("ctrl+enter")
            await user.pause(0.6)
            assert not closed.is_set()
        await user.press("enter")
        await until(user, lambda: closed.is_set() and not app.is_busy)
        expected = ["original", "test", "later"] + (["last"] if partial else [])
        assert [turn.prompt for turn in app.chat.turns] == expected
        assert app.chat.turns[0].phase == Phase.STEERED
        assert app.chat.turns[1].input == Prompt(prompt="test", steering=True)
        assert not app.agent.queued and not app.view.draft
        assert len(requests) == len(expected)
        blocks = [b["text"] for m in requests[1]["messages"] for b in m["content"]]
        assert blocks == (["original", "partway", "test"] if partial else ["original", "test"])


async def test_queue_during_stream_and_resume(serve: Serve):
    finish = asyncio.Event()

    async def stream() -> AsyncGenerator[bytes]:
        yield events(text("Working.")).encode()
        await finish.wait()
        yield events(*call("c", "bash", {"command": "echo ok"}), STOP).encode()

    def reply(body: Json) -> httpx.Response | str:
        if body["messages"][-1]["content"][-1].get("text") == "go":
            return httpx.Response(200, content=stream())
        return answer(body)

    async with running(serve(reply)) as (user, app, tui):
        app.submit("/suggest")
        app.session.set_name("named", own=True)
        await write(user, tui, "go")
        await until(user, lambda: bool(app.chat.live and app.chat.live.answer))
        app.view.put_draft("later")
        await user.press("ctrl+q")
        assert app.agent.queued[-1].follow_up
        await user.press("alt+up")
        assert app.view.draft == "later" and not app.agent.queued
        await user.press("ctrl+enter")
        await write(user, tui, "instead")
        await until(user, lambda: tui.query_one("#queue").display)
        assert [entry.follow_up for entry in app.agent.queued] == [True, False]
        assert len(app.chat.turns) == 1
        app.view.put_draft("still typing")
        finish.set()
        await until(user, lambda: not app.is_busy and not tui.query_one("#queue").display)
        assert app.view.draft == "still typing"
        assert [t.prompt for t in app.chat.turns] == ["go", "instead", "later"]
        path = app.session.path
        assert path is not None
        app.submit("/new")
        app.open_chat(path)
        assert [t.prompt for t in app.chat.turns] == ["go", "instead", "later"]
        assert app.chat.turns[1].input == Prompt(prompt="instead", steering=True)


async def test_earlier_chats(serve: Serve):
    backends = serve(answer)
    async with running(backends) as (user, app, tui):
        for message in ("one", "two"):
            await write(user, tui, "/new")
            await write(user, tui, message)
            await until(user, lambda: not app.is_busy and bool(app.chat.turns))
        await write(user, tui, "/resume")
        await until(user, lambda: isinstance(tui.screen, ChatDialog))
        await user.press(*"one", "enter")
        await until(user, lambda: not isinstance(tui.screen, ChatDialog))
        assert app.chat.turns[0].prompt == "one"

        await write(user, tui, "/resume")
        await until(user, lambda: isinstance(tui.screen, ChatDialog))
        await user.press(*"two", "ctrl+d")
        # The first time only takes back the question.
        await user.press("escape", "ctrl+d", "enter")
        await user.pause()
        assert [chat.text.splitlines()[-1] for chat in sessions.summaries()] == ["one"]
        await user.press("escape")
        await until(user, lambda: not isinstance(tui.screen, ChatDialog))

    async with running(backends, Start.CONTINUE) as (user, app, _):
        assert app.chat.turns[0].prompt == "one"


async def test_commands(serve: Serve):
    async with running(serve(answer)) as (user, app, tui):
        app.submit("/nonsense")
        assert app.notice is not None
        assert "Unknown command" in app.notice
        app.submit("/effort low")
        assert app.chat.effort == "low"
        app.submit("/effort nonsense")
        assert "no effort level nonsense" in app.notice
        app.submit("/compact")
        assert "too short" in app.notice
        app.submit("/rename Porto trip")
        assert app.title == "Porto trip"
        app.submit("/suggest")
        assert "off" in app.notice
        # A path is a message.
        app.submit("/etc/hosts is what?")
        assert app.is_busy
        # A second Enter on an empty draft does nothing. Commands still work, but
        # none that would take the chat away.
        assert not app.can_send("")
        path = app.session.path
        for command in ("/new", "/resume", "/compact"):
            app.send(command)
            assert "has to wait" in app.notice and app.is_busy
        assert app.session.path == path and len(app.chat.turns) <= 1
        app.send("/rewind")
        assert "Wait until" in app.notice
        app.send("/effort high")
        assert app.chat.effort == "high"
        app.send("/help")
        assert "/usage" in app.notice
        for odd in ("/nonsense", "/effort", "/new please"):
            app.send(odd)
        assert not app.agent.queued
        # These begin with a path.
        for message in ("/tmp is full", "/etc/hosts too"):
            app.send(message)
        assert [entry.prompt.prompt for entry in app.agent.queued] == [
            "/tmp is full",
            "/etc/hosts too",
        ]
        app.agent.queued.clear()
        app.stop()
        assert app.view.draft == "/etc/hosts is what?"
        tui.put_draft("")
        await write(user, tui, "/quit")
        await until(user, lambda: not tui.is_running)


@pytest.mark.parametrize("size", [(20, 5), (300, 90)])
async def test_any_size_is_fine(serve: Serve, size: tuple[int, int]):
    app = App(serve(answer), Chat(), Settings())
    tui = Tui(app, Start.NEW)
    async with tui.run_test(size=size) as user:
        await until(user, lambda: app.chat.model is not None)
        await write(user, tui, "use tools")
        await until(user, lambda: len(app.chat.turns) == 2 and not app.is_busy)
        await user.press("ctrl+o", "ctrl+l")
        await user.pause()


async def test_login_picker_and_browser_cancel(serve: Serve, monkeypatch: pytest.MonkeyPatch):
    links: list[str] = []
    monkeypatch.setattr("ferrite.app.open_browser", links.append)
    async with running(serve(answer)) as (user, app, tui):
        await write(user, tui, "/login")
        await until(user, lambda: isinstance(tui.screen, ModelDialog))
        await user.pause()
        await user.press("down", "enter")
        await until(user, lambda: bool(links))
        assert links[0].startswith("http://127.0.0.1:") and "?" not in links[0]
        async with httpx.AsyncClient(timeout=2) as browser:
            page = await browser.get(links[0])
            assert page.headers["location"].startswith("https://claude.ai/")
            await user.press("escape")
            await until(user, lambda: app.notice is None)
            with pytest.raises(httpx.ConnectError):
                await browser.get(links[0])
        assert not app.chat.turns
        await user.press("ctrl+l")
        await until(user, lambda: isinstance(tui.screen, ModelDialog) and not app.is_loading)
        await user.pause()
        await user.press("down", "enter")
        await until(user, lambda: isinstance(tui.screen, ModelDialog))
        await user.pause()
        await user.press("enter")
        await until(user, lambda: len(links) == 2)
        async with httpx.AsyncClient(timeout=2) as browser:
            page = await browser.get(links[1])
            assert page.headers["location"].startswith("https://auth.openai.com/")
        await user.press("escape")
