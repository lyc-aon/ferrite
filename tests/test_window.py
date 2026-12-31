"""The chat in Tern, as a user drives it: with keys, clicks and Tern's own editing."""

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from conftest import STOP, Serve, call, events, text, usage
from fake_tern import FakeTern, tern_window, until
from PIL import Image
from test_ask import asking
from test_tui import answer

from ferrite import sessions
from ferrite.app import App, Start
from ferrite.backends import Settings
from ferrite.chat import Chat, Phase
from ferrite.keys import KeyAuth
from ferrite.models import Effort, Json

type Reply = Callable[[Json], httpx.Response | str]


class Opened:
    """Opens the window on a model server that answers with `reply`."""

    def __init__(self, serve: Serve, monkeypatch: pytest.MonkeyPatch) -> None:
        self._serve = serve
        self._monkeypatch = monkeypatch

    @asynccontextmanager
    async def __call__(
        self, reply: Reply = answer, start: Start = Start.NEW, *, suggest: bool = False
    ) -> AsyncGenerator[tuple[FakeTern, App]]:
        app = App(self._serve(reply), Chat(), Settings(suggest=suggest))
        async with tern_window(app, self._monkeypatch, start) as tern:
            yield tern, app


@pytest.fixture
def opened(serve: Serve, monkeypatch: pytest.MonkeyPatch) -> Opened:
    return Opened(serve, monkeypatch)


async def say(tern: FakeTern, app: App, message: str) -> None:
    turns = len(app.chat.turns)
    tern.write_message(message)
    await until(lambda: len(app.chat.turns) > turns and not app.is_busy)
    await until(lambda: not tern.field)


# The chat


async def test_a_task_with_tools(opened: Opened):
    async with opened(suggest=True) as (tern, app):
        assert "Type a message" in tern.chat
        tern.write_message("use tools")
        await until(lambda: "All **done**." in tern.chat)
        assert "Type a message" not in tern.chat
        words = tern.chat.split("\n")
        for earlier, later in (("use tools", "Look."), ("Look.", "echo one; echo two")):
            assert words.index(earlier) < words.index(later)
        ran = tern.part("call0-0")
        assert ran.props["status"] == "done" and ran.props["collapsed"]
        assert tern.text("call0-0.output") == "one\ntwo\n"
        assert tern.part("thoughts0.thought").props["collapsed"]
        # The suggestion waits in the empty composer until it is taken.
        await until(lambda: "and then?" in tern.dock)
        assert not tern.field
        tern.press("tab")
        await until(lambda: tern.field == "and then?")
        await until(lambda: tern.title.endswith("DOG: Barking"))
        assert app.chat.turns[-1].phase == Phase.DONE


async def test_a_reply_grows_and_says_how_it_ended(opened: Opened):
    more = asyncio.Event()

    async def stream() -> AsyncGenerator[bytes]:
        yield events(text("One")).encode()
        await more.wait()
        yield events(text(" two")).encode()
        await asyncio.Event().wait()

    async with opened(lambda _: httpx.Response(200, content=stream())) as (tern, app):
        tern.write_message("go")
        await until(lambda: tern.find("reply0"))
        assert tern.part("reply0.answer0").props["stream"]
        assert tern.find("bar.stop") and not tern.find("bar.send") and tern.find("activity")
        more.set()
        await until(lambda: "One two" in tern.chat)
        tern.press("escape")
        await until(lambda: "Stopped" in tern.chat)
        assert not tern.part("reply0.answer0").props.get("stream")
        assert tern.find("bar.send") and not tern.find("activity")
        assert not app.is_busy


async def test_errors_and_cut_off_replies_show(opened: Opened):
    cut = {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {}}

    def reply(body: Json) -> httpx.Response | str:
        if body["messages"][-1]["content"][-1]["text"] == "long":
            return events(text("and so"), cut, STOP)
        return httpx.Response(400, json={"error": {"message": "no such thing"}})

    async with opened(reply) as (tern, app):
        await say(tern, app, "long")
        await until(lambda: "Cut off at the length limit" in tern.chat)
        await say(tern, app, "bad")
        await until(lambda: "no such thing" in tern.chat)


async def test_a_message_while_it_works(opened: Opened):
    slow = events(*call("c", "bash", {"command": "sleep 30"}), STOP)
    async with opened(lambda _: slow) as (tern, app):
        tern.write_message("go")
        await until(lambda: tern.find("call0-0"))
        assert tern.part("call0-0").props["status"] == "running"
        tern.press("later", "ctrl+enter")
        await until(lambda: "later" in tern.text("queue"))
        # Back into the composer, with a click.
        tern.click("queue.item0.edit")
        await until(lambda: tern.field == "later" and not tern.find("queue"))
        tern.press("ctrl+c")
        await until(lambda: tern.part("call0-0").props["status"] == "cancelled")
        assert not app.is_busy
        tern.press("ctrl+c")
        await until(lambda: not tern.field)


async def test_a_background_job_and_the_stop_button(opened: Opened):
    slow = {"command": "sleep 30", "background": True}

    def reply(body: Json) -> httpx.Response | str:
        if "tool_result" in json.dumps(body["messages"]):
            return httpx.Response(200, content=forever())
        return events(*call("c", "bash", slow), STOP)

    async def forever() -> AsyncGenerator[bytes]:
        yield events(text("Waiting")).encode()
        await asyncio.Event().wait()

    async with opened(reply) as (tern, app):
        tern.write_message("go")
        await until(lambda: "Waiting" in tern.chat and tern.find("bar.jobs"))
        tern.click("bar.stop")
        await until(lambda: not app.is_busy and tern.find("bar.send"))
        tern.click("bar.jobs")
        await until(lambda: "sleep 30" in tern.text("notice"))


async def test_how_tools_show(opened: Opened, tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("April total\n")
    edit = {"path": str(path), "old": "April", "new": "May"}
    todo = {"op": "init", "items": ["Look around", "Tell"]}
    steps = [
        call("a", "edit", edit),
        call("b", "todo", todo),
        call("c", "read", {"path": str(tmp_path / "missing")}),
    ]

    def reply(body: Json) -> str:
        done = sum(message["role"] == "assistant" for message in body["messages"])
        return events(*(steps[done] if done < len(steps) else (text("Done."),)), STOP)

    async with opened(reply) as (tern, app):
        tern.write_message("go")
        await until(lambda: "Done." in tern.chat and not app.is_busy)
        assert path.read_text() == "May total\n"
        changed = tern.part("call0-0.diff").props
        assert changed["path"].endswith("notes.txt") and "+May total" in str(changed)
        # A new list shows at once, also over the composer.
        assert not tern.part("call1-0").props["collapsed"]
        assert "Look around" in str(tern.part("call1-0").all())
        assert "Look around" in str(tern.part("activity.todo").props)
        assert tern.part("call2-0").props["status"] == "error"


async def test_questions(serve: Serve, monkeypatch: pytest.MonkeyPatch):
    sent: list[Json] = []
    monkeypatch.setenv("LINES", "60")  # Room for all of the form.
    app = asking(serve, sent)
    async with tern_window(app, monkeypatch) as tern:
        tern.write_message("go")
        await until(lambda: tern.find("ask"))
        assert "Where should it live?" in tern.dock and "SQLite" in tern.dock
        tern.click("ask.body.q0.options.0")
        await until(lambda: tern.find("ask.body.q1.options"))
        tern.press(" ", "down", " ", "enter")
        await until(lambda: app.form and app.form.open == 2)
        tern.write_message("Come back!")
        await until(lambda: "Fine." in tern.chat and not tern.find("ask"))
        said = tern.text("answers0-0")
        assert "SQLite" in said and "Old, Empty" in said and "Come back!" in said
        assert "Come back!" in json.dumps(sent[1])


# The composer


async def test_keys_of_the_composer(opened: Opened):
    async with opened() as (tern, app):
        assert tern.focus == "dock.stack.composer.line.editor"
        await say(tern, app, "first")
        tern.press("a", "shift+enter", "b")
        tern.paste("c\r\nd")
        await until(lambda: tern.field == "a\nbc\nd")
        tern.press("ctrl+c", "up")
        await until(lambda: tern.field == "first")
        tern.press("down", "x", "ctrl+u")
        await until(lambda: not tern.field and app.view.draft == "")
        before = app.chat.effort
        tern.press("shift+tab")
        await until(lambda: app.chat.effort != before)
        after = app.chat.effort
        tern.click("bar.effort")
        await until(lambda: app.chat.effort != after)


async def test_terns_own_editing(opened: Opened):
    async with opened() as (tern, _):
        # Tern counts in UTF-16, where this takes two.
        tern.press("🦊 fox")
        await until(lambda: tern.field == "🦊 fox")
        edit = {"from": 3, "to": 6, "text": "den", "cursor": 6}
        tern.event("edit", "line.editor", **edit, len=6)
        await until(lambda: tern.field == "🦊 den")
        # It saw an older text, so this no longer fits.
        tern.event("edit", "line.editor", **edit | {"text": "no"}, len=3)
        tern.event("undo", "line.editor")
        await until(lambda: tern.field == "🦊 fox")
        tern.event("focus", "line.editor")
        tern.event("send", "line.editor", text="🦊 fox")
        await until(lambda: "You said 🦊 fox" in tern.chat)


async def test_completing_a_path(opened: Opened, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in ("alpha.txt", "alps.txt", "beta.txt"):
        (tmp_path / name).touch()
    monkeypatch.chdir(tmp_path)
    async with opened() as (tern, _):
        tern.press("see @al")
        await until(lambda: "alpha.txt" in tern.layer and "beta.txt" not in tern.layer)
        assert tern.part("line.editor").props["typeahead"]
        tern.press("down", "tab")
        await until(lambda: tern.field == "see alpha.txt " and not tern.layer)
        tern.press("@be")
        await until(lambda: "beta.txt" in tern.layer)
        tern.click("layer.complete.list.0")
        await until(lambda: tern.field == "see alpha.txt beta.txt " and not tern.layer)
        tern.press("ctrl+c", "/re")
        await until(lambda: "/rename" in tern.layer)
        tern.click("layer.complete", "outside")
        await until(lambda: not tern.layer)
        assert tern.field == "/re"
        # A command sent the way Tern does it gets completed first.
        tern.press("ctrl+c")
        tern.event("send", "line.editor", text="/hel")
        await until(lambda: tern.field.startswith("/help"))


async def test_files(opened: Opened, tmp_path: Path):
    picture, notes = tmp_path / "fox.png", tmp_path / "notes.txt"
    Image.new("RGB", (40, 30), "orange").save(picture)
    notes.write_text("April total")
    async with opened() as (tern, app):
        tern.paste(f"{picture} {notes}")
        await until(lambda: tern.find("files.file1"))
        assert b"\x1b_tsp;b;" in tern.sent
        tern.click("files.file0", "remove")
        await until(lambda: [file.name for file in app.attachments] == ["notes.txt"])
        await until(lambda: not tern.find("files.file1"))
        tern.paste(str(picture))
        await until(lambda: tern.find("files.file1"))
        await say(tern, app, "look")
        assert not tern.find("files")
        shown = tern.part("prompt0")
        assert "April total" in shown.text and "look" in shown.text
        assert "media" in [part.kind for part in shown.all()]
        # Tern cannot open one that is gone, so it gets what the model saw.
        tern.paste(str(picture))
        await until(lambda: tern.find("files.file0"))
        picture.unlink()
        await say(tern, app, "and now")
        assert "image" in [part.kind for part in tern.part("prompt1").all()]


async def test_the_attach_button(opened: Opened):
    async with opened() as (tern, _):
        tern.press("a draft")
        await until(lambda: tern.field == "a draft")
        tern.click("bar.attach")
        await until(lambda: tern.field == "/attach ")
        tern.press("escape")
        await until(lambda: tern.field == "a draft")


# What opens over the chat


async def test_choosing_a_model(opened: Opened):
    async with opened() as (tern, app):
        for close in (["escape"], ["ctrl+c"]):
            tern.press("ctrl+l")
            await until(lambda: tern.find("layer.picker.list.0") and "Accounts" in tern.layer)
            tern.press(*close)
            await until(lambda: not tern.layer)
        tern.click("bar.model")
        await until(lambda: tern.layer)
        # What is typed goes on with the message.
        tern.press("x")
        await until(lambda: tern.field == "x" and not tern.layer)
        tern.click("bar.model")
        await until(lambda: tern.layer)
        app.chat.model = None
        tern.click("layer.picker.list.0")
        await until(lambda: app.chat.model and not tern.layer)
        tern.press("ctrl+l")
        await until(lambda: tern.layer)
        tern.click("layer.picker", "outside")
        await until(lambda: not tern.layer)


async def test_settings(opened: Opened, config: Path):
    async with opened() as (tern, app):
        tern.write_message("/settings")
        await until(lambda: "Auto-compact at" in tern.layer)
        labels = [item["label"] for item in tern.part("layer.preferences").props["items"]]

        def value(label: str) -> str:
            items = tern.part("layer.preferences").props["items"]
            return items[labels.index(label)]["facts"]["value"]

        rows = labels.index("Auto-compact at")
        before = value("Auto-compact at")
        tern.press(*["down"] * rows, "right")
        await until(lambda: value("Auto-compact at") != before)
        tern.press("left")
        await until(lambda: value("Auto-compact at") == before)
        # The same with the pointer.
        row = str(labels.index("Expand tool results"))
        tern.event("select", "layer.preferences", item=row)
        tern.event("activate", "layer.preferences", item=row)
        await until(lambda: value("Expand tool results") == "On")
        assert app.chat.settings.expand and '"expand":true' in (
            (config / "settings.json").read_text().replace(" ", "")
        )
        tern.click("layer.preferences", "change")
        await until(lambda: value("Expand tool results") == "Off")
        tern.click("layer.preferences", "close")
        await until(lambda: not tern.layer)
        assert tern.focus == "dock.stack.composer.line.editor"
        # This one leads on to another window.
        tern.write_message("/settings")
        await until(lambda: tern.find("layer.preferences"))
        tern.press("enter")
        await until(lambda: tern.find("layer.picker"))


async def test_an_api_key_never_gets_to_tern(opened: Opened, monkeypatch: pytest.MonkeyPatch):
    saved: list[str] = []

    async def save(self: KeyAuth, key: str) -> None:
        saved.append(key)

    monkeypatch.setattr(KeyAuth, "save", save)
    async with opened() as (tern, _):

        async def open_window() -> None:
            tern.write_message("/login")
            await until(lambda: "DeepSeek" in tern.layer)
            options = tern.part("layer.picker.list").parts
            row = next(i for i, option in enumerate(options) if "DeepSeek" in option.text)
            tern.click(f"layer.picker.list.{row}")
            await until(lambda: tern.find("layer.apikey"))
            # Else Tern would draw what is typed in the composer.
            assert tern.focus is None

        await open_window()
        assert tern.part("actions.save").props["disabled"]
        tern.paste("sk-secret")
        tern.press("9", "backspace")
        await until(lambda: "•" * 9 in str(tern.part("content.field").props))
        tern.press("ctrl+u", "escape")
        await until(lambda: not tern.layer)
        assert not saved and tern.focus
        await open_window()
        tern.paste("sk-secret\n")
        await until(lambda: "•" in str(tern.part("content.field").props))
        tern.click("actions.save")
        await until(lambda: saved == ["sk-secret"] and not tern.find("layer.apikey"))
        assert b"secret" not in tern.sent


async def test_usage(opened: Opened):
    async with opened() as (tern, _):
        for close in ("key", "button", "outside"):
            tern.write_message("/usage")
            await until(lambda: "No plan signed in" in tern.layer)
            tern.press("r")
            tern.click("head.refresh")
            await until(lambda: "No plan signed in" in tern.layer)
            if close == "key":
                tern.press("escape")
            elif close == "button":
                tern.click("actions.close")
            else:
                tern.click("layer.usage", "outside")
            await until(lambda: not tern.layer)


async def test_earlier_chats(opened: Opened, tmp_path: Path):
    async with opened() as (tern, app):
        for message in ("one", "two", "three"):
            tern.write_message("/new")
            await until(lambda: "Type a message" in tern.chat)
            await say(tern, app, message)
        assert "You said three" in tern.chat and "You said one" not in tern.chat

        def labels() -> list[str]:
            return [item["label"] for item in tern.part("layer.resume").props["items"]]

        tern.write_message("/resume")
        await until(lambda: tern.find("layer.resume"))
        assert len(labels()) == 3
        # The chat that is open cannot be deleted.
        tern.press("ctrl+d")
        await asyncio.sleep(0.05)
        assert not tern.part("layer.resume").props.get("confirm")
        tern.press("down", "down", "pagedown", "up", "pageup", "tab")
        tern.press("two")
        await until(lambda: len(labels()) == 1)
        tern.press("ctrl+d")
        await until(lambda: "for good" in tern.layer)
        tern.click("layer.resume", "cancel")
        await until(lambda: "for good" not in tern.layer)
        tern.click("layer.resume", "delete")
        await until(lambda: "for good" in tern.layer)
        tern.click("layer.resume", "confirm")
        await until(lambda: not labels())
        assert len(sessions.summaries()) == 2
        # Nothing is left to open.
        tern.press("enter")
        tern.click("layer.resume", "clear")
        await until(lambda: len(labels()) == 2)
        tern.click("layer.resume", "everywhere")
        tern.event("select", "layer.resume", item="1")
        tern.event("activate", "layer.resume", item="1")
        await until(lambda: "You said one" in tern.chat and not tern.layer)
        assert "You said three" not in tern.chat
        tern.write_message("/resume")
        await until(lambda: tern.find("layer.resume"))
        tern.press("escape")
        await until(lambda: not tern.layer)

    async with opened(start=Start.CONTINUE) as (tern, _):
        await until(lambda: "You said" in tern.chat)


async def test_going_back_to_an_earlier_message(opened: Opened):
    async with opened() as (tern, app):
        for message in ("red apple", "green pear", "red cherry"):
            await say(tern, app, message)
        tern.press("escape")
        await asyncio.sleep(0.1)  # So that Tern's SDK takes it for a key of its own.
        tern.press("escape")
        await until(lambda: tern.find("layer.rewind"))

        def shown() -> list[str]:
            return [item["id"] for item in tern.part("layer.rewind").props["items"]]

        assert len(shown()) == 3
        tern.press("red")
        await until(lambda: len(shown()) == 2)
        tern.press("down", "up", "pagedown", "pageup")
        tern.click("layer.rewind", "clear")
        await until(lambda: len(shown()) == 3)
        tern.event("select", "layer.rewind", item=shown()[1])
        await until(lambda: "green pear" in tern.part("layer.rewind").parts[0].text)
        tern.click("layer.rewind", "close")
        await until(lambda: not tern.layer)
        tern.write_message("/rewind")
        await until(lambda: tern.find("layer.rewind"))
        tern.event("activate", "layer.rewind", item=shown()[1])
        await until(lambda: tern.field == "green pear" and not tern.layer)
        await until(lambda: "red apple" in tern.chat and "red cherry" not in tern.chat)


# Coming and going


@pytest.mark.parametrize("key", ["ctrl+c", "ctrl+d"])
async def test_quitting(opened: Opened, key: str):
    async with opened() as (tern, _):
        tern.press(key)
        # The tab goes back to the shell.
        await until(lambda: b"\x1b]0;\x07" in tern.sent)


async def test_a_closed_tab_ends_it(opened: Opened):
    async with opened() as (tern, _):
        tern.hang_up()
        await until(lambda: b"\x1b]0;\x07" in tern.sent)


async def test_effort_in_the_bar(opened: Opened):
    async with opened() as (tern, app):
        tern.write_message("/effort high")
        await until(lambda: app.chat.effort == Effort.HIGH and "high" in tern.text("effort"))
        await say(tern, app, "hi")
        assert "of 32768 tokens" in tern.part("composer.context").props["title"]


async def test_the_speed_of_the_last_reply(opened: Opened):
    reply = events(*usage(10, 5), text("ok"), STOP)
    async with opened(lambda _: reply) as (tern, app):
        await say(tern, app, "hi")
        await until(lambda: "tok/s" in tern.text("bar.facts"))
