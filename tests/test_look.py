"""Pictures and documents the model looks up."""

import json
import shutil
from pathlib import Path

import pytest
from conftest import STOP, Serve, call, events, make_model, text
from PIL import Image
from test_edits import use
from test_tui import running, until, write
from textual.widgets import Static

from ferrite import chat as chats
from ferrite import sessions
from ferrite.backends import anthropic, responses
from ferrite.chat import RESULTS, Chat, Failed, Phase, Prompt
from ferrite.models import Answer, Call, CallMade, Done, Effort, Json, Request


async def looked(path: Path, id: str = "1") -> Chat:
    """A chat in which the model has read `path`."""
    chat = Chat(model=make_model())
    chat.ask(Prompt(prompt="look"))
    await look(chat, path, id)
    return chat


async def look(chat: Chat, path: Path, id: str) -> None:
    chat.receive(CallMade(Call(id=id, name="read", arguments=json.dumps({"path": str(path)}))))
    chat.receive(Done(100, 1))
    chat.called(0, await use("read", path=str(path)))


def result(chat: Chat, **options: bool) -> Json:
    """The last tool result in a request."""
    found = [
        block
        for message in anthropic.messages(chat.items(), **options)
        for block in message["content"]
        if block["type"] == "tool_result"
    ]
    return found[-1]


async def test_the_model_sees_a_picture(tmp_path: Path):
    # Whatever it is called.
    picture = tmp_path / "shot"
    Image.new("RGB", (40, 20), "teal").save(picture, "PNG")
    chat = await looked(picture)
    output = chat.turns[0].calls[0].output
    assert output and not output.failed
    assert output.summary == "40×20"
    label, image = result(chat)["content"]
    assert str(picture) in label["text"]
    assert image["source"]["media_type"] == "image/jpeg"
    request = Request("m", chat.items(), Effort.OFF, 100)
    [entry] = [
        e for e in responses.body(request)["input"] if e.get("type") == "function_call_output"
    ]
    assert [part["type"] for part in entry["output"]] == ["input_text", "input_image"]
    # It counts, though not by its length.
    assert 1_000 < chat.used < 3_000

    # It comes back with the chat, even if the file is gone.
    before = result(chat)
    session = sessions.Session()
    session.save(chat)
    session.close()
    picture.unlink()
    assert session.path is not None
    loaded = sessions.load(session.path)
    loaded.session.close()
    chat.turns = loaded.turns
    assert result(chat) == before


@pytest.mark.skipif(not shutil.which("pdftoppm"), reason="needs Poppler")
async def test_a_pdf_goes_whole_where_that_works(tmp_path: Path):
    file = tmp_path / "a.pdf"
    Image.new("RGB", (64, 64), "blue").save(file)
    chat = await looked(file)
    assert [b["type"] for b in result(chat)["content"]] == ["text", "image"]
    assert [b["type"] for b in result(chat, subscription=True)["content"]] == ["text", "document"]


async def test_what_cannot_be_shown_is_an_error(tmp_path: Path):
    file = tmp_path / "a.bin"
    file.write_bytes(b"\x7fELF\0\0")
    output = await use("read", path=str(file))
    assert output.failed
    assert "not text" in output.text
    # Cut short, as while it is still being written.
    Image.effect_noise((200, 200), 90).save(tmp_path / "whole.png")
    file.write_bytes((tmp_path / "whole.png").read_bytes()[:3_000])
    assert (await use("read", path=str(file))).failed


async def test_a_model_that_refuses_pictures_can_go_on(tmp_path: Path):
    picture = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(picture)
    chat = await looked(picture)
    chat.ask(RESULTS)
    assert isinstance(result(chat)["content"], list)
    chat.fail("this model does not take images")
    assert isinstance(chat.turns[-1].phase, Failed)
    chat.ask(Prompt(prompt="then without"))
    assert "no longer shown" in result(chat)["content"]


async def test_only_the_latest_pictures_go_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    picture = tmp_path / "a.png"
    Image.effect_noise((64, 64), 90).save(picture)
    chat = await looked(picture)
    output = chat.turns[0].calls[0].output
    assert output
    monkeypatch.setattr(chats, "_MAX_SHOWN", output.files[0].encoded * 2)
    for id in ("2", "3"):
        chat.ask(RESULTS)
        await look(chat, picture, id)
    results = [
        isinstance(block["content"], list)
        for message in anthropic.messages(chat.items())
        for block in message["content"]
        if block["type"] == "tool_result"
    ]
    assert results == [False, True, True]
    chat.ask(RESULTS)
    chat.receive(Answer("seen"))
    chat.receive(Done(100, 1))
    assert chat.turns[-1].phase == Phase.DONE
    # What ferrite asks on its own does without them.
    aside = chat.aside("next?")
    assert aside and "base64" not in json.dumps(aside[1])


async def test_the_user_sees_it_too(serve: Serve, tmp_path: Path):
    picture = tmp_path / "a.png"
    Image.new("RGB", (40, 20), "teal").save(picture)

    def answer(body: Json) -> str:
        if body["messages"][-1]["content"][-1]["type"] == "tool_result":
            return events(text("Teal."), STOP)
        return events(*call("c", "read", {"path": str(picture)}), STOP)

    async with running(serve(answer)) as (user, app, tui):
        app.submit("/suggest")
        await write(user, tui, "go")
        await until(user, lambda: not app.is_busy and bool(tui.query(".output")))
        assert "▀" in str(tui.query_one(".output", Static).render())


async def test_a_chat_of_pictures_can_be_compacted(serve: Serve, tmp_path: Path):
    picture = tmp_path / "a.png"
    Image.new("RGB", (40, 20), "teal").save(picture)
    chat = await looked(picture)
    chat.ask(RESULTS)
    chat.receive(Answer("Teal."))
    chat.receive(Done(3_000, 1))
    # Longer than all that was said, but not than what the picture takes.
    note = f"{picture} shows teal. " * 20
    asked: list[Json] = []

    def answer(body: Json) -> str:
        asked.append(body)
        return events(text(note), STOP)

    plan = chat.plan_compaction()
    chat.compacted(await plan.write_note(serve(answer)), plan.until)
    assert "image" in json.dumps(asked[0])
    assert len(asked) == 1
    assert chat.used < 3_000
    assert '"image"' not in json.dumps(anthropic.messages(chat.items()))
