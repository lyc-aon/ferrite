"""The chat without a window, as another program drives it."""

import asyncio
import io
import json
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from conftest import STOP, Serve, call, events, text, usage
from fake_tern import until
from test_ask import asking
from test_tui import answer

from ferrite import cli
from ferrite.app import App, Start
from ferrite.backends import Settings
from ferrite.chat import Chat
from ferrite.models import Json
from ferrite.pipe import Pipe


class Program:
    """The other end. It keeps what it is told, as `pipe` says a program should."""

    def __init__(self, orders: int, reports: io.StringIO) -> None:
        self._orders = orders
        self._reports = reports

    def tell(self, **order: object) -> None:
        os.write(self._orders, json.dumps(order).encode() + b"\n")

    def heard(self, kind: str) -> list[Json]:
        lines = map(json.loads, self._reports.getvalue().splitlines())
        return [line for line in lines if line["is"] == kind]

    @property
    def state(self) -> Json:
        return (self.heard("state") or [{}])[-1]

    @property
    def turns(self) -> list[Json]:
        return list({turn["number"]: turn for turn in self.heard("turn")}.values())


@asynccontextmanager
async def driven(
    app: App, monkeypatch: pytest.MonkeyPatch, start: Start = Start.NEW
) -> AsyncGenerator[Program]:
    inner, outer = os.pipe()
    reports = io.StringIO()
    monkeypatch.setattr("sys.stdin", os.fdopen(inner))
    monkeypatch.setattr("sys.stdout", reports)
    running = asyncio.create_task(Pipe(app).run(start))
    program = Program(outer, reports)
    await until(lambda: program.state.get("model"))
    yield program
    os.close(outer)
    await asyncio.wait_for(running, 5)  # The end of stdin ends it.


async def test_a_task_and_going_on_with_it(serve: Serve, monkeypatch: pytest.MonkeyPatch):
    backends = serve(answer)
    async with driven(App(backends, Chat(), Settings(suggest=False)), monkeypatch) as program:
        await until(lambda: program.heard("models")[-1]["models"])
        assert program.heard("models")[-1]["models"][0]["id"] == "org/m"
        program.tell(do="send", text="use tools")
        await until(lambda: len(program.turns) == 2 and not program.state["busy"])
        first, last = program.turns
        assert first["prompt"] == "use tools" and first["answer"] == "Look."
        ran = first["calls"][0]
        assert ran["status"] == "done" and ran["output"] == "one\ntwo\n"
        assert last["answer"] == "All **done**." and last["phase"] == "done"
        assert last["prompt"] is None
        assert program.state["used"] > 200 and program.state["context"] == 32_768
        program.tell(do="send", text="/effort off")
        await until(lambda: program.state["effort"] == "off")
        program.tell(do="send", text="/settings")
        await until(lambda: "needs a window" in (program.state["notice"] or ""))

    again = App(backends, Chat(), Settings(suggest=False))
    async with driven(again, monkeypatch, Start.CONTINUE) as program:
        await until(lambda: len(program.turns) == 2)
        assert program.turns[0]["prompt"] == "use tools"
        first = program.state["chat"]
        program.tell(do="send", text="/new")
        await until(lambda: len(program.heard("new")) == 2 and not again.chat.turns)
        program.tell(do="send", text="hello")
        await until(lambda: len(program.heard("chats")[-1]["chats"]) == 2)
        await until(lambda: not program.state["busy"])
        assert program.state["chat"] == program.heard("chats")[-1]["chats"][0]["id"] != first
        program.tell(do="open", chat=first)
        await until(lambda: program.state["chat"] == first and len(again.chat.turns) == 2)
        program.tell(do="open", chat="123")
        await until(lambda: "gone" in str(program.heard("problem")))


async def test_steering_and_what_comes_back(serve: Serve, monkeypatch: pytest.MonkeyPatch):
    async def forever() -> AsyncGenerator[bytes]:
        yield events(text("Working")).encode()
        await asyncio.Event().wait()

    app = App(serve(lambda _: httpx.Response(200, content=forever())), Chat(), Settings())
    async with driven(app, monkeypatch) as program:
        program.tell(do="send", text="go")
        await until(lambda: program.turns and program.turns[0]["answer"] == "Working")
        program.tell(do="send", text="one")
        program.tell(do="send", text="two", follow_up=True)
        await until(lambda: program.state["queued"] == ["one", "two"])
        program.tell(do="open", chat=program.state["chat"] or "1")
        await until(lambda: "still working" in str(program.heard("problem")))
        program.tell(do="stop")
        await until(lambda: len(program.heard("unsent")) == 2)
        assert {line["text"] for line in program.heard("unsent")} == {"one", "two"}
        assert program.turns[0]["phase"] == "stopped"
        assert not program.state["busy"] and not program.state["queued"]


async def test_questions(serve: Serve, monkeypatch: pytest.MonkeyPatch):
    sent: list[Json] = []
    async with driven(asking(serve, sent), monkeypatch) as program:
        program.tell(do="send", text="go")
        await until(lambda: program.state["questions"])
        assert program.state["questions"][0]["options"][0]["label"] == "SQLite"
        # A message is not an answer.
        program.tell(do="send", text="By the way")
        await until(lambda: program.state["queued"] == ["By the way"])
        assert program.state["questions"]
        replies = [{"chosen": [0]}, {"chosen": [0, 2, 9]}, {"own": "Come back!"}]
        program.tell(do="answer", answers=replies)
        await until(lambda: len(sent) >= 2 and not program.state["questions"])
        told = json.dumps(sent[1])
        assert all(word in told for word in ("SQLite", "Old", "Lost", "Come back!"))


async def test_orders_that_make_no_sense(serve: Serve, monkeypatch: pytest.MonkeyPatch):
    app = App(serve(lambda _: events(*usage(1), text("ok"), STOP)), Chat(), Settings())
    async with driven(app, monkeypatch) as program:
        program.tell(do="dance")
        program.tell(do="answer", answers=[])
        program.tell(do="model", provider="server", id="none")
        program.tell(do="send", text="look", files=["/nowhere/at.all"])
        await until(lambda: len(program.heard("problem")) == 4)
        program.tell(do="send", text="still there?")
        await until(lambda: program.turns and program.turns[0]["answer"] == "ok")


async def test_what_ferrite_says_itself_has_a_label(serve: Serve, monkeypatch: pytest.MonkeyPatch):
    job = call("c", "bash", {"command": "sleep 0.7", "background": True})

    def reply(body: Json) -> str:
        return events(*((text("ok"),) if len(body["messages"]) > 1 else job), STOP)

    async with driven(App(serve(reply), Chat(), Settings()), monkeypatch) as program:
        program.tell(do="send", text="go")
        await until(lambda: len(program.turns) == 3)
        assert program.turns[2]["prompt"] is None and "job" in program.turns[2]["label"].lower()


async def test_long_output_is_cut(serve: Serve, monkeypatch: pytest.MonkeyPatch):
    much = call("c", "bash", {"command": "yes | head -c 30000"})

    def reply(body: Json) -> str:
        return events(*((text("ok"),) if len(body["messages"]) > 1 else much), STOP)

    async with driven(App(serve(reply), Chat(), Settings()), monkeypatch) as program:
        program.tell(do="send", text="go")
        await until(lambda: len(program.turns) == 2)
        assert len(program.turns[0]["calls"][0]["output"]) == 8_001


def test_the_shell_wants_an_existing_profile(config: Path, capsys: pytest.CaptureFixture[str]):
    assert cli.main(["--profile", "tester", "--json"]) == 1
    assert "profiles/tester/AGENTS.md" in capsys.readouterr().err
    assert cli.main(["--profile", "../auth", "--json"]) == 1
    assert "small letters" in capsys.readouterr().err
