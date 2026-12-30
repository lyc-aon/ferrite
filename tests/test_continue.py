"""A dot resumes the task. It isn't a user prompt, even after a reload."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from conftest import STOP, Serve, call, events, make_model, text, thinking
from tern_sdk import Key
from test_tui import running, until, write

from ferrite import sessions
from ferrite.agent import Agent
from ferrite.attachments import prepare
from ferrite.auth import Auth
from ferrite.chat import CONTINUE, RESULTS, Chat, Failed, Phase, Prompt
from ferrite.models import (
    Answer,
    AssistantText,
    Call,
    CallMade,
    Done,
    Effort,
    Json,
    Provider,
    UserText,
)
from ferrite.tern.composer import Composer


@pytest.mark.parametrize("provider", list(Provider))
async def test_a_one_request_cue_not_a_prompt(
    provider: Provider, serve: Serve, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(Auth, "token", AsyncMock(return_value="test-only"))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    bodies: list[Json] = []

    def reply(body: Json) -> str:
        bodies.append(body)
        if provider == Provider.CHATGPT:
            return events(
                {"type": "response.output_text.delta", "delta": "second"},
                {"type": "response.completed", "response": {}},
            )
        return events(text("second"), STOP)

    model = make_model(provider=provider)
    backend = serve(reply)
    backend.claude.restore([model])
    chat = Chat(model=model)
    chat.ask(Prompt(prompt="finish the report"))
    chat.receive(Answer("first"))
    chat.receive(Done(11, 3))
    await Agent(backend, chat).run(CONTINUE)
    (body,) = bodies
    sent = json.dumps(body.get("messages", body.get("input")))
    assert '"."' not in sent and sent.count("finish the report") == 1
    assert "first" in sent and "approval requirements" in sent
    assert chat.turns[-1].input == CONTINUE and chat.turns[-1].prompt is None
    assert chat.items() == [
        UserText("finish the report"),
        AssistantText("first"),
        AssistantText("second"),
    ]
    assert sessions.prompts(chat.turns) == 1
    assert "approval requirements" not in str(chat.aside("guess")) + chat.digest()
    assert "approval requirements" not in str(chat.ask(Prompt(prompt="new")).body)


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("stop", [False, True])
def test_resume_recovers_input_and_only_committed_output(partial: bool, stop: bool, tmp_path: Path):
    path = tmp_path / "facts.txt"
    path.write_text("original facts")
    files = prepare([str(path)])
    chat = Chat(model=make_model())
    before = chat.ask(Prompt(prompt="check this", attachments=files)).body
    path.write_text("not these")
    if partial:
        chat.receive(Answer("in progress"))
    chat.receive(CallMade(Call(id="never", name="bash", arguments="{}")))
    if stop:
        chat.stop()
    else:
        chat.fail("network error")
    session = sessions.Session()
    session.save(chat)
    session.close()
    assert session.path
    loaded = sessions.load(session.path)
    try:
        chat.turns = loaded.turns
        body = chat.ask(CONTINUE).body
        assert "never" not in str(body["messages"])
        if partial:
            assert "in progress" in str(body) and "approval requirements" in str(body)
        else:
            assert body == before
        chat.receive(Answer("finished"))
        chat.receive(Done(22, 2))
        loaded.session.save(chat)
    finally:
        loaded.session.close()
    again = sessions.load(session.path)
    again.session.close()
    chat.turns = again.turns
    assert chat.items()[0] == UserText("check this", files)
    assert chat.items()[-1] == AssistantText("finished")
    assert len(chat.items()) == (3 if partial else 2)
    assert sessions.prompts(chat.turns) == 1
    assert "approval requirements" not in session.path.read_text()
    assert "check this" in str(chat.aside("guess"))
    assert chat.turns[0].phase == (Phase.STOPPED if stop else Failed(failed="network error"))


async def test_resume_of_failed_results_does_not_repeat_tools_or_rate_again(
    serve: Serve, tmp_path: Path
):
    marker = tmp_path / "marker"
    bodies: list[Json] = []

    def reply(body: Json) -> str | httpx.Response:
        bodies.append(body)
        if body["max_tokens"] == 8:
            return events(text("low"), STOP)
        if len(bodies) == 2:
            return events(
                *call("x", "edit", {"path": str(marker), "old": "once", "new": "once!"}), STOP
            )
        if len(bodies) <= 4:
            return httpx.Response(503, headers={"Retry-After": "120"})
        return events(text("done"), STOP)

    marker.write_text("once")
    chat = Chat(model=make_model(efforts=(Effort.OFF, Effort.LOW, Effort.HIGH)), wanted=Effort.AUTO)
    agent = Agent(serve(reply), chat)
    await agent.run(Prompt(prompt="one edit"))
    assert chat.turns[-1].input == RESULTS and isinstance(chat.turns[-1].phase, Failed)
    await agent.run(CONTINUE)
    await agent.run(CONTINUE)
    assert len(bodies) == 5 and bodies[2] == bodies[3] == bodies[4]
    assert marker.read_text() == "once!"
    assert chat.turns[-1].answer == "done" and chat.turns[-1].picked == Effort.LOW
    assert sessions.prompts(chat.turns) == 1


def test_unanswered_auto_with_large_attachment_keeps_request_budget(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("notes\n" * 1000)
    chat = Chat(model=make_model(context_len=16_384), wanted=Effort.AUTO)
    prompt = Prompt(prompt="read", attachments=prepare([str(path)]))
    original = chat.ask(prompt)
    chat.stop()
    resumed = chat.ask(CONTINUE)
    assert resumed.rating is None and chat.turns[-1].picked == Effort.HIGH
    assert resumed.body["max_tokens"] == original.body["max_tokens"]
    assert resumed.body["messages"] == original.body["messages"]


def test_recovered_prompt_survives_compaction_without_the_cue():
    chat = Chat(model=make_model())
    chat.ask(Prompt(prompt="document the build"))
    chat.receive(Answer("partial " * 800))
    chat.fail("oops")
    chat.ask(CONTINUE)
    chat.receive(Answer("the rest"))
    chat.receive(Done(500, 1))
    plan = chat.plan_compaction()
    assert "document the build" in plan.text and "partial" in plan.text
    assert "approval requirements" not in str(plan)
    chat.compacted("the handoff", plan.until)
    assert "document the build" in str(chat.items())
    chat.compacted("summary only", len(chat.turns))
    body = chat.ask(CONTINUE).body
    assert "summary only" in str(body) and "approval requirements" in str(body)


async def test_dot_ui_history_and_empty_chat(serve: Serve):
    bodies: list[Json] = []

    def reply(body: Json) -> str:
        bodies.append(body)
        return events(text(f"answer {len(bodies)}"), STOP)

    async with running(serve(reply)) as (user, app, tui):
        app.submit("/suggest")
        app.session.set_name("Test", own=True)
        await write(user, tui, ".")
        assert app.notice and "Nothing to continue" in app.notice and not bodies
        await write(user, tui, "c")
        await until(user, lambda: not app.is_busy)
        await write(user, tui, "  .  ")
        await until(user, lambda: len(bodies) == 2 and not app.is_busy)
        assert [t.prompt for t in app.chat.turns] == ["c", None]
        await until(user, lambda: len(tui.query(".answer")) == 2)
        assert len(tui.query(".prompt")) == 1
        assert app.session.path and '"prompt":"."' not in app.session.path.read_text()
        await user.press("up")
        assert app.view.draft == "c"


async def test_dot_with_a_file_is_literal(serve: Serve, tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("attached")
    async with running(serve(lambda _: events(text("ok"), STOP))) as (user, app, tui):
        app.submit("/suggest")
        app.session.set_name("Test", own=True)
        app.attachments = prepare([str(path)])
        await write(user, tui, ".")
        await until(user, lambda: not app.is_busy)
        (turn,) = app.chat.turns
        assert isinstance(turn.input, Prompt) and turn.prompt == "." and turn.input.attachments


def test_tern_history_skips_continuations():
    composer = Composer()
    for message in ("task", ".", " . "):
        composer.insert(message)
        composer.take()
    composer.key(Key("up"))
    assert composer.text == "task"


@pytest.mark.parametrize("steer", [True, False])
async def test_active_stream_handoff_preserves_queue(serve: Serve, steer: bool):
    closed = asyncio.Event()
    bodies: list[Json] = []

    async def stream():
        try:
            yield events(thinking("thinking"), text("half")).encode()
            await asyncio.Event().wait()
        finally:
            closed.set()

    def reply(body: Json) -> httpx.Response | str:
        bodies.append(body)
        if len(bodies) == 1:
            return httpx.Response(200, content=stream())
        return events(text("done"), STOP)

    async with running(serve(reply)) as (user, app, tui):
        app.submit("/suggest")
        app.session.set_name("Test", own=True)
        await write(user, tui, "task")
        await until(user, lambda: bool(app.chat.live and app.chat.live.answer))
        app.send("later", follow_up=True)
        if steer:
            app.send("instead")
        await write(user, tui, ".")
        await until(user, lambda: closed.is_set() and not app.is_busy)
        assert len(bodies) == 3 and not app.agent.queued
        assert [t.prompt for t in app.chat.turns] == ["task", "instead" if steer else None, "later"]
        assert ("approval requirements" in str(bodies[1])) != steer
        assert "half" in str(bodies[1]) and "later" not in str(bodies[1])


async def test_dot_does_not_stop_a_tool_or_compaction(serve: Serve, tmp_path: Path):
    release = tmp_path / "release"
    bodies: list[Json] = []
    compacting, finish = asyncio.Event(), asyncio.Event()

    async def note():
        compacting.set()
        await finish.wait()
        yield events(text("summary"), STOP).encode()

    def reply(body: Json) -> httpx.Response | str:
        bodies.append(body)
        if len(bodies) == 1:
            command = f'while ! test -f "{release}"; do sleep .05; done; echo complete'
            return events(*call("job", "bash", {"command": command, "timeout": 4}), STOP)
        if len(bodies) == 2:
            return events(text("answer " * 700), STOP)
        return httpx.Response(200, content=note())

    async with running(serve(reply)) as (user, app, tui):
        app.submit("/suggest")
        app.session.set_name("Test", own=True)
        await write(user, tui, "task")
        await until(user, lambda: bool(app.chat.pending_calls))
        await write(user, tui, ".")
        assert app.chat.pending_calls and not app.agent.queued
        release.touch()
        await until(user, lambda: not app.is_busy)
        assert "complete" in app.chat.turns[0].calls[0].result
        await write(user, tui, "/compact")
        await until(user, compacting.is_set)
        await write(user, tui, ".")
        assert app.agent.compacting and not app.agent.queued
        finish.set()
        await until(user, lambda: not app.is_busy)
        assert len(bodies) == 3 and len(app.chat.compactions) == 1


async def test_retry_wait_is_not_interrupted(serve: Serve):
    bodies: list[Json] = []

    def reply(body: Json) -> httpx.Response:
        bodies.append(body)
        return httpx.Response(429, headers={"Retry-After": "30"})

    async with running(serve(reply)) as (user, app, tui):
        await write(user, tui, "hello")
        await until(user, lambda: bool(app.agent.retrying))
        await write(user, tui, ".")
        assert app.agent.retrying and not app.agent.queued and len(bodies) == 1
        await user.press("escape")
        assert not app.view.draft
