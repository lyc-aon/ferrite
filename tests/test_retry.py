"""Provider failures injected at the HTTP boundary. Tools and the agent loop are real."""

import asyncio
import json
import time
from email.utils import formatdate
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from conftest import STOP, Serve, call, events, make_model, text, thinking
from test_compact import plan
from test_mcp import configure, stdio
from test_tui import running, until, write
from textual.widgets import Static

from ferrite.agent import Agent, Queued
from ferrite.auth import Auth
from ferrite.backends import http, retry
from ferrite.chat import Chat, Failed, Phase, Prompt
from ferrite.errors import FerriteError
from ferrite.models import Effort, Json, Provider

UPSTREAM = (
    "upstream connect error or disconnect/reset before headers. "
    "reset reason: connection termination"
)


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []

    async def sleep(seconds: float) -> None:
        delays.append(seconds)
        await asyncio.sleep(0)

    monkeypatch.setattr(retry, "sleep", sleep)
    return delays


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504, 529])
async def test_temporary_http_error(serve: Serve, waits: list[float], status: int):
    bodies: list[Json] = []

    def reply(body: Json) -> httpx.Response | str:
        bodies.append(body)
        if len(bodies) == 1:
            return httpx.Response(status, text=UPSTREAM)
        return events(text("ok"), STOP)

    chat = Chat(model=make_model())
    await Agent(serve(reply), chat).run(Prompt(prompt="hello"))
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    assert len(waits) == 1 and 0.375 <= waits[0] <= 0.5
    (turn,) = chat.turns
    assert turn.answer == "ok" and turn.phase == Phase.DONE


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422, 429])
async def test_permanent_even_with_retry_header(serve: Serve, waits: list[float], status: int):
    error = {"message": "invalid", "code": "insufficient_quota" if status == 429 else "invalid"}
    backend = serve(
        lambda _: httpx.Response(status, headers={"Retry-After": "3"}, json={"error": error})
    )
    chat = Chat(model=make_model())
    await Agent(backend, chat).run(Prompt(prompt="hello"))
    assert not waits and isinstance(chat.turns[0].phase, Failed)


async def test_hints_and_excessive_delay(serve: Serve, waits: list[float]):
    headers = iter([{"Retry-After": "1"}, {"retry-after-ms": "1501"}, {"Retry-After": "61"}])
    backend = serve(lambda _: httpx.Response(429, headers=next(headers)))
    chat = Chat(model=make_model())
    await Agent(backend, chat).run(Prompt(prompt="hello"))
    assert sum(waits) == pytest.approx(2.501)
    phase = chat.turns[0].phase
    assert isinstance(phase, Failed) and "retry in 61s" in phase.failed
    date = formatdate(time.time() + 10, usegmt=True)
    assert 8 < (http.retry_after(httpx.Headers({"Retry-After": date})) or 0) <= 10
    for value in ("NaN", "inf", "-1", "invalid"):
        assert http.retry_after(httpx.Headers({"Retry-After": value})) is None


async def test_one_budget_and_original_failure(serve: Serve, waits: list[float]):
    elapsed: list[float] = []

    def reply(_: Json) -> httpx.Response:
        elapsed.append(sum(waits))
        return httpx.Response(503, text=UPSTREAM)

    chat = Chat(model=make_model())
    agent = Agent(serve(reply), chat)
    agent.queued.append(Queued(Prompt(prompt="later"), follow_up=True))
    await agent.run(Prompt(prompt="hello"))
    assert len(elapsed) == 7
    for i, cap in enumerate((0.5, 1, 2, 4, 8, 8)):
        assert 0.75 * cap <= elapsed[i + 1] - elapsed[i] <= cap
    assert chat.turns[0].phase == Failed(failed=f"503 Service Unavailable: {UPSTREAM}")
    assert not agent.retrying and agent.stop() == [Prompt(prompt="later")]


async def test_transport_and_stream_failures_share_a_budget(serve: Serve, waits: list[float]):
    replies = iter(
        [
            httpx.ConnectError("reset"),
            httpx.RemoteProtocolError("EOF"),
            "",
            events({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}),
            events(text("partial")),
            events(text("must not replay"), STOP),
        ]
    )

    def reply(_: Json) -> str:
        value = next(replies)
        if isinstance(value, Exception):
            raise value
        return value

    chat = Chat(model=make_model())
    await Agent(serve(reply), chat).run(Prompt(prompt="test"))
    (turn,) = chat.turns
    assert isinstance(turn.phase, Failed) and turn.answer == "partial"
    assert waits

    def tls(_: Json) -> str:
        raise httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")

    waits.clear()
    await Agent(serve(tls), chat).run(Prompt(prompt="test"))
    assert not waits and isinstance(chat.turns[-1].phase, Failed)


async def test_chatgpt_discards_unfinished_calls_and_sealed_reasoning(
    serve: Serve, waits: list[float], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(Auth, "token", AsyncMock(return_value="test-only"))
    file = tmp_path / "never"
    args = json.dumps({"path": str(file), "content": "bad"})
    item = {"type": "function_call", "call_id": "x", "name": "write", "arguments": args}
    replies = iter(
        [
            httpx.Response(503, text=UPSTREAM),
            events(
                {"type": "response.reasoning_summary_text.delta", "delta": "discard"},
                {"type": "response.output_item.done", "item": {"type": "reasoning"}},
                {"type": "response.output_item.done", "item": item},
                {
                    "type": "response.failed",
                    "response": {"error": {"code": "server_error", "message": "overloaded"}},
                },
            ),
            events({"type": "error", "message": UPSTREAM}),
            events(
                {"type": "response.output_text.delta", "delta": "done"},
                {"type": "response.completed", "response": {}},
            ),
        ]
    )
    chat = Chat(model=make_model(provider=Provider.CHATGPT))
    await Agent(serve(lambda _: next(replies)), chat).run(Prompt(prompt="test"))
    (turn,) = chat.turns
    assert waits and turn.answer == "done" and turn.phase == Phase.DONE
    assert not turn.thoughts and not turn.calls and not turn.sealed and not file.exists()
    assert turn.thought_for is None


async def test_claude_rate_limit_or_plan_rejection(
    serve: Serve, waits: list[float], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(Auth, "token", AsyncMock(return_value="test-only"))
    error = {"error": {"type": "rate_limit_error", "message": "Error"}}
    replies = iter(
        [
            httpx.Response(429, headers={"retry-after-ms": "1250"}, json=error),
            events(text("ok"), STOP),
            httpx.Response(429, json=error),
        ]
    )
    model = make_model(provider=Provider.ANTHROPIC)
    backend = serve(lambda _: next(replies))
    backend.claude.restore([model])
    agent = Agent(backend, Chat(model=model))
    await agent.run(Prompt(prompt="first"))
    assert agent.chat.turns[0].answer == "ok" and sum(waits) == 1.25
    waits.clear()
    await agent.run(Prompt(prompt="second"))
    phase = agent.chat.turns[-1].phase
    assert not waits and isinstance(phase, Failed) and "Claude plan" in phase.failed


async def test_only_retry_inference_after_real_tools(
    serve: Serve, waits: list[float], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    configure(local=stdio("echo"))
    file = tmp_path / "data.txt"
    file.write_text("start")
    requests: list[Json] = []

    def reply(body: Json) -> str | httpx.Response:
        requests.append(body)
        match len(requests):
            case 1:
                return events(thinking("discard"), *call("x", "bash", {"command": "touch never"}))
            case 2:
                return events(
                    *call("e", "edit", {"path": "data.txt", "old": "start", "new": "start!"}),
                    *call("p", "python", {"code": "with open('data.txt','a') as f: f.write('P')"}),
                    *call("m", "ext_local__echo", {"message": "received"}),
                    STOP,
                )
            case 3:
                return httpx.Response(503, text=UPSTREAM)
            case _:
                return events(text("done"), STOP)

    chat = Chat(model=make_model())
    agent = Agent(serve(reply), chat)
    invoke = AsyncMock(wraps=agent.mcp.call)
    monkeypatch.setattr(agent.mcp, "call", invoke)
    try:
        await agent.run(Prompt(prompt="do it"))
        assert waits and len(requests) == 4
        assert requests[0] == requests[1] and requests[2] == requests[3]
        assert len(chat.turns) == 2 and chat.turns[-1].answer == "done"
        assert [c.name for c in chat.turns[0].calls] == ["edit", "python", "ext_local__echo"]
        assert all(c.output and not c.output.failed for c in chat.turns[0].calls)
        assert not (tmp_path / "never").exists() and file.read_text() == "start!P"
        assert invoke.await_count == 1
    finally:
        agent.end()
        await agent.mcp.finish()


async def test_auxiliary_budgets(serve: Serve, waits: list[float]):
    requests: list[Json] = []

    def down(body: Json) -> httpx.Response:
        requests.append(body)
        return httpx.Response(502)

    backend = serve(down)
    with pytest.raises(FerriteError, match="502"):
        await plan("original text").write_note(backend)
    assert waits and len(requests) == 3 and requests.count(requests[0]) == 3
    with pytest.raises(FerriteError, match="502"):
        await backend.text(Provider.SERVER, {})
    assert len(requests) == 5
    waits.clear()
    with pytest.raises(FerriteError, match="401"):
        await plan("original text").write_note(serve(lambda _: httpx.Response(401)))
    assert not waits
    answers = iter([events(text("discard")), "", events(text("note"), STOP)])
    assert await plan("original text").write_note(serve(lambda _: next(answers))) == "note"


async def test_auto_retries_without_repeating_a_decision(serve: Serve, waits: list[float]):
    requests: list[Json] = []
    answers = iter(["", events(text("low"), STOP), "", events(text("ok"), STOP)])

    def reply(body: Json) -> str:
        requests.append(body)
        return next(answers)

    model = make_model(efforts=(Effort.OFF, Effort.LOW, Effort.HIGH))
    chat = Chat(model=model, wanted=Effort.AUTO)
    await Agent(serve(reply), chat).run(Prompt(prompt="hello"))
    assert len(waits) == 2 and len(requests) == 4
    assert requests[0] == requests[1] and requests[2] == requests[3]
    assert chat.turns[0].picked == Effort.LOW and chat.turns[0].answer == "ok"


async def test_catalog_and_changed_account(
    serve: Serve, waits: list[float], monkeypatch: pytest.MonkeyPatch
):
    account = "one"

    def reply(_: Json) -> httpx.Response:
        nonlocal account
        account = "two"
        return httpx.Response(503)

    backend = serve(reply)
    models = AsyncMock(side_effect=[retry.TransientError("offline"), [make_model()]])
    monkeypatch.setattr(backend.server, "models", models)
    assert (await backend.catalog()).models == [make_model()] and len(waits) == 1
    monkeypatch.setattr(Auth, "cache_scope", lambda _: account)  # pyright: ignore
    token = AsyncMock(return_value="test-only")
    monkeypatch.setattr(Auth, "token", token)
    with pytest.raises(FerriteError, match="account changed"):
        await backend.text(Provider.CHATGPT, {})
    assert token.await_count == 1


async def test_queued_prompts_wait_for_the_retry(serve: Serve, monkeypatch: pytest.MonkeyPatch):
    requests: list[Json] = []

    def reply(body: Json) -> str | httpx.Response:
        requests.append(body)
        if len(requests) == 1:
            return httpx.Response(503)
        if len(requests) == 2:
            return events(*call("d", "bash", {"command": "true"}), STOP)
        return events(text("done"), STOP)

    async def queue(_: float) -> None:
        assert agent.retrying and not agent.queued
        agent.queued.append(Queued(Prompt(prompt="later"), follow_up=True))
        agent.queued.append(Queued(Prompt(prompt="now")))

    monkeypatch.setattr(retry, "sleep", queue)
    agent = Agent(serve(reply), Chat(model=make_model()))
    await agent.run(Prompt(prompt="initial"))
    assert len(requests) == 4 and requests[0] == requests[1]
    assert [t.prompt for t in agent.chat.turns] == ["initial", "now", "later"]
    assert agent.chat.turns[1].input == Prompt(prompt="now", steering=True)
    assert not agent.queued and not agent.retrying


@pytest.mark.parametrize("interrupt", [True, False])
async def test_escape_or_immediate_steer_during_a_wait(serve: Serve, interrupt: bool):
    requests: list[Json] = []

    def reply(body: Json) -> httpx.Response | str:
        requests.append(body)
        if len(requests) == 1:
            return httpx.Response(429, headers={"Retry-After": "50"})
        return events(text("ok"), STOP)

    async with running(serve(reply)) as (user, app, tui):
        app.submit("/suggest")
        app.session.set_name("Test", own=True)
        await write(user, tui, "initial")
        line = tui.query_one("#status", Static)
        await until(user, lambda: "Rate limited · 1/6" in str(line.render()))
        assert str(line.render()).endswith(app.agent.working_label)
        await write(user, tui, "instead")
        app.view.put_draft("later")
        await user.press("ctrl+enter", "escape" if interrupt else "enter")
        await until(user, lambda: not app.is_busy)
        assert not app.agent.retrying and not app.agent.queued
        if interrupt:
            assert app.view.draft == "instead" and len(requests) == 1
            assert app.agent.chat.turns[0].phase == Phase.STOPPED
            assert "1 unsent" in app.drafts_label
        else:
            assert len(requests) == 3 and app.chat.turns[0].phase == Phase.STEERED
            assert [t.prompt for t in app.chat.turns] == ["initial", "instead", "later"]
