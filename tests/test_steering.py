"""A message while tools run: it does not wait for them, and nothing is lost."""

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path

from conftest import STOP, Serve, call, events, make_model, text, usage

from ferrite.agent import Agent, Queued
from ferrite.app import App, Start
from ferrite.chat import Chat, Phase, Prompt
from ferrite.models import Json
from ferrite.preferences import Settings
from ferrite.tui import Tui


async def until(ready: Callable[[], object]) -> None:
    async with asyncio.timeout(8):
        while not ready():  # noqa: ASYNC110
            await asyncio.sleep(0.01)


def working(serve: Serve, *replies: list[Json]) -> tuple[Agent, list[Json]]:
    sent: list[Json] = []

    def answer(body: Json) -> str:
        sent.append(body)
        return events(*usage(9, 1), *replies[len(sent) - 1], STOP)

    return Agent(serve(answer), Chat(model=make_model())), sent


def steer(words: str) -> Queued:
    return Queued(Prompt(prompt=words))


async def test_a_command_goes_on_as_a_job(serve: Serve, tmp_path: Path):
    done = tmp_path / "done"
    command = f"echo began; sleep 1.5; echo over; touch {done}"
    agent, sent = working(
        serve,
        [*call("a", "bash", {"command": command}), *call("b", "bash", {"command": "echo quick"})],
        [text("Noted.")],
    )
    began = time.monotonic()
    work = asyncio.create_task(agent.run(Prompt(prompt="go")))
    await until(lambda: agent.chat.pending_calls and "began" in agent.chat.pending_calls[0].live)
    agent.queue(steer("and hurry"))
    await work
    assert time.monotonic() - began < 1.4 and not done.exists()
    first, second = agent.chat.turns[0].calls
    assert first.output and not first.output.failed and first.output.summary == "now job 1"
    assert first.result.startswith("began\n[this goes on as job 1")
    # The quick one after it still ran to its end.
    assert second.result == "quick\n"
    assert "and hurry" in json.dumps(sent[1]["messages"][-1])

    await until(done.exists)
    await until(lambda: agent.jobs.running == [])
    news = agent.jobs.news()
    assert news and news.text.endswith("\nover\n[job 1: done]")
    assert "\nbegan\n" not in news.text
    agent.end()


async def test_waiting_for_a_job_ends_early(serve: Serve):
    agent, _ = working(
        serve,
        [*call("a", "bash", {"command": "sleep 30", "background": True})],
        [*call("b", "job", {"id": 1, "wait": 60})],
        [text("Noted.")],
    )
    work = asyncio.create_task(agent.run(Prompt(prompt="go")))
    await until(lambda: len(agent.chat.turns) == 2 and agent.chat.pending_calls)
    agent.queue(steer("hello"))
    async with asyncio.timeout(3):
        await work
    assert "running for" in agent.chat.turns[1].calls[0].result and agent.jobs.running
    agent.end()


async def test_a_follow_up_waits(serve: Serve):
    agent, _ = working(
        serve, [*call("a", "bash", {"command": "sleep 0.8; echo over"})], [text("x")], [text("y")]
    )
    work = asyncio.create_task(agent.run(Prompt(prompt="go")))
    await until(lambda: agent.chat.pending_calls)
    agent.queue(Queued(Prompt(prompt="later"), follow_up=True))
    await work
    assert agent.chat.turns[0].calls[0].result == "over\n" and not agent.jobs.running


async def test_enter_again_interrupts_what_cannot_go_on_alone(serve: Serve, tmp_path: Path):
    missed = tmp_path / "missed"
    code = "print('half', flush=True)\nimport time\nkept = 7\ntime.sleep(30)"
    replies = [
        [
            *call("a", "python", {"code": code}),
            *call("b", "write", {"path": str(missed), "content": "x"}),
        ],
        [*call("c", "python", {"code": "print(kept)"})],
        [text("Fine.")],
    ]
    sent: list[Json] = []

    def answer(body: Json) -> str:
        sent.append(body)
        return events(*usage(9, 1), *replies[len(sent) - 1], STOP)

    app = App(serve(answer), Chat(), Settings(suggest=False), "org/m")
    tui = Tui(app, Start.NEW)
    async with tui.run_test() as user:
        await until(lambda: not app.is_loading)
        app.submit("go")
        await until(lambda: app.chat.pending_calls and "half" in app.chat.pending_calls[0].live)
        assert not app.can_interrupt
        await user.press(*"stop that", "enter")
        assert app.can_interrupt and "again" in app.hint
        await user.press("enter")
        await until(lambda: not app.is_busy)
    python, write = app.chat.turns[0].calls
    assert "half" in python.result and "something to say" in python.result
    assert write.output and write.output.summary == "interrupted" and not missed.exists()
    assert "stop that" in json.dumps(sent[1]["messages"][-1])
    # The session is still there, and the task went on by itself.
    assert app.chat.turns[1].calls[0].result == "7\n"
    assert app.chat.turns[-1].phase == Phase.DONE


async def test_escape_still_ends_it_all(serve: Serve, tmp_path: Path):
    late = tmp_path / "late"
    agent, _ = working(serve, [*call("a", "bash", {"command": f"sleep 1; touch {late}"})])
    work = asyncio.create_task(agent.run(Prompt(prompt="go")))
    await until(lambda: agent.chat.pending_calls)
    await asyncio.sleep(0.1)
    work.cancel()
    await asyncio.wait([work])
    agent.stop()
    await asyncio.sleep(1.3)
    assert not late.exists() and not agent.jobs.running
    assert agent.chat.turns[0].phase == Phase.STOPPED
