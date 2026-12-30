"""Commands in the background."""

import asyncio
import os
import re
import time
from pathlib import Path

from conftest import STOP, Serve, call, events, make_model, text
from test_edits import use
from test_tools import is_running
from test_tui import running, until, write

from ferrite.agent import Agent, Queued
from ferrite.chat import Chat, Phase, Prompt
from ferrite.jobs import Jobs
from ferrite.models import Json


def pid(text: str) -> int:
    found = re.search(r"^pid (\d+)$", text, re.MULTILINE)
    assert found, text
    return int(found[1])


async def gone(process: int) -> bool:
    for _ in range(100):
        if not is_running(process):
            return True
        await asyncio.sleep(0.03)
    return False


async def test_a_job_goes_on_while_its_output_comes_in_parts(tmp_path: Path):
    jobs = Jobs()
    gate = tmp_path / "gate"
    os.mkfifo(gate)
    began = time.monotonic()
    started = await use(
        "bash", jobs, command=f"echo one; read x < {gate}; echo two; exit 3", background=True
    )
    assert time.monotonic() - began < 2
    assert not started.failed
    assert "job 1 is running" in started.text
    assert "one\n[job 1: running" in (await use("job", jobs, id=1)).text
    assert "[no new output]" in (await use("job", jobs, id=1)).text
    assert jobs.news() is None

    waiting = asyncio.create_task(use("job", jobs, id=1, wait=20))
    await asyncio.sleep(0.05)
    gate.write_text("go\n")
    ended = await waiting
    assert ended.text == "two\n[job 1: exit code 3]"
    # It knows already.
    assert jobs.news() is None
    assert "job 1: exit code 3" in (await use("job", jobs)).text
    assert "no job 7" in (await use("job", jobs, id=7)).text


async def test_a_job_that_fails_at_once_says_so():
    output = await use("bash", command="echo oh; exit 4", background=True)
    assert output.failed
    assert output.text == "oh\n[job 1: exit code 4]"


async def test_stopping_jobs_stops_what_they_started():
    jobs = Jobs()
    for _ in range(3):
        await use("bash", jobs, command="sleep 30 & echo pid $!; wait", background=True)
    one = pid((await use("job", jobs, id=1)).text)
    three = pid((await use("job", jobs, id=3)).text)
    assert is_running(one) and is_running(three)
    assert "[job 1: stopped]" in (await use("job", jobs, id=1, stop=True)).text
    assert await gone(one)
    # By the user, so the model has to hear of it.
    assert jobs.stop(2) == 1
    await asyncio.sleep(0.05)
    news = jobs.news()
    assert news and news.label == "Job 2: stopped"
    jobs.clear()
    assert await gone(three)
    assert jobs.news() is None


async def test_a_busy_model_hears_of_it_with_the_next_result(serve: Serve):
    bodies: list[Json] = []

    def answer(body: Json) -> str:
        bodies.append(body)
        match len(bodies):
            case 1:
                quick = {"command": "sleep 0.7; echo built", "background": True}
                return events(*call("a", "bash", quick), STOP)
            case 2:
                agent.queued.append(Queued(Prompt(prompt="one more thing")))
                return events(*call("b", "bash", {"command": "sleep 0.3; echo mine"}), STOP)
            case _:
                return events(text("ok"), STOP)

    chat = Chat(model=make_model())
    agent = Agent(serve(answer), chat)
    await agent.run(Prompt(prompt="go"))
    block, steer = bodies[2]["messages"][-1]["content"]
    assert steer["text"] == "one more thing"
    result = block["content"]
    assert result.startswith("mine\n")
    assert "built\n[job 1: done]" in result
    assert agent.jobs.news() is None


async def test_an_idle_model_goes_on_when_a_job_ends(serve: Serve, tmp_path: Path):
    gate = tmp_path / "gate"
    os.mkfifo(gate)
    asked: list[str] = []

    def answer(body: Json) -> str:
        last = body["messages"][-1]["content"][-1]
        if last["type"] == "tool_result":
            return events(text("I will wait."), STOP)
        asked.append(last["text"])
        if last["text"].startswith("start"):
            job = {"command": f"read x < {gate}; echo built", "background": True}
            return events(*call("c", "bash", job), STOP)
        return events(text("It is built."), STOP)

    async with running(serve(answer)) as (user, app, tui):
        app.submit("/suggest")
        app.session.set_name("named", own=True)
        await write(user, tui, "start")
        await until(user, lambda: not app.is_busy and len(app.chat.turns) == 2)
        assert app.jobs_label == "1 job"
        await until(user, lambda: tui.query_one("#jobs").display)
        await user.pause()
        await user.click("#jobs")
        assert app.notice and "read x" in app.notice
        app.view.put_draft("my draft")
        gate.write_text("go\n")
        await until(user, lambda: not app.is_busy and len(app.chat.turns) == 3)
        assert "built\n[job 1: done]" in asked[1]

        def prompts() -> list[str]:
            return [str(each.render()) for each in tui.query(".prompt")]

        await until(user, lambda: prompts() == ["start", "Job 1: done"])
        assert app.view.draft == "my draft"
        assert app.jobs_label == ""

        # Once the user has stopped it, it waits to be asked.
        app.view.put_draft("")
        await write(user, tui, "start again")
        await until(user, lambda: not app.is_busy and len(app.chat.turns) == 5)
        app.chat.turns[-1].phase = Phase.STOPPED
        gate.write_text("go\n")
        await until(user, lambda: not app.jobs_label)
        await user.pause(0.2)
        assert len(app.chat.turns) == 5
        await write(user, tui, "well?")
        await until(user, lambda: not app.is_busy and len(app.chat.turns) == 7)
        assert "built\n[job 2: done]" in asked[-1]

        # Leaving the chat ends its jobs.
        await write(user, tui, "start more")
        await until(user, lambda: app.jobs_label == "1 job" and not app.is_busy)
        app.submit("/new")
        await until(user, lambda: not app.jobs_label)
        await user.pause(0.2)
        assert not app.chat.turns
