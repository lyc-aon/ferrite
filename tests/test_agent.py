"""The agent loop against a model server that is a function."""

import asyncio
import json
import time
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from conftest import STOP, TOO_LONG, Serve, call, events, make_model, text, thinking, usage

from ferrite.agent import Agent, Queued
from ferrite.chat import RESULTS, Chat, Failed, Phase, Prompt
from ferrite.models import Effort, Json, Output


def last(body: Json) -> Json:
    """The last block of the last message."""
    return body["messages"][-1]["content"][-1]


async def test_it_uses_tools_until_the_model_is_done(serve: Serve, tmp_path: Path):
    (tmp_path / "a.txt").write_text("the secret is 42")

    def answer(body: Json) -> str:
        block = last(body)
        if block["type"] == "text":
            read = call("c1", "read", {"path": str(tmp_path / "a.txt")})
            shell = call("c2", "bash", {"command": "exit 3"})
            return events(*usage(10), thinking("hm"), *read, *shell, STOP)
        results = body["messages"][-1]["content"]
        assert [result["is_error"] for result in results] == [False, True]
        assert "exit code 3" in results[1]["content"]
        return events(*usage(20), text(f"It says: {results[0]['content']}"), STOP)

    chat = Chat(model=make_model())
    await Agent(serve(answer), chat).run(Prompt(prompt="read it"))
    assert [turn.phase for turn in chat.turns] == [Phase.DONE, Phase.DONE]
    assert chat.turns[0].calls[0].output is not None
    assert chat.turns[0].thought_for is not None
    assert "the secret is 42" in chat.turns[1].answer


async def test_automatic_effort_is_picked_once_per_task(serve: Serve):
    efforts: list[object] = []

    def answer(body: Json) -> str:
        if body["max_tokens"] == 8:
            return events(text("low"), STOP)
        efforts.append(body["output_config"]["effort"])
        if last(body)["type"] == "text":
            return events(*call("c", "bash", {"command": "true"}), STOP)
        return events(text("done"), STOP)

    model = make_model(efforts=(Effort.OFF, Effort.LOW, Effort.HIGH))
    chat = Chat(model=model, wanted=Effort.AUTO)
    await Agent(serve(answer), chat).run(Prompt(prompt="hi"))
    assert efforts == ["low", "low"]
    assert [turn.picked for turn in chat.turns] == [Effort.LOW, Effort.LOW]


@pytest.mark.parametrize("level", [Effort.OFF, Effort.HIGH, Effort.MAX])
async def test_auto_skips_a_useless_judge(serve: Serve, level: Effort):
    requests: list[Json] = []

    def answer(body: Json) -> str:
        requests.append(body)
        return events(text("done"), STOP)

    model = make_model(efforts=(Effort.OFF,) if level == Effort.OFF else (Effort.OFF, level))
    chat = Chat(model=model, wanted=Effort.AUTO)
    await Agent(serve(answer), chat).run(Prompt(prompt="go"))
    assert len(requests) == 1 and chat.turns[0].picked == level
    if level == Effort.OFF:
        assert requests[0]["thinking"] == {"type": "disabled"}
    else:
        assert requests[0]["output_config"]["effort"] == level


async def test_auto_uses_only_the_prompt_and_remembers_supported_ratings(serve: Serve):
    ratings: list[Json] = []
    efforts: list[str] = []

    def answer(body: Json) -> str:
        if body["max_tokens"] == 8:
            ratings.append(body)
            return events(text("medium"), STOP)
        efforts.append(body["output_config"]["effort"])
        return events(text("done"), STOP)

    levels = (Effort.OFF, Effort.MEDIUM, Effort.XHIGH, Effort.MAX)
    chat = Chat(model=make_model(efforts=levels), system="private history")
    agent = Agent(serve(answer), chat)
    await agent.run(Prompt(prompt="previous question"))
    chat.wanted = Effort.AUTO
    for _ in range(2):
        await agent.run(Prompt(prompt="fix the small bug"))
    assert efforts == ["xhigh", "medium", "medium"]
    [judge] = ratings
    assert judge["tools"] == [] and "previous question" not in str(judge)
    assert "private history" not in str(judge)
    prompt = last(judge)["text"]
    assert "fix the small bug" in prompt and "medium, xhigh" in prompt and "max" not in prompt
    chat.model = make_model("other", efforts=levels)
    await agent.run(Prompt(prompt="fix the small bug"))
    assert len(ratings) == 2


async def test_auto_falls_back_but_does_not_cache_a_timeout(
    serve: Serve, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("ferrite.chat._RATING_TIMEOUT", 0.02)
    efforts: list[str] = []

    async def stall():
        await asyncio.sleep(5)
        yield events(STOP).encode()

    def answer(body: Json) -> str | httpx.Response:
        if body["max_tokens"] == 8:
            if not efforts:
                return httpx.Response(200, content=stall())
            return events(text("low"), STOP)
        efforts.append(body["output_config"]["effort"])
        return events(text("done"), STOP)

    model = make_model(efforts=(Effort.OFF, Effort.LOW, Effort.HIGH))
    agent = Agent(serve(answer), Chat(model=model, wanted=Effort.AUTO))
    async with asyncio.timeout(1):
        for _ in range(2):
            await agent.run(Prompt(prompt="Hello"))
    assert efforts == ["high", "low"]


async def test_steering_continues_the_task_before_follow_ups(serve: Serve):
    requests: list[Json] = []
    ratings = 0

    def answer(body: Json) -> str:
        nonlocal ratings
        if body["max_tokens"] == 8:
            ratings += 1
            return events(text("low"), STOP)
        requests.append(body)
        if len(requests) == 1:
            for message, later in [("later", True), ("one", False), ("two", False), ("last", True)]:
                agent.queued.append(Queued(Prompt(prompt=message), follow_up=later))
            return events(thinking("why"), *call("a", "bash", {"command": "echo a"}), STOP)
        if len(requests) in (2, 3):
            return events(*call(str(len(requests)), "bash", {"command": "echo b"}), STOP)
        return events(text("done"), STOP)

    model = make_model(efforts=(Effort.OFF, Effort.LOW, Effort.HIGH))
    chat = Chat(model=model, wanted=Effort.AUTO)
    agent = Agent(serve(answer), chat)
    await agent.run(Prompt(prompt="go"))
    assert [turn.prompt for turn in chat.turns] == ["go", "one", "two", None, "later", "last"]
    assert ratings == 3  # Not for steering or results.
    assert requests[1]["messages"][-2]["content"][0]["thinking"] == "why"
    for body, steer in zip(requests[1:3], ["one", "two"], strict=True):
        result, instruction = body["messages"][-1]["content"]
        assert result["type"] == "tool_result"
        assert instruction == {"type": "text", "text": steer}
    assert last(requests[3])["type"] == "tool_result"
    assert not agent.queued


async def test_failure_returns_the_queue_instead_of_running_it(serve: Serve):
    def fail(_: Json) -> httpx.Response:
        agent.queued.append(Queued(Prompt(prompt="first")))
        agent.queued.append(Queued(Prompt(prompt="second"), follow_up=True))
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    agent = Agent(serve(fail), Chat(model=make_model()))
    await agent.run(Prompt(prompt="go"))
    assert [p.prompt for p in agent.stop()] == ["first", "second"]
    assert not agent.queued


def cut_off(*parts: Json) -> str:
    start, limit = usage(10, 5)
    limit["delta"]["stop_reason"] = "max_tokens"
    return events(start, *parts, limit, STOP)


async def test_a_task_goes_on_after_a_reply_that_got_too_long(serve: Serve):
    sent: list[Json] = []

    def answer(body: Json) -> str:
        sent.append(body)
        # The first one has not even begun to answer, and loses the call it was making.
        unfinished = call("c", "write", {"path": "x", "content": "y"})[:2]
        return cut_off(thinking("hm"), *unfinished) if len(sent) == 1 else events(text("ok"), STOP)

    agent = Agent(serve(answer), Chat(model=make_model()))
    await agent.run(Prompt(prompt="build it"))
    assert [turn.phase for turn in agent.chat.turns] == [Phase.CUT_OFF, Phase.DONE]
    told = json.dumps(sent[1]["messages"])
    assert "build it" in told and "smaller steps" in told and "tool_use" not in told
    assert agent.chat.turns[1].input != RESULTS and not agent.chat.turns[0].calls


async def test_replies_that_are_always_too_long_end_the_task(serve: Serve):
    later = Prompt(prompt="once that works, commit")
    agent = Agent(serve(lambda _: cut_off(text("incomplete"))), Chat(model=make_model()))
    agent.queued.append(Queued(later, follow_up=True))
    await agent.run(Prompt(prompt="go"))
    assert [turn.phase for turn in agent.chat.turns] == [Phase.CUT_OFF] * 3
    assert agent.stop() == [later]


def test_a_reply_may_be_as_long_as_the_model_allows():
    def room(context_len: int | None, max_tokens: int | None) -> int:
        model = replace(make_model(context_len=context_len), max_tokens=max_tokens)
        return Chat(model=model).ask(Prompt(prompt="go")).body["max_tokens"]

    assert room(1_000_000, 128_000) == 128_000
    assert room(1_000_000, None) == room(None, None) == 16_384
    assert 10_000 < room(20_000, 128_000) < 20_000


async def test_a_chat_that_no_longer_fits_is_compacted_and_sent_again(serve: Serve):
    refused = False

    def answer(body: Json) -> httpx.Response | str:
        nonlocal refused
        asked = last(body)["text"]
        if "note" in asked:
            return events(text("the note"), STOP)
        if asked == "again" and not refused:
            refused = True
            return httpx.Response(400, json={"error": {"message": TOO_LONG}})
        return events(*usage(5_000), text(asked * 2_000), STOP)

    chat = Chat(model=make_model())
    agent = Agent(serve(answer), chat)
    for asked in ("one", "two", "again"):
        await agent.run(Prompt(prompt=asked))
    assert len(chat.compactions) == 1
    assert [turn.prompt for turn in chat.turns] == ["one", "two", "again"]
    assert chat.turns[-1].phase == Phase.DONE


async def test_a_message_that_can_never_fit_comes_back(serve: Serve):
    problems: list[str] = []

    def answer(body: Json) -> httpx.Response | str:
        if last(body)["text"].startswith("fits"):
            return events(*usage(5_000), text("x" * 6_000), STOP)
        return httpx.Response(400, json={"error": {"message": TOO_LONG}})

    chat = Chat(model=make_model())
    agent = Agent(serve(answer), chat, on_problem=problems.append)
    await agent.run(Prompt(prompt="does not fit"))
    # Nothing to shorten yet, so it just fails.
    assert chat.turns[-1].phase == Failed(failed=TOO_LONG)
    for _ in range(2):
        await agent.run(Prompt(prompt="fits"))
    await agent.run(Prompt(prompt="does not fit"))
    assert problems
    assert "Could not compact" in problems[0]
    assert chat.live is None
    assert agent.stop() == [Prompt(prompt="does not fit")]


async def test_a_prompt_left_during_a_compaction_is_sent_afterwards(serve: Serve):
    chat = Chat(model=make_model())
    noted = asyncio.Event()

    def answer(body: Json) -> str:
        asked = last(body)["text"]
        if "note" in asked:
            agent.queued.append(Queued(Prompt(prompt="after"), follow_up=True))
            agent.queued.append(Queued(Prompt(prompt="meanwhile")))
            noted.set()
            return events(text("the note"), STOP)
        return events(*usage(5_000), text("x" * 6_000), STOP)

    agent = Agent(serve(answer), chat)
    for _ in range(2):
        await agent.run(Prompt(prompt="hello"))
    await agent.compact(chat.plan_compaction())
    assert noted.is_set()
    assert [turn.prompt for turn in chat.turns[-2:]] == ["meanwhile", "after"]
    assert chat.turns[-1].phase == Phase.DONE
    assert not agent.compacting


async def test_cancelling_stops_the_command_too(serve: Serve, tmp_path: Path):
    mark = tmp_path / "mark"
    slow = f"echo started; sleep 1; touch {mark}"
    backends = serve(lambda _: events(*call("c", "bash", {"command": slow}), STOP))
    chat = Chat(model=make_model())
    agent = Agent(backends, chat)
    task = asyncio.create_task(agent.run(Prompt(prompt="go")))
    began = time.monotonic()
    while not (chat.pending_calls and chat.pending_calls[0].live):
        await asyncio.sleep(0.01)
        assert time.monotonic() - began < 5
    task.cancel()
    assert not agent.stop()
    assert chat.turns[-1].phase == Phase.STOPPED
    result = chat.turns[-1].calls[0].output
    assert result == Output(
        text="started\n[the user stopped this]", summary="stopped", failed=True, took=0
    )
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(1.2)
    assert not mark.exists()
