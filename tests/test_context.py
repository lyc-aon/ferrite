"""The model sees a smaller conversation. The saved one stays complete."""

import json
from pathlib import Path

import pytest
from conftest import STOP, Serve, call, events, make_model, offered, text
from test_edits import use

from ferrite import sessions, suggest, tools
from ferrite.agent import Agent
from ferrite.backends import anthropic, responses
from ferrite.chat import RESULTS, Chat, Prompt
from ferrite.jobs import News
from ferrite.models import (
    Answer,
    Call,
    CallMade,
    Done,
    Json,
    Output,
    Provider,
    Thinking,
    ToolResult,
)


def results(chat: Chat) -> list[str]:
    return [item.text for item in chat.items() if isinstance(item, ToolResult)]


def read(chat: Chat, output: Output, *, used: int = 100) -> None:
    chat.ask(RESULTS if chat.turns else Prompt(prompt="check"))
    args = json.dumps({"path": output.full_read or "a"})
    chat.receive(CallMade(Call(id=str(len(chat.turns)), name="read", arguments=args)))
    chat.receive(Done(used, 10, cached_tokens=50))
    chat.called(0, output)


async def test_reread_is_short_only_while_the_original_is_visible(tmp_path: Path):
    path = tmp_path / "code.py"
    path.write_text("one = 1\n" * 500)
    output = await use("read", path=str(path))
    assert output.full_read == str(path)
    chat = Chat(model=make_model())
    read(chat, output)
    first = anthropic.messages(chat.items())
    read(chat, output, used=26_000)
    original, reminder = results(chat)
    assert original == output.text and "code.py" in reminder and len(reminder) < 200
    assert chat.used == 26_010 + len(reminder.encode()) // 3
    assert not chat.is_full(RESULTS)
    assert anthropic.messages(chat.items())[: len(first)] == first
    assert anthropic.messages(chat.items())[-1]["content"][0]["content"] == reminder
    assert chat.turns[1].calls[0].result == original
    session = sessions.Session()
    session.save(chat)
    session.close()
    assert session.path
    loaded = sessions.load(session.path)
    loaded.session.close()
    resumed = Chat(model=chat.model, turns=loaded.turns, used=loaded.used)
    assert resumed.turns[1].usage == Done(26_000, 10, cached_tokens=50)
    assert resumed.turns[1].calls[0].result == original
    assert results(resumed) == [original, reminder]
    read(resumed, output)
    resumed.compacted("Checked the source.", 1)
    assert results(resumed) == [original, reminder]
    assert resumed.turns[2].calls[0].result == original


async def test_changed_and_partial_reads_are_still_sent(tmp_path: Path):
    chat = Chat(model=make_model(provider=Provider.CHATGPT))
    path = tmp_path / "a"
    other = tmp_path / "b"
    content = "old\n" * 80
    path.write_text(content)
    other.write_text(content)
    a = await use("read", path=str(path))
    b = await use("read", path=str(other))
    path.write_text("new\n" * 80)
    changed = await use("read", path=str(path))
    explicit = await use("read", path=str(path), offset=1, limit=100)
    partial = await use("read", path=str(path), limit=33)
    assert not explicit.full_read and not partial.full_read
    outputs = [a, b, changed, explicit, partial, partial, a]
    for out in outputs:
        read(chat, out)
    assert results(chat) == [out.text for out in outputs]
    read(chat, a)
    body = chat.ask(RESULTS).body
    assert body["input"][-1]["output"].startswith("[Unchanged")
    assert body["input"][-1]["call_id"] == "8"
    assert body["input"][-3]["output"] == a.text
    path.write_text("a" * 1000)
    assert not tools.read(tools.Read(path=str(path)), 300).full_read
    assert not tools.read(tools.Read(path=str(tmp_path)), 300).full_read


def test_intervening_error_invalidates_a_read_even_when_contents_revert():
    chat = Chat(model=make_model())
    output = Output(text="x" * 900, summary="1 line", took=0, failed=False, full_read="a")
    error = Output(text="not found", summary="", failed=True, took=0)
    for result in (output, error, output):
        read(chat, result)
    assert results(chat) == [output.text, error.text, output.text]
    assert chat.used == 410


def test_pending_estimates_distinguish_numbers_from_words():
    chat = Chat(model=make_model())
    words = "a simple sentence of ordinary words\n" * 100
    numbers = "1,2,3,4,5,6,7,8,9,1,2,3,4,5,6,7,8\n" * 100
    for content in (words, numbers):
        read(chat, Output(text=content, summary="", took=0, failed=False))
        if content == words:
            assert chat.used < 110 + len(content) // 3
        else:
            assert chat.used > 110 + len(content) // 3
    chat.ask(RESULTS)
    chat.receive(Answer("done"))
    chat.receive(Done(3000, 40, reasoning_tokens=30))
    assert chat.used == 3010


def test_parallel_references_follow_call_order_even_on_stop():
    chat = Chat(model=make_model())
    output = Output(text="x" * 900, summary="1 line", took=0, failed=False, full_read="a")
    for stop in (False, True):
        chat.clear()
        chat.ask(Prompt(prompt="go"))
        for i in range(3):
            chat.receive(CallMade(Call(id=str(i), name="read", arguments='{"path":"a"}')))
        chat.receive(Done(50, 10))
        chat.called(1, output)
        chat.called(0, output)
        if stop:
            chat.stop()
        else:
            chat.called(2, output)
        full, second, third = results(chat)
        assert full == output.text and second.startswith("[Unchanged")
        assert "stopped" in third if stop else third == second
        assert chat.used == 60 + sum(len(s.encode()) // 3 for s in results(chat))


async def test_reads_really_run_and_job_news_is_never_shortened(
    serve: Serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "test"
    path.write_text("start\n" * 50)
    bodies: list[Json] = []

    def answer(body: Json) -> str:
        bodies.append(body)
        if len(bodies) == 3:
            path.write_text("changed\n" * 50)
        if len(bodies) == 5:
            return events(text("done"), STOP)
        return events(*call(str(len(bodies)), "read", {"path": str(path)}), STOP)

    chat = Chat(model=make_model())
    agent = Agent(serve(answer), chat)
    news = iter([None, None, None, News("built", "build finished")])
    monkeypatch.setattr(agent.jobs, "news", lambda: next(news))
    await agent.run(Prompt(prompt="inspect"))
    first, second, third, fourth = results(chat)
    assert "start" in first and second.startswith("[Unchanged")
    assert "changed" in third and "changed" in fourth and "build finished" in fourth
    assert bodies[-1]["messages"][-2]["content"][0]["name"] == "read"
    assert bodies[-1]["messages"][-1]["content"][0]["content"] == fourth


@pytest.mark.parametrize("provider", list(Provider))
def test_suggestions_keep_recent_style_constraints_and_last_question(provider: Provider):
    chat = Chat(model=make_model(provider=provider), system="private instructions")
    for i in range(10):
        chat.ask(Prompt(prompt=f"request {i}"))
        chat.receive(Answer("past reply " * 1000))
        chat.receive(Done(20, 10))
    chat.ask(Prompt(prompt="yeah check " + "abc " * 500 + "but don't commit"))
    chat.receive(Thinking("private thoughts"))
    chat.receive(CallMade(Call(id="c", name="bash", arguments='{"command":"secret command"}')))
    chat.receive(Done(100, 20))
    chat.called(0, Output(text="raw output" * 1000, summary="", failed=False, took=0))
    chat.ask(RESULTS)
    chat.receive(Answer("Fixed it. " + "more " * 1000 + "Run the tests?"))
    chat.receive(Done(200, 100))
    before = chat.used, len(chat.turns)
    aside = chat.aside(suggest.PROMPT)
    assert aside and aside[0] == provider
    body = aside[1]
    assert not offered(body)
    data = json.dumps(body)
    assert len(data) < 7000
    for included in ("request 9", "yeah check", "don't commit", "Fixed it.", "Run the tests?"):
        assert included in data
    for omitted in ("request 0", "private", "raw output", "secret command"):
        assert omitted not in data
    assert before == (chat.used, len(chat.turns))
    chat.ask(Prompt(prompt="private job log", label="job ended"))
    chat.receive(Answer("done"))
    chat.receive(Done(200, 100))
    aside = chat.aside(suggest.PROMPT)
    assert aside and "private job log" not in json.dumps(aside[1])


def test_cache_tokens_count_once_and_can_trigger_compaction():
    decoder = anthropic.Decoder(subscription=True)
    usage: Json = {
        "input_tokens": 300,
        "cache_creation_input_tokens": 1000,
        "cache_read_input_tokens": 40_000,
    }
    decoder.decode({"type": "message_start", "message": {"usage": usage}})
    for count in (10, 30):
        decoder.decode({"type": "message_delta", "delta": {}, "usage": {"output_tokens": count}})
    done = decoder.decode({"type": "message_stop"})
    assert isinstance(done, Done)
    assert done == Done(41_300, 30, cached_tokens=40_000, cache_write_tokens=1000)
    chat = Chat(model=make_model(provider=Provider.ANTHROPIC))
    chat.ask(Prompt(prompt="hello"))
    chat.receive(Answer("hi"))
    chat.receive(done)
    assert chat.used == 41_330 and chat.is_full(RESULTS)
    usage = {
        "input_tokens": 41_300,
        "input_tokens_details": {"cached_tokens": 40_000},
        "output_tokens": 30,
        "output_tokens_details": {"reasoning_tokens": 20},
    }
    event = {"type": "response.completed", "response": {"usage": usage}}
    assert responses.Decoder().decode(event) == Done(41_300, 30, 20, cached_tokens=40_000)
