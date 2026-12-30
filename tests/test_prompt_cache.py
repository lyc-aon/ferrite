"""Verify the request prefixes on the wire, not a simulated cache hit count."""

import json
from itertools import pairwise
from unittest.mock import AsyncMock

import httpx
import pytest
from conftest import STOP, Serve, call, events, make_model, text

from ferrite.auth import Auth
from ferrite.backends import anthropic, responses
from ferrite.chat import RESULTS, Chat, Prompt
from ferrite.models import (
    Answer,
    Call,
    CallMade,
    Done,
    Effort,
    Json,
    Model,
    Output,
    Picked,
    Provider,
    Sealed,
    Tool,
)


async def test_claude_reuses_the_live_prefix_for_tools_prompts_and_compaction(
    monkeypatch: pytest.MonkeyPatch, serve: Serve
):
    monkeypatch.setattr(Auth, "token", AsyncMock(return_value="test-only"))
    sent: list[Json] = []
    headers: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        headers.append(request.headers["anthropic-beta"])
        return httpx.Response(200, text=events(text("note"), STOP))

    model = Model(
        Provider.ANTHROPIC,
        "claude-opus-5-6",
        "Opus",
        1_000_000,
        (Effort.LOW, Effort.MEDIUM, Effort.HIGH),
        adaptive=True,
    )
    chat = Chat(model=model, wanted=Effort.AUTO)
    extra = (Tool("ext_test", "An MCP tool", {"type": "object"}),)
    first = Prompt(prompt="check this")
    backends = serve(lambda _: pytest.fail("unexpected server request"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backends.claude = anthropic.Subscription(client, backends.claude.auth)
        backends.claude.restore([model])
        # Auto has a single actual choice throughout the exchange.
        chat.ask(first, extra=extra)
        chat.receive(Picked(Effort.MEDIUM))
        signed = {"type": "thinking", "thinking": "check", "signature": "signed"}
        chat.receive(Sealed(signed))
        chat.receive(CallMade(Call(id="t1", name="bash", arguments="{}")))
        chat.receive(Done(1000, 200))
        log = "test_order (tests.Orders.test_order) ... ok\n" * 250 + "OK\n"
        chat.called(0, Output(text=log, summary="ok", failed=False, took=0))
        live = chat.ask(RESULTS, extra=extra).body
        await backends.text(model.provider, live)
        chat.receive(Answer("done"))
        chat.receive(Done(6000, 50))
        aside = chat.aside("suggest")
        assert aside and "cache_control" not in str(aside[1])
        chat.wanted = Effort.MEDIUM
        follow = chat.ask(Prompt(prompt="next task"), extra=extra).body
        await backends.text(model.provider, follow)
        chat.receive(Sealed({**signed, "signature": "later"}))
        chat.receive(CallMade(Call(id="t2", name="read", arguments="{}")))
        chat.receive(Done(6100, 50))
        chat.called(0, Output(text="unseen", summary="ok", failed=False, took=0))
        plan = chat.plan_compaction(extra=extra)
        assert plan.until == 1
        assert (await plan.write_note(backends)).startswith("note")

    original, next_task, summary = sent
    cache = {"type": "ephemeral", "ttl": "1h"}
    assert original["cache_control"] == next_task["cache_control"] == cache
    assert original["system"][-1]["cache_control"] == cache
    assert original["tools"][-1]["name"] == "mcp__ext_test"
    assert original["messages"][1]["content"][0] == signed
    assert next_task["messages"][:3] == original["messages"]
    for key in ("tools", "system", "tool_choice", "output_config", "thinking"):
        assert original[key] == next_task[key] == summary[key]
    assert summary["messages"][:2] == original["messages"][:2]
    result, end = summary["messages"][2]["content"]
    assert result == original["messages"][2]["content"][0] | {"cache_control": cache}
    assert result["content"] == log and "cache_control" not in end
    assert "unseen" not in str(summary) and "next task" not in str(summary)
    assert "inline-tools" not in headers[0] and "inline-tools-2026-09-15" in headers[-1]
    assert "mid-conversation-output-config-2026-07-01" in headers[-1]
    directive = summary["messages"][-1]
    assert directive["output_config"] == {"effort": "low"}
    assert directive["content"][-2] == {
        "type": "tool_removal",
        "tool": {"type": "tool_reference", "name": "mcp__ext_test"},
    }
    chat.compacted("note", plan.until)
    resumed = chat.ask(RESULTS, extra=extra).body
    assert resumed["system"] == original["system"]
    assert "unseen" in str(resumed) and "signature" not in str(resumed)


async def test_older_claude_cannot_use_tools_or_pass_off_a_preamble_as_a_note(
    monkeypatch: pytest.MonkeyPatch, serve: Serve
):
    monkeypatch.setattr(Auth, "token", AsyncMock(return_value="test-only"))
    sent: list[Json] = []

    def reply(body: Json) -> str:
        sent.append(body)
        if len(sent) == 1:
            return events(text("I will run this"), *call("id", "mcp__bash", {}), STOP)
        return events(text("real note"), STOP)

    model = make_model("claude-sonnet-4-6", provider=Provider.ANTHROPIC)
    backend = serve(reply)
    backend.claude.restore([model])
    chat = Chat(model=model)
    live = chat.ask(Prompt(prompt="older" * 1400)).body
    chat.receive(Answer("done"))
    chat.receive(Done(3000, 10))
    note = await chat.plan_compaction().write_note(backend)
    summary, fallback = sent
    assert summary["system"] == live["system"]
    assert summary["messages"][0]["content"][0]["cache_control"] == live["cache_control"]
    assert summary["messages"][-1]["role"] == "user"
    assert "cache_control" not in str(fallback) and fallback["tool_choice"] == {"type": "none"}
    assert note.startswith("real note") and "I will run" not in note


async def test_gpt_reuses_the_live_prefix_for_tools_prompts_and_compaction(
    monkeypatch: pytest.MonkeyPatch, serve: Serve
):
    monkeypatch.setattr(Auth, "token", AsyncMock(return_value="test-only"))
    sent: list[Json] = []
    sessions: list[str | None] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        sessions.append(request.headers.get("session-id"))
        done: Json = {"type": "response.completed", "response": {}}
        return httpx.Response(
            200, text=events({"type": "response.output_text.delta", "delta": "note"}, done)
        )

    efforts = (Effort.LOW, Effort.HIGH)
    model = make_model("gpt-6.3-astra", provider=Provider.CHATGPT, efforts=efforts)
    chat = Chat(model=model)
    backends = serve(lambda _: pytest.fail("unexpected server request"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backends.chatgpt = responses.Client(client, "http://openai", backends.chatgpt.auth)
        chat.ask(Prompt(prompt="check this"))
        reasoning = {"type": "reasoning", "encrypted_content": "sealed"}
        chat.receive(Sealed(reasoning))
        chat.receive(CallMade(Call(id="t1", name="bash", arguments="{}")))
        chat.receive(Done(1000, 200))
        log = "test_order (tests.Orders.test_order) ... ok\n" * 250 + "OK\n"
        chat.called(0, Output(text=log, summary="ok", failed=False, took=0))
        await backends.text(model.provider, chat.ask(RESULTS).body)
        chat.receive(Answer("done"))
        chat.receive(Done(6000, 50))
        await backends.text(model.provider, chat.ask(Prompt(prompt="next task")).body)
        chat.receive(Sealed({**reasoning, "encrypted_content": "later"}))
        chat.receive(CallMade(Call(id="t2", name="read", arguments="{}")))
        chat.receive(Done(6100, 50))
        chat.called(0, Output(text="unseen", summary="ok", failed=False, took=0))
        plan = chat.plan_compaction()
        assert plan.until == 1
        assert (await plan.write_note(backends)).startswith("note")
        aside = chat.aside("suggest")
        assert aside is None or "prompt_cache_key" not in aside[1]

    original, next_task, summary = sent
    before = original["input"]
    # Never in `instructions`, which newer models don't cache.
    assert before[0] == {"role": "developer", "content": chat.instructions}
    assert reasoning in before and before[-1]["output"] == log
    assert next_task["input"][: len(before)] == before == summary["input"][: len(before)]
    for key in ("model", "tools", "reasoning", "prompt_cache_key"):
        assert original[key] == next_task[key] == summary[key]
    assert not any("instructions" in body for body in sent)
    # Nothing else: ChatGPT plans refuse a `configuration_update`.
    end, directions = summary["input"][len(before) :]
    assert (end["role"], directions["role"]) == ("user", "developer")
    assert summary["tool_choice"] == "none" and "unseen" not in str(summary)
    # The session is what finds the cache, and it outlives a note or a new process.
    assert set(sessions) == {original["prompt_cache_key"]}
    chat.compacted("note", plan.until)
    resumed = Chat(model=model, turns=chat.turns, compactions=chat.compactions)
    after = resumed.ask(RESULTS).body
    assert after["prompt_cache_key"] == original["prompt_cache_key"]
    assert after["input"][0] == before[0]
    assert "unseen" in str(after) and "encrypted_content" not in str(after["input"])


def opus(**options: object) -> Chat:
    efforts = (Effort.LOW, Effort.MEDIUM, Effort.HIGH, Effort.MAX)
    model = make_model("claude-opus-5-6", provider=Provider.ANTHROPIC, efforts=efforts)
    return Chat(model=model, **options)  # pyright: ignore[reportArgumentType]


def use_tool(chat: Chat) -> Json:
    """Finishes the reply with a call, and returns the request with its result."""
    chat.receive(CallMade(Call(id=f"t{len(chat.turns)}", name="bash", arguments="{}")))
    chat.receive(Done(1000, 50))
    chat.called(0, Output(text="out " * 900, summary="", failed=False, took=0))
    return chat.ask(RESULTS).body


def answer(chat: Chat) -> None:
    chat.receive(Answer("done"))
    chat.receive(Done(1000, 50))


def note(effort: str) -> Json:
    return {"role": "system", "content": [], "output_config": {"effort": effort}}


def test_another_effort_leaves_the_conversation_before_it_alone():
    chat = opus()
    sent = [chat.ask(Prompt(prompt="one")).body]
    sent.append(use_tool(chat))
    # Changed while a task runs: Claude only takes it with something new.
    chat.wanted = Effort.LOW
    sent.append(use_tool(chat))
    assert "output_config" not in str(sent[-1]["messages"])
    answer(chat)
    sent.append(chat.ask(Prompt(prompt="two")).body)
    assert sent[-1]["messages"][-1] == note("low")
    sent.append(use_tool(chat))
    answer(chat)
    stopped = chat.ask(Prompt(prompt="three")).body
    assert stopped["messages"][-1]["role"] == "user", "still the same"
    # A new attempt and a steer keep it in place.
    chat.wanted = Effort.MAX
    chat.stop()
    sent.append(chat.ask(Prompt(prompt="four")).body)
    chat.retry()
    sent.append(use_tool(chat))
    answer(chat)
    for before, after in pairwise(sent):
        assert after["messages"][: len(before["messages"])] == before["messages"]
    for body in sent:
        assert body["output_config"] == {"effort": "high"}
    notes = [m for m in sent[-1]["messages"] if m["role"] == "system"]
    assert notes == [note("low"), note("max")]

    # The same from the saved chat, and the note is written at a low effort.
    turns = [type(t).model_validate(t.model_dump(mode="json")) for t in chat.turns]
    resumed = opus(turns=turns, used=chat.used, wanted=Effort.MAX)
    body = resumed.ask(Prompt(prompt="five")).body
    assert body["messages"][: len(sent[-1]["messages"])] == sent[-1]["messages"]
    assert body["output_config"] == {"effort": "high"}
    answer(resumed)
    plan = resumed.plan_compaction()
    assert plan.handoff and plan.handoff["output_config"] == {"effort": "high"}
    assert plan.handoff["messages"][-1]["output_config"] == {"effort": "low"}
    # What follows a note starts over.
    resumed.compacted("the note", len(resumed.turns))
    body = resumed.ask(Prompt(prompt="six")).body
    assert body["output_config"] == {"effort": "max"} and "low" not in str(body["messages"])


async def test_auto_effort_adds_what_it_picked_at_the_end(
    monkeypatch: pytest.MonkeyPatch, serve: Serve
):
    monkeypatch.setattr(Auth, "token", AsyncMock(return_value="test-only"))
    ratings = iter(["medium", "medium", "high"])
    backends = serve(lambda _: events(text(next(ratings)), STOP))
    chat = opus(wanted=Effort.AUTO)
    assert chat.model
    backends.claude.restore([chat.model])
    sent: list[Json] = []
    for prompt in ("first", "second", "third"):
        body, picked = await chat.ask(Prompt(prompt=prompt)).prepare(backends)
        assert picked
        chat.receive(picked)
        sent.append(body)
        # The next request says the same again.
        after = use_tool(chat)
        assert after["output_config"] == body["output_config"] == {"effort": "medium"}
        assert after["messages"][: len(body["messages"])] == body["messages"]
        answer(chat)
    assert [m for m in sent[1]["messages"] if m["role"] == "system"] == []
    assert sent[2]["messages"][-1] == note("high")


def test_other_models_change_the_effort_of_the_whole_request():
    for provider, id in (
        (Provider.ANTHROPIC, "claude-sonnet-4-6"),
        (Provider.CHATGPT, "gpt-6.3-astra"),
        (Provider.SERVER, "m"),
    ):
        chat = Chat(model=make_model(id, provider=provider, efforts=(Effort.LOW, Effort.HIGH)))
        chat.ask(Prompt(prompt="one"))
        chat.wanted = Effort.LOW
        body = use_tool(chat)
        config: Json = body["reasoning"] if provider == Provider.CHATGPT else body["output_config"]
        assert config["effort"] == "low"
        history: list[Json] = body["input" if provider == Provider.CHATGPT else "messages"]
        assert "system" not in [message.get("role") for message in history]
