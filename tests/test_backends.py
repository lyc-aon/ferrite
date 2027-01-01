from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from conftest import STOP, TOO_LONG, Serve, call, events, make_model, text

from ferrite.attachments import Attachment
from ferrite.backends import Backends, anthropic, request_body, responses, sse, with_effort
from ferrite.errors import FerriteError, TooLongError
from ferrite.models import (
    Answer,
    AssistantText,
    Call,
    CallMade,
    Done,
    Effort,
    Event,
    Json,
    Output,
    Provider,
    Reasoning,
    Request,
    Sealed,
    Thinking,
    ToolResult,
    ToolUse,
    UserText,
)


async def replay(backends: Backends) -> list[Event]:
    return [event async for event in backends.stream(Provider.SERVER, {})]


# Server-sent events


async def test_events_survive_any_chunk_boundary():
    raw = 'event: a\r\ndata: {"t":"né🦀\u2028"}\r\n\r\n: ping\n\ndata:one\ndata: two\n\n'.encode()
    for split in range(len(raw) + 1):

        async def chunks(split: int = split) -> AsyncIterator[bytes]:
            yield raw[:split]
            yield raw[split:]

        found = [event.decode() async for event in sse.events(chunks())]
        assert found == ['{"t":"né🦀\u2028"}', "one\ntwo"], split


# Anthropic


async def test_unknown_events_do_not_break_a_reply(serve: Serve):
    backends = serve(lambda _: events({"type": "ping"}, text("hi"), STOP))
    assert await replay(backends) == [Answer("hi"), Done(0, 0)]


async def test_tool_use_goes_both_ways(serve: Serve):
    backends = serve(lambda _: events(*call("c1", "read", {"path": "a"}), STOP))
    made = Call(id="c1", name="read", arguments='{"path": "a"}')
    assert (await replay(backends))[0] == CallMade(made)

    made.output = Output(text="17", summary="", failed=False, took=0)
    items = [UserText("add"), Reasoning("hm", []), ToolUse(made), ToolResult(made), UserText("?")]
    assert anthropic.messages(items) == [
        {"role": "user", "content": [{"type": "text", "text": "add"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hm", "signature": ""},
                {"type": "tool_use", "id": "c1", "name": "read", "input": {"path": "a"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "17", "is_error": False},
                {"type": "text", "text": "?"},
            ],
        },
    ]
    # Whatever the model wrote, only an object will do.
    odd = Call(id="c", name="read", arguments='["a"]')
    assert anthropic.messages([ToolUse(odd)])[0]["content"][0]["input"] == {}


def test_a_failed_call_keeps_its_pictures():
    """The service refuses pictures in a result marked as an error, and with
    that every later request of the chat."""
    picture = Attachment(
        path=Path("1.png"), size=1, modified=0, mime="image/png", detail="1×1", images=("eA==",)
    )
    output = Output(text="RuntimeError", summary="", failed=True, took=0, files=(picture,))
    made = Call(id="c1", name="python", arguments="{}", output=output)
    shown, dropped = (
        anthropic.messages([ToolResult(made, files)])[0]["content"][0] for files in ((picture,), ())
    )
    assert [block["type"] for block in shown["content"]] == ["text", "image"]
    assert shown["content"][0]["text"] == made.result
    assert not shown["is_error"]
    assert isinstance(dropped["content"], str)
    assert dropped["is_error"]


async def test_failures_are_reported(serve: Serve):
    error: Json = {"type": "error", "error": {"type": "x", "message": "too bad"}}
    with pytest.raises(FerriteError, match=r"^400 Bad Request: too bad$"):
        await replay(serve(lambda _: httpx.Response(400, json=error)))
    with pytest.raises(FerriteError, match=r"^too bad$"):
        await replay(serve(lambda _: events(error)))
    with pytest.raises(FerriteError, match="mid-reply"):
        await replay(serve(lambda _: events(text("hi"))))
    with pytest.raises(TooLongError):
        await replay(serve(lambda _: events({"type": "error", "error": {"message": TOO_LONG}})))
    with pytest.raises(FerriteError, match="unexpected event: nonsense"):
        await replay(serve(lambda _: "data: nonsense\n\n"))


async def test_a_missing_server_is_a_problem_and_not_the_end():
    async with httpx.AsyncClient() as http:
        client = anthropic.Client(http, "http://127.0.0.1:1")
        with pytest.raises(FerriteError, match=r"127\.0\.0\.1:1: nothing answers there"):
            await client.models()


async def test_the_catalog_lists_the_servers_models(serve: Serve):
    catalog = await serve(lambda _: "").catalog()
    assert [(model.id, model.name, model.context_len) for model in catalog.models] == [
        ("org/m", "m", 32_768)
    ]
    assert not catalog.problems


# OpenAI


def decode(*events: Json) -> list[Event]:
    decoder = responses.Decoder()
    return [event for event in map(decoder.decode, events) if event is not None]


def test_reads_a_reply_with_two_summary_parts():
    part: Json = {"type": "response.reasoning_summary_part.added", "part": {}}
    reasoning: Json = {"type": "reasoning", "encrypted_content": "x"}
    function: Json = {"type": "function_call", "call_id": "c", "name": "read", "arguments": "{}"}
    usage: Json = {
        "input_tokens": 7,
        "output_tokens": 9,
        "output_tokens_details": {"reasoning_tokens": 4},
    }
    assert decode(
        {"type": "response.created", "response": {}},
        {"type": "response.output_item.added", "item": {"type": "reasoning", "summary": []}},
        part,
        {"type": "response.reasoning_summary_text.delta", "delta": "a"},
        part,
        {"type": "response.reasoning_summary_text.delta", "delta": "b"},
        {"type": "response.output_item.done", "item": reasoning},
        {"type": "response.output_item.done", "item": function},
        {"type": "response.output_item.added", "item": {"type": "message"}},
        {"type": "response.output_text.delta", "delta": "hi", "item_id": "x"},
        {"type": "response.completed", "response": {"error": None, "usage": usage}},
    ) == [
        Thinking(""),
        Thinking("a"),
        Thinking("\n\n"),
        Thinking("b"),
        Sealed(reasoning),
        CallMade(Call(id="c", name="read", arguments="{}"), function),
        Answer("hi"),
        Done(7, 9, reasoning_tokens=4),
    ]


@pytest.mark.parametrize(
    ("event", "message"),
    [
        (
            {
                "type": "response.failed",
                "response": {"error": {"code": "usage_limit_reached", "message": "x"}},
            },
            responses.USAGE_URL,
        ),
        (
            {"type": "response.failed", "response": {"error": {"code": "e", "message": "boom"}}},
            "^boom$",
        ),
        ({"type": "response.failed", "response": {"error": None}}, "could not finish"),
        ({"type": "error", "code": "x", "message": "flat"}, "^flat$"),
        (
            {
                "type": "response.incomplete",
                "response": {"incomplete_details": {"reason": "content_filter"}},
            },
            "content_filter",
        ),
    ],
)
def test_failures_say_what_to_do(event: Json, message: str):
    with pytest.raises(FerriteError, match=message):
        decode(event)


def test_a_reply_at_the_length_limit_is_cut_off():
    details = {"reason": "max_output_tokens"}
    assert decode({"type": "response.incomplete", "response": {"incomplete_details": details}}) == [
        Done(0, 0, cut_off=True)
    ]


def test_each_service_gets_its_own_format():
    request = Request(
        model="m",
        system="be kind",
        items=[UserText("hi"), AssistantText("yes"), Reasoning("hm", [{"type": "reasoning"}])],
        effort=Effort.OFF,
        max_tokens=9,
        tools=True,
    )
    server = request_body(Provider.SERVER, request)
    assert (server["system"], server["max_tokens"]) == ("be kind", 9)
    assert server["thinking"] == {"type": "disabled"}
    assert server["tool_choice"] == {"type": "auto"}
    plan = request_body(Provider.CHATGPT, request)
    assert plan["instructions"] == "be kind"
    assert plan["input"] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yes"},
        {"type": "reasoning"},
    ]
    assert plan["reasoning"] == {"effort": "none", "summary": "auto"}
    assert "max_tokens" not in plan
    raised = with_effort(Provider.CHATGPT, plan, Effort.MAX)
    assert raised["reasoning"] == {"effort": "max", "summary": "auto"}


def test_the_model_to_start_with():
    from ferrite.backends import Catalog, Settings

    catalog = Catalog([make_model("a"), make_model("b")], ["ChatGPT: down"])
    assert catalog.choose("b", Settings()).id == "b"
    assert catalog.choose(None, Settings(model=(Provider.SERVER, "b"))).id == "b"
    assert catalog.choose(None, Settings(model=(Provider.SERVER, "gone"))).id == "a"
    with pytest.raises(FerriteError, match="no model called c; ChatGPT: down"):
        catalog.choose("c", Settings())
    with pytest.raises(FerriteError, match="no models found"):
        Catalog().choose(None, Settings())
