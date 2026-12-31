"""Chat Completions, and OpenCode Go, which speaks it."""

import json
from collections.abc import AsyncIterator
from itertools import pairwise
from pathlib import Path

import httpx
import pytest
from conftest import make_model, offered

from ferrite.attachments import Attachment
from ferrite.auth import ANTHROPIC, CHATGPT, Auth
from ferrite.backends import Backends, anthropic, keyed, request_body, responses, retry
from ferrite.backends.completions import END_OF_REPLY, Decoder, messages, traits
from ferrite.chat import RESULTS, Chat, Phase, Prompt
from ferrite.errors import FerriteError, TooLongError
from ferrite.login import Choice, choices
from ferrite.models import (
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

GO = Provider.OPENCODE
END = "data: [DONE]\n\n"


def entry(id: str, *, effort: list[str] | None = None, thinks: bool = True, **more: Json) -> Json:
    reasoning: Json = {"supported": thinks} | ({"effort": effort} if effort else {})
    return {
        "id": id,
        "name": id.upper(),
        "capabilities": {"tools": {"supported": True}, "reasoning": reasoning},
        "limit": {"context": 200_000, "output": 9_000},
    } | more


LISTED = [
    entry("glm", effort=["low", "high", "max"]),
    entry("hy", effort=["none", "minimal", "high"]),
    entry("mimo"),
    entry("plain", thinks=False, limit={"context": 100, "input": 80}),
    entry("gift-free"),
    {"id": "embedding", "capabilities": {"tools": {"supported": False}}, "limit": {}},
]


def said(*deltas: Json, reason: str | None = "stop", usage: Json | None = None) -> str:
    chunks: list[Json] = [{"choices": [{"delta": delta}]} for delta in deltas]
    chunks.append({"choices": [{"delta": {}, "finish_reason": reason}]})
    chunks.append({"choices": [], "usage": usage or {"prompt_tokens": 20, "completion_tokens": 3}})
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)


def called(id: str | None, name: str, arguments: str, index: int = 0, **more: Json) -> Json:
    function = {"name": name, "arguments": arguments}
    part: Json = {"index": index, "type": "function", "function": function}
    return {"tool_calls": [part | ({"id": id} if id else {}) | more]}


class Go:
    def __init__(self, folder: Path) -> None:
        self.sent: list[Json] = []
        self.sessions: list[str] = []
        self.replies: list[httpx.Response | str] = []
        self.http = http = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))
        self.backends = Backends(
            server=anthropic.Client(http, "http://local"),
            chatgpt=responses.Client(http, "http://openai", Auth(http, CHATGPT, folder / "c")),
            claude=anthropic.Subscription(http, Auth(http, ANTHROPIC, folder / "a")),
            keyed=keyed(http),
        )

    def _answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "local":
            return httpx.Response(200, json={"data": []})
        assert request.url.host == "opencode.ai"
        if request.headers["authorization"] != "Bearer good":
            return httpx.Response(401, json={"error": {"message": "Invalid credential"}})
        if request.url.path == "/inference/go/openai/v1/models":
            return httpx.Response(200, json={"data": LISTED})
        assert request.url.path == "/inference/go/openai/v1/chat/completions"
        self.sent.append(json.loads(request.content))
        self.sessions.append(request.headers["x-opencode-session"])
        reply = self.replies.pop(0)
        return httpx.Response(200, text=reply) if isinstance(reply, str) else reply

    async def ask(self, body: Json, reply: httpx.Response | str) -> list[Event]:
        self.replies.append(reply)
        return [event async for event in self.backends.stream(GO, body)]


@pytest.fixture
async def go(config: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Go]:
    monkeypatch.setenv("OPENCODE_API_KEY", "good")
    go = Go(config)
    yield go
    await go.http.aclose()


async def test_the_list_says_what_each_model_can_do(go: Go, monkeypatch: pytest.MonkeyPatch):
    catalog = await go.backends.catalog()
    assert not catalog.problems
    assert {m.id: (m.name, m.context_len, m.efforts) for m in catalog.models} == {
        "glm": ("GLM", 200_000, (Effort.LOW, Effort.HIGH, Effort.MAX)),
        "hy": ("HY", 200_000, (Effort.OFF, Effort.HIGH)),
        "mimo": ("MIMO", 200_000, (Effort.HIGH,)),
        "plain": ("PLAIN", 80, (Effort.OFF,)),
    }
    assert go.backends.cached().models == catalog.models

    monkeypatch.delenv("OPENCODE_API_KEY")
    assert not (await go.backends.catalog()).models
    login = choices(go.backends.accounts, "login", ["opencode"])
    assert isinstance(login, Choice)
    with pytest.raises(FerriteError, match="OpenCode Go does not accept that key"):
        await login.run(print, "bad")
    await login.run(print, "good")
    assert len((await go.backends.catalog()).models) == 4


async def test_effort_and_length_fit_the_model(go: Go):
    models = {model.id: model for model in (await go.backends.catalog()).models}
    wanted = {"glm": "low", "hy": "none", "mimo": None, "plain": None}
    for id, effort in wanted.items():
        chat = Chat(model=models[id], wanted=Effort.OFF)
        await go.ask(chat.ask(Prompt(prompt="hi")).body, said({"content": "yo"}) + END)
        assert go.sent[-1].get("reasoning_effort") == effort
        assert go.sent[-1]["max_tokens"] <= 9_000
        assert "session" not in go.sent[-1] and "tool_choice" not in go.sent[-1]

    # What ferrite asks by itself has room to think, unless it does not think.
    for id, room in (("glm", 64 + 4096), ("hy", 64)):
        request = Request(id, [UserText("?")], Effort.OFF.on(models[id]), 64)
        assert request_body(GO, request)["max_tokens"] == room
        assert not offered(request_body(GO, request))


async def test_a_chat_only_ever_grows(go: Go):
    chat = Chat(model=make_model("glm", provider=GO, context_len=60_000), wanted=Effort.HIGH)

    async def reply(body: Json, *deltas: Json) -> None:
        for event in await go.ask(body, said(*deltas) + END):
            chat.receive(event)

    await reply(
        chat.ask(Prompt(prompt="Look.")).body,
        {"reasoning_content": "Two "},
        {"reasoning_content": "files."},
        {"content": "On it."},
        called("a", "read", '{"path"'),
        called("a", "", ': "x"}'),
        called("b", "read", '{"path": "y"}', index=1),
    )
    first, second = chat.pending_calls
    assert (first.id, first.name, first.arguments) == ("a", "read", '{"path": "x"}')
    assert (second.id, second.arguments) == ("b", '{"path": "y"}')
    picture = Attachment(
        path=Path("x"), size=1, modified=0, mime="image/png", detail="", images=("AAAA",)
    )
    for i, files in enumerate(((picture,), ())):
        result = Output(text="w " * 9000, summary="", failed=False, took=0, files=files)
        chat.called(i, result)
    await reply(chat.ask(RESULTS).body, {"reasoning_content": "Hm."}, {"content": "Seen."})
    await reply(chat.ask(Prompt(prompt="And?")).body, {"content": "Done."})
    chat.used = 20_000
    plan = chat.plan_compaction()
    assert plan.handoff

    for before, after in pairwise(go.sent):
        assert after["messages"][: len(before["messages"])] == before["messages"]
    # The note is about the older part, so it only has the beginning in common.
    *history, _, _ = plan.handoff["messages"]
    assert len(history) > 3 and go.sent[-1]["messages"][: len(history)] == history
    for body in (*go.sent, plan.handoff):
        for name in ("tools", "reasoning_effort"):
            assert body[name] == go.sent[0][name]
    assert len(set(go.sessions)) == 1 and go.sessions[0].startswith("ses_")
    sent = go.sent[-1]["messages"]
    assert [m["role"] for m in sent] == [
        *("system", "user", "assistant", "tool", "tool", "user", "assistant", "user")
    ]
    assert sent[2]["reasoning_content"] == "Two files." and sent[2]["content"] == "On it."
    assert [c["id"] for c in sent[2]["tool_calls"]] == ["a", "b"]
    # Only users can show pictures.
    assert sent[5]["content"][0]["image_url"]["url"] == "data:image/jpeg;base64,AAAA"
    assert sent[6]["reasoning_content"] == "Hm."
    # Thinking about the note must not go past the context.
    assert plan.handoff["max_tokens"] < 60_000 - 20_000


def test_calls_of_other_models_get_an_empty_reasoning():
    call = Call(id="a", name="read", arguments="", output=None)
    items = [UserText("hi"), ToolUse(call), ToolResult(call)]
    assert messages(items)[1] == {
        "role": "assistant",
        "content": "",
        "reasoning_content": "",
        "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "read", "arguments": "{}"}}
        ],
    }
    # Some services refuse the field.
    strict = traits(reasoning=None)
    request = Request("m", [Reasoning("hm", []), *items], Effort.HIGH, 9)
    assert "hm" not in json.dumps(strict.body(request))
    assert "reasoning_content" not in json.dumps(strict.body(request))


def decoded(reply: str) -> list[Event]:
    decoder = Decoder()
    chunks = [json.loads(line[6:]) for line in reply.splitlines() if line]
    return [event for chunk in [*chunks, END_OF_REPLY] for event in decoder.decode(chunk)]


def test_what_services_do_differently():
    # Two calls with one number, as from Gemini, whose signature has to go back.
    signed = {"google": {"thought_signature": "s"}}
    events = decoded(
        said(called("a", "x", "{}", extra_content=signed), called("b", "y", "{}"), reason="stop")
    )
    match events:
        case [Sealed(item), CallMade(a), CallMade(b), Done()]:
            assert (a.id, b.id) == ("a", "b")
            (message,) = messages([Reasoning("", [item]), ToolUse(a), ToolUse(b)])
            assert message["tool_calls"][0]["extra_content"] == signed
            assert "extra_content" not in message["tool_calls"][1]
        case _:
            pytest.fail(str(events))

    # No ids at all.
    (made, _) = decoded(said(called(None, "x", "{}")))
    assert isinstance(made, CallMade) and made.call.id
    # The same thought twice.
    assert decoded(said({"reasoning": "a", "reasoning_content": "a"}))[0] == Thinking("a")

    # The last call of a reply that was cut off is not complete.
    usage: Json = {
        "prompt_tokens": 50,
        "completion_tokens": 9,
        "prompt_tokens_details": {"cached_tokens": 40},
        "completion_tokens_details": {"reasoning_tokens": 5},
    }
    cut = decoded(said(called("a", "x", '{"pa'), reason="length", usage=usage))
    assert cut == [Done(50, 9, 5, cut_off=True, cached_tokens=40)]
    with pytest.raises(FerriteError, match="content_filter"):
        decoded(said(reason="content_filter"))


async def test_failures(go: Go):
    body = Chat(model=make_model("glm", provider=GO)).ask(Prompt(prompt="hi")).body
    # Complete without the last line, but not without a reason to end.
    assert isinstance((await go.ask(body, said({"content": "yo"})))[-1], Done)
    with pytest.raises(retry.TransientError, match="mid-reply"):
        await go.ask(body, said({"content": "yo"}, reason=None))
    for error in ({"message": "overloaded", "code": 503}, "overloaded"):
        with pytest.raises(FerriteError, match="overloaded"):
            await go.ask(body, f"data: {json.dumps({'error': error})}\n\n")
    too_long = {"error": {"message": "Your input exceeds the context window of this model."}}
    with pytest.raises(TooLongError):
        await go.ask(body, httpx.Response(400, json=too_long))
    with pytest.raises(FerriteError, match="does not accept the key; use /login"):
        await go.ask(body, httpx.Response(401, json={"error": {"message": "key=secret"}}))


async def test_a_turn_ends_as_with_any_other_provider(go: Go):
    chat = Chat(model=make_model("glm", provider=GO))
    for event in await go.ask(chat.ask(Prompt(prompt="hi")).body, said({"content": "yo"}) + END):
        chat.receive(event)
    assert chat.turns[-1].phase == Phase.DONE and chat.used == 23
