"""The connection that stays open for a chat, against a stand-in for the service."""

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from conftest import Serve, make_model
from websockets.asyncio.server import ServerConnection
from websockets.asyncio.server import serve as listen

from ferrite.agent import Agent, Queued
from ferrite.attachments import Attachment
from ferrite.auth import CHATGPT, Auth
from ferrite.backends import Backends, live, responses
from ferrite.chat import Chat, Phase, Prompt
from ferrite.models import Effort, Json, Limit, Provider


class Service:
    """Keeps what was said on each connection, as the real one does."""

    def __init__(self) -> None:
        self.asked: list[Json] = []
        """Every request, with `on` for the connection it came on."""
        self.connections: list[ServerConnection] = []
        self.steers: list[Json] = []
        self.script: list[Callable[[Talk], Awaitable[None]]] = []
        """What to do for each reply. After that, a short answer."""

    async def __call__(self, socket: ServerConnection) -> None:
        self.connections.append(socket)
        talk = Talk(self, socket)
        async for text in socket:
            await talk.hear(json.loads(text))


class Talk:
    def __init__(self, service: Service, socket: ServerConnection) -> None:
        self.service = service
        self.socket = socket
        self.known: dict[str, list[Json]] = {}
        self.input: list[Json] = []
        self.id = ""
        self.output: list[Json] = []
        self.steer: Json | None = None

    async def hear(self, message: Json) -> None:
        service = self.service
        if message["type"] == "response.steer":
            service.steers.append(message)
            assert message["previous_response_id"] == self.id
            self.steer = message["input"][0]
            return
        service.asked.append(message | {"on": len(service.connections)})
        before = message.get("previous_response_id")
        if before is not None and before not in self.known:
            await self.say("error", error={"code": "previous_response_not_found", "message": "x"})
            return
        assert "stream" not in message
        self.input = [*self.known.get(before or "", []), *message["input"]]
        await self.reply()

    async def reply(self) -> None:
        self.id, self.output = f"r{len(self.service.asked)}-{len(self.known)}", []
        await self.say("response.created", response={"id": self.id})
        if self.service.script:
            await self.service.script.pop(0)(self)
        else:
            await self.write("ok")
            await self.end()

    async def say(self, kind: str, **rest: object) -> None:
        await self.socket.send(json.dumps({"type": kind, **rest}))

    async def item(self, item: Json) -> None:
        self.output.append(item)
        await self.say("response.output_item.done", item=item)

    async def think(self, thought: str) -> None:
        await self.item({"type": "reasoning", "id": thought, "encrypted_content": thought})

    async def write(self, text: str) -> None:
        await self.say("response.output_text.delta", delta=text)
        content = [{"type": "output_text", "text": text}]
        await self.item(
            {"type": "message", "role": "assistant", "phase": "final_answer", "content": content}
        )

    async def call(self, id: str, command: str) -> None:
        arguments = json.dumps({"command": command})
        await self.item(
            {"type": "function_call", "call_id": id, "name": "bash", "arguments": arguments}
        )

    async def end(self, kind: str = "response.completed", **rest: object) -> None:
        self.known[self.id] = [*self.input, *self.output]
        usage = {"input_tokens": 10 * len(self.input), "output_tokens": 5}
        await self.say(kind, response={"id": self.id, "usage": usage, **rest})

    async def heard(self) -> Json:
        """Waits for a message from the user."""
        while self.steer is None:
            await self.hear(json.loads(await self.socket.recv()))
        steer, self.steer = self.steer, None
        return steer

    async def accept(self) -> None:
        await self.say("response.steer.accepted", steer={"id": "s"})


@asynccontextmanager
async def talking(
    serve: Serve, config: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[tuple[Service, Agent, Backends]]:
    monkeypatch.setattr(Auth, "token", AsyncMock(return_value="test-only"))
    service = Service()
    backends = serve(lambda _: pytest.fail("not this server"))
    async with listen(service, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        http = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: pytest.fail("not without the connection"))
        )
        auth = Auth(http, CHATGPT, config / "codex.json")
        client = responses.Client(http, "http://openai", auth, f"ws://127.0.0.1:{port}")
        backends.chatgpt = client
        model = make_model(
            "gpt-6.3-astra", provider=Provider.CHATGPT, efforts=(Effort.LOW, Effort.HIGH)
        )
        agent = Agent(backends, Chat(model=model))
        try:
            yield service, agent, backends
        finally:
            client.hang_up()
            agent.end()


def said(chat: Chat) -> list[Json]:
    """The whole conversation, as a full request has it."""
    return (
        Chat(model=chat.model, turns=[*chat.turns], compactions=chat.compactions)
        .ask(Prompt(prompt="next"))
        .body["input"][:-1]
    )


async def test_only_what_is_new_goes_out(
    serve: Serve, config: Path, monkeypatch: pytest.MonkeyPatch
):
    async def work(talk: Talk) -> None:
        await talk.think("a")
        await talk.write("Looking.")
        await talk.think("b")
        await talk.call("c1", "echo hello")
        windows = {"primary": {"used_percent": 40, "window_minutes": 300, "reset_at": 2**40}}
        extra = {"secondary": None, "allowed": True}
        await talk.say("codex.rate_limits", rate_limits=windows | extra)
        await talk.say("codex.rate_limits", rate_limits=None)
        await talk.end()

    async with talking(serve, config, monkeypatch) as (service, agent, backends):
        service.script = [work]
        await agent.run(Prompt(prompt="go"))
        await agent.run(Prompt(prompt="more"))
        first, results, more = service.asked
        assert [x["role"] for x in first["input"]] == ["developer", "user"]
        (result,) = results["input"]
        assert result["type"] == "function_call_output" and "hello" in result["output"]
        assert more["input"] == [{"role": "user", "content": "more"}]
        assert results["previous_response_id"] and more["previous_response_id"]
        assert len(service.connections) == 1
        headers = service.connections[0].request
        assert headers and headers.headers["session-id"] == first["prompt_cache_key"]
        assert backends.chatgpt.limits == (Limit(40, 300, 2**40),)
        # What the service knows is just what a full request would say.
        whole = said(agent.chat)
        assert [x.get("type") for x in whole[2:7]] == [
            "reasoning",
            "message",
            "reasoning",
            "function_call",
            "function_call_output",
        ]

        # Another connection gets all of it.
        backends.chatgpt.hang_up()
        await agent.run(Prompt(prompt="again"))
        assert service.asked[-1]["input"] == [*whole, {"role": "user", "content": "again"}]
        assert "previous_response_id" not in service.asked[-1] and len(service.connections) == 2
        # So does a request that is not a continuation, on the same one.
        agent.chat.compacted("the note", len(agent.chat.turns))
        await agent.run(Prompt(prompt="after"))
        assert "the note" in str(service.asked[-1]["input"][1])
        assert "previous_response_id" not in service.asked[-1] and len(service.connections) == 2


async def test_a_document_needs_a_connection_of_its_own(
    serve: Serve, config: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf = Attachment(
        path=Path("a.pdf"), size=1, modified=0, mime="application/pdf", detail="", pdf="AAAA"
    )
    async with talking(serve, config, monkeypatch) as (service, agent, _):
        for prompt in (
            Prompt(prompt="one"),
            Prompt(prompt="two", attachments=(pdf,)),
            Prompt(prompt="three"),
        ):
            await agent.run(prompt)
        assert ["previous_response_id" in x for x in service.asked] == [False, False, True]
        assert "input_file" in str(service.asked[1])
        assert [x["on"] for x in service.asked] == [1, 2, 2]


async def test_a_lost_connection_is_replaced(
    serve: Serve, config: Path, monkeypatch: pytest.MonkeyPatch
):
    async def vanish(talk: Talk) -> None:
        talk.known.clear()
        await talk.write("one")
        await talk.end()
        talk.known.clear()

    async def drop(talk: Talk) -> None:
        await talk.think("half")
        await talk.socket.close()

    async with talking(serve, config, monkeypatch) as (service, agent, _):
        service.script = [vanish]
        await agent.run(Prompt(prompt="first"))
        # The service no longer knows: once more in full, unseen by the user.
        await agent.run(Prompt(prompt="second"))
        assert [x["on"] for x in service.asked] == [1, 1, 2]
        assert "previous_response_id" not in service.asked[2]
        # Losing it midway counts as a failed attempt.
        monkeypatch.setattr("ferrite.backends.retry.sleep", AsyncMock())
        service.script = [drop]
        await agent.run(Prompt(prompt="third"))
        assert [x["on"] for x in service.asked[3:]] == [2, 3]
        assert [turn.answer for turn in agent.chat.turns] == ["one", "ok", "ok"]
        assert agent.chat.turns[-1].sealed[0]["type"] == "message"


async def test_plain_requests_when_no_connection_can_be_made(
    serve: Serve, config: Path, monkeypatch: pytest.MonkeyPatch
):
    async with talking(serve, config, monkeypatch) as (_, agent, backends):
        events: list[Json] = [
            {"type": "response.output_text.delta", "delta": "plain"},
            {"type": "response.completed", "response": {}},
        ]
        text = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        http = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, text=text))
        )
        tries = AsyncMock(wraps=live.Line.open)
        monkeypatch.setattr(live.Line, "open", tries)
        backends.chatgpt = responses.Client(
            http, "http://openai", backends.chatgpt.auth, "ws://127.0.0.1:1"
        )
        for _ in range(2):
            await agent.run(Prompt(prompt="hi"))
        assert [turn.answer for turn in agent.chat.turns] == ["plain", "plain"]
        assert tries.await_count == 1, "not again right away"


async def until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not condition():  # noqa: ASYNC110
            await asyncio.sleep(0.01)


async def steered(agent: Agent, prompt: str, message: str, when: Callable[[], bool]) -> None:
    """Runs `prompt`, and writes `message` meanwhile."""
    task = asyncio.create_task(agent.run(Prompt(prompt=prompt)))
    await until(when)
    agent.queue(Queued(Prompt(prompt=message)))
    async with asyncio.timeout(5):
        await task


async def test_a_message_stops_the_model_before_it_acts(
    serve: Serve, config: Path, monkeypatch: pytest.MonkeyPatch
):
    async def think(talk: Talk) -> None:
        await talk.say("response.output_item.added", item={"type": "reasoning"})
        steer = await talk.heard()
        assert steer == {"role": "user", "content": "don't"}
        await talk.accept()
        await talk.think("so far")
        await talk.end("response.incomplete", incomplete_details={"reason": "steered"})
        # The service goes on by itself.
        talk.input = [*talk.known[talk.id], steer]
        await talk.reply()

    async with talking(serve, config, monkeypatch) as (service, agent, _):
        service.script = [think]
        chat = agent.chat
        await steered(
            agent, "do it", "don't", lambda: bool(chat.live and chat.live.phase == Phase.THINKING)
        )
        assert len(service.asked) == 1 and len(service.steers) == 1 and not agent.queued
        assert [turn.phase for turn in chat.turns] == [Phase.STEERED, Phase.DONE]
        assert chat.turns[1].input == Prompt(prompt="don't", steering=True)
        # Both sides agree on what was said, with the reasoning so far.
        whole = said(chat)
        assert [x.get("type", x.get("role")) for x in whole] == [
            "developer",
            "user",
            "reasoning",
            "user",
            "message",
        ]
        await agent.run(Prompt(prompt="next"))
        assert service.asked[-1]["input"] == [{"role": "user", "content": "next"}]


async def test_a_message_written_before_the_reply_starts_is_offered_too(
    serve: Serve, config: Path, monkeypatch: pytest.MonkeyPatch
):
    async def think(talk: Talk) -> None:
        await talk.say("response.output_item.added", item={"type": "reasoning"})
        await talk.heard()
        await talk.accept()
        await talk.write("done")
        await talk.end()
        talk.input = [*talk.known[talk.id], {"role": "user", "content": "early"}]
        await talk.reply()

    async with talking(serve, config, monkeypatch) as (service, agent, _):
        service.script = [think]
        await steered(agent, "do it", "early", lambda: bool(agent.chat.turns))
        assert len(service.steers) == 1 and len(service.asked) == 1
        assert [turn.answer for turn in agent.chat.turns] == ["done", "ok"]


async def test_a_message_waits_for_results_with_the_service(
    serve: Serve, config: Path, monkeypatch: pytest.MonkeyPatch
):
    async def call(talk: Talk) -> None:
        await talk.say("response.output_item.added", item={"type": "reasoning"})
        await talk.heard()
        await talk.call("c1", "echo hello")
        await talk.end()
        # The word on the message can come last.
        await talk.accept()
        await talk.say("response.steer.pending", steer={"id": "s"})

    async with talking(serve, config, monkeypatch) as (service, agent, _):
        service.script = [call]
        chat = agent.chat
        await steered(
            agent, "do it", "and then", lambda: bool(chat.live and chat.live.phase == "thinking")
        )
        first, second = service.asked
        # The service puts the message in itself.
        assert [x["type"] for x in second["input"]] == ["function_call_output"]
        assert "and then" not in str(first) + str(second)
        assert chat.turns[1].input == Prompt(prompt="and then", steering=True)


@pytest.mark.parametrize("late", [False, True])
async def test_a_refused_message_goes_out_the_usual_way(
    serve: Serve, config: Path, monkeypatch: pytest.MonkeyPatch, late: bool
):
    async def answer(talk: Talk) -> None:
        await talk.say("response.output_item.added", item={"type": "reasoning"})
        await talk.heard()
        if late:
            await talk.accept()
        else:
            await talk.say("response.steer.failed", steer={}, error={"code": "x"})
        await talk.write("done")
        await talk.end()
        if late:
            await talk.say("response.steer.failed", steer={"id": "s"}, error={"code": "x"})

    async with talking(serve, config, monkeypatch) as (service, agent, _):
        service.script = [answer]
        chat = agent.chat
        await steered(
            agent, "do it", "also", lambda: bool(chat.live and chat.live.phase == "thinking")
        )
        assert service.asked[-1]["input"] == [{"role": "user", "content": "also"}]
        assert [turn.answer for turn in chat.turns] == ["done", "ok"]
        assert len(service.connections) == 1


async def test_stopping_hangs_up_and_gives_the_message_back(
    serve: Serve, config: Path, monkeypatch: pytest.MonkeyPatch
):
    async def think(talk: Talk) -> None:
        await talk.say("response.output_item.added", item={"type": "reasoning"})
        await talk.heard()
        await talk.accept()
        await talk.socket.wait_closed()

    async with talking(serve, config, monkeypatch) as (service, agent, _):
        service.script = [think]
        task = asyncio.create_task(agent.run(Prompt(prompt="do it")))
        await until(lambda: bool(agent.chat.live and agent.chat.live.phase == Phase.THINKING))
        agent.queue(Queued(Prompt(prompt="wait")))
        await until(lambda: agent.queued[0].delivered)
        task.cancel()
        assert agent.stop() == [Prompt(prompt="wait")]
        async with asyncio.timeout(5):
            await service.connections[0].wait_closed()
            with pytest.raises(asyncio.CancelledError):
                await task
        await agent.run(Prompt(prompt="new"))
        assert "previous_response_id" not in service.asked[-1] and len(service.connections) == 2
