"""What the tests share. None of them needs a network, a model or an account."""

import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx
import pytest

from ferrite.auth import ANTHROPIC, CHATGPT, Auth
from ferrite.backends import KEYED, Backends, anthropic, keyed, responses
from ferrite.models import Effort, Json, Model, Provider


@pytest.fixture(autouse=True)
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keeps the user's own files out of it."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    for client in KEYED:
        monkeypatch.delenv(client.service.variable, raising=False)
    return tmp_path / "config" / "ferrite"


def make_model(
    id: str = "m",
    *,
    provider: Provider = Provider.SERVER,
    context_len: int | None = 32_768,
    efforts: tuple[Effort, ...] = (Effort.OFF, Effort.HIGH),
) -> Model:
    return Model(provider, id, id, context_len, efforts)


def events(*events: Json) -> str:
    """A streamed reply."""
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


def text(answer: str) -> Json:
    return {"type": "content_block_delta", "delta": {"type": "text_delta", "text": answer}}


def thinking(thoughts: str) -> Json:
    delta = {"type": "thinking_delta", "thinking": thoughts}
    return {"type": "content_block_delta", "delta": delta}


def call(id: str, name: str, arguments: Json) -> tuple[Json, Json, Json]:
    delta = {"type": "input_json_delta", "partial_json": json.dumps(arguments)}
    return (
        {
            "type": "content_block_start",
            "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}},
        },
        {"type": "content_block_delta", "delta": delta},
        {"type": "content_block_stop"},
    )


def usage(input_tokens: int, output_tokens: int = 0) -> tuple[Json, Json]:
    return (
        {"type": "message_start", "message": {"usage": {"input_tokens": input_tokens}}},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": output_tokens},
        },
    )


STOP: Json = {"type": "message_stop"}


def offered(body: Json) -> list[str]:
    """The names of the tools in a request, in any format."""
    tools = (tool.get("function", tool) for tool in body.get("tools", ()))
    return [tool["name"].removeprefix("mcp__") for tool in tools]


def said(body: Json, answer: str) -> str:
    """A whole reply, in the format of the request."""
    if "input" in body:
        return events(
            {"type": "response.output_text.delta", "delta": answer},
            {"type": "response.completed", "response": {}},
        )
    if "stream_options" in body:
        choice = {"delta": {"content": answer}, "finish_reason": "stop"}
        return events({"choices": [choice]}) + "data: [DONE]\n\n"
    return events(text(answer), STOP)


TOO_LONG = "This model's maximum context length is 32768 tokens on this server."

type Serve = Callable[[Callable[[Json], httpx.Response | str]], Backends]


@pytest.fixture
async def serve(config: Path) -> AsyncIterator[Serve]:
    """Makes backends whose model server answers with what a function makes of
    each request's body."""
    clients: list[httpx.AsyncClient] = []

    def serve(answer: Callable[[Json], httpx.Response | str]) -> Backends:
        def handle(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200, json={"data": [{"id": "org/m", "max_model_len": 32_768}]}
                )
            reply = answer(json.loads(request.content))
            return httpx.Response(200, text=reply) if isinstance(reply, str) else reply

        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        clients.append(client)
        auth = Auth(client, CHATGPT, config / "chatgpt.json")
        return Backends(
            server=anthropic.Client(client, "http://server/"),
            chatgpt=responses.Client(client, "http://openai", auth),
            claude=anthropic.Subscription(
                client, Auth(client, ANTHROPIC, config / "anthropic.json")
            ),
            keyed=keyed(client),
        )

    yield serve
    for client in clients:
        await client.aclose()
