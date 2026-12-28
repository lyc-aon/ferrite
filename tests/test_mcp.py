"""Tool discovery, permissions and actual MCP client transports."""

import asyncio
import json
import os
import shlex
import sys
from pathlib import Path

import httpx
import pytest
from conftest import STOP, Serve, call, events, make_model, text
from test_tui import answer, running, until, write

from ferrite import store, tools
from ferrite.agent import Agent
from ferrite.chat import Chat, Prompt
from ferrite.errors import FerriteError
from ferrite.mcp_client import Config, Hub, Server
from ferrite.models import Call, Json, Provider
from ferrite.preferences import Settings
from ferrite.tui.dialogs import PreferencesDialog

_FIXTURE = str(Path(__file__).with_name("mcp_fixture.py").resolve())


def stdio(*tools: str) -> Server:
    return Server(command=sys.executable, args=[_FIXTURE], enabled=True, tools=list(tools))


def configure(**servers: Server) -> None:
    store.write(store.path("mcp.json"), Config(mcpServers=servers))


def invoke(name: str, arguments: str = "{}") -> Call:
    return Call(id="x", name=name, arguments=arguments)


async def test_stdio_agent_round_trip_and_permissions(
    serve: Serve, monkeypatch: pytest.MonkeyPatch
):
    server = stdio("echo", "fail")
    monkeypatch.setenv("TEST_PREFIX", "got")
    server.env = {"PREFIX": "TEST_PREFIX"}
    configure(local=server, broken=Server(command="/no/such/ferrite-server", enabled=True))
    requests: list[Json] = []

    def reply(body: Json) -> str:
        requests.append(body)
        if len(requests) == 1:
            return events(
                *call("a", "ext_local__echo", {"message": "green"}),
                *call("b", "ext_local__slow", {}),
                *call("c", "ext_local__fail", {}),
                STOP,
            )
        return events(text("done"), STOP)

    chat = Chat(model=make_model())
    agent = Agent(serve(reply), chat)
    try:
        await agent.run(Prompt(prompt="test"))
        names = [t["name"] for t in requests[0]["tools"] if t["name"].startswith("ext_")]
        assert names == ["ext_local__echo", "ext_local__fail"]
        assert "not found" in agent.mcp.connections["broken"].status
        good, denied, failed = chat.turns[0].calls
        assert good.result == "got: green"
        assert denied.output and denied.output.failed and "approved" in denied.result
        assert failed.output and failed.output.failed and "intentional" in failed.result
        assert "got: green" in json.dumps(requests[1])
        agent.mcp.change("local", "echo")
        with pytest.raises(FerriteError, match="approved"):
            await agent.mcp.call(good)
        assert store.read(store.path("mcp.json"), Config).mcpServers["local"].tools == ["fail"]
    finally:
        await agent.mcp.finish()


def test_safe_configuration_and_changes_in_another_window():
    first = Hub(lambda: None)
    second = Hub(lambda: None)
    first.configure("add demo https://example.org/mcp")
    with pytest.raises(FerriteError, match="changed elsewhere"):
        second.configure("add local /not/run")
    second.reload()
    assert second.servers == first.servers
    for address in ("https://abc:private@example.org", "http://localhost.example.org/mcp"):
        with pytest.raises(FerriteError) as error:
            second.configure(f"add invalid {address}")
        assert address not in str(error.value)
    second.configure("add local http://127.0.0.1:8000/mcp")
    second.configure("auth local TEST_ENV")
    second.configure("auth local -")
    assert second.servers["local"].tokenEnv is None
    assert not second.servers["local"].enabled
    assert not second.servers["local"].tools


async def test_no_launch_without_full_access_or_explicit_enable(serve: Serve):
    configure(test=stdio("echo"))
    chat = Chat(model=make_model(), settings=Settings(access="Read only"))
    agent = Agent(serve(answer), chat)
    await agent.run(Prompt(prompt="nothing"))
    assert not agent.mcp.connections
    agent.mcp.change("test")
    assert not await agent.mcp.discover() and not agent.mcp.connections
    agent.mcp.configure("remove test")
    assert not agent.mcp.servers
    with pytest.raises(FerriteError):
        agent.mcp.configure("add remote http://example.org/mcp")
    agent.mcp.configure("add remote https://example.org/mcp")
    agent.mcp.configure("auth remote FERRITE_MISSING_TOKEN_TEST")
    agent.mcp.change("remote")
    try:
        assert not await agent.mcp.discover()
        assert "FERRITE_MISSING_TOKEN_TEST" in agent.mcp.connections["remote"].status
    finally:
        await agent.mcp.finish()


async def test_streamable_http_with_bearer_and_pagination(monkeypatch: pytest.MonkeyPatch):
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        data = json.loads(request.content)
        match data["method"]:
            case "initialize":
                result: Json = {
                    "protocolVersion": data["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fixture", "version": "1"},
                }
            case "notifications/initialized":
                return httpx.Response(202)
            case "tools/list":
                if not data.get("params", {}).get("cursor"):
                    result = {"tools": [], "nextCursor": "page2"}
                else:
                    result = {"tools": [{"name": "check", "inputSchema": {"type": "object"}}]}
            case "tools/call":
                result = {"content": [], "structuredContent": {"works": True}}
            case _:
                raise AssertionError(data)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": data["id"], "result": result})

    monkeypatch.setenv("TEST_TOKEN", "private-value")
    server = Server(
        url="https://fixture.invalid/mcp", tokenEnv="TEST_TOKEN", enabled=True, tools=["check"]
    )
    configure(remote=server)

    def client(headers: dict[str, str]) -> httpx.AsyncClient:
        return httpx.AsyncClient(headers=headers, transport=httpx.MockTransport(respond))

    monkeypatch.setattr("ferrite.mcp_client.client", client)
    hub = Hub(lambda: None)
    try:
        [tool] = await hub.discover()
        result = await tools.external(hub, invoke(tool.name), 2000)
        assert not result.failed and json.loads(result.text) == {"works": True}
        assert len(requests) == 5
        assert all(r.headers.get("authorization") == "Bearer private-value" for r in requests)
        assert "private-value" not in store.path("mcp.json").read_text()
    finally:
        await hub.finish()


async def test_mcp_in_settings(serve: Serve):
    async with running(serve(answer)) as (user, app, tui):
        command = shlex.join([sys.executable, _FIXTURE])
        await write(user, tui, f"/mcp add demo {command}")
        await until(user, lambda: isinstance(tui.screen, PreferencesDialog))
        hub = app.agent.mcp
        assert not hub.connections
        await user.press("enter")
        await until(user, lambda: bool(hub.connections["demo"].tools))
        await user.pause()
        assert not await hub.discover()
        await user.press("down", "enter", "escape")
        [tool] = await hub.discover()
        assert tool.name == "ext_demo__echo"
        for provider in Provider:
            chat = Chat(model=make_model(provider=provider))
            body = chat.ask(Prompt(prompt="hi"), extra=(tool,)).body
            assert body["tools"][-1]["name"].removeprefix("mcp__") == tool.name
        await write(user, tui, "/mcp remove demo")
        assert not hub.connections
        await hub.finish()


async def test_picture_and_truncation():
    configure(local=stdio("picture", "echo"))
    hub = Hub(lambda: None)
    try:
        await hub.discover()
        result = await tools.external(hub, invoke("ext_local__picture"), 2000)
        assert not result.failed and "40×20" in result.text
        [picture] = result.files
        assert picture.images[0].startswith("/9j/")  # JPEG like Ferrite's other pictures
        large = invoke("ext_local__echo", json.dumps({"message": "🍑" * 1000}))
        reply = await tools.external(hub, large, 2000)
        assert len(reply.text.encode()) <= 2000 and reply.text.endswith("[truncated]")
    finally:
        await hub.finish()


async def test_timeout_disconnects_until_reload(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("TEST_STARTED", str(tmp_path / "started"))
    server = stdio("slow")
    server.env = {"STARTED": "TEST_STARTED"}
    configure(local=server)
    monkeypatch.setattr("ferrite.mcp_client._CALL_TIMEOUT", 0.1)
    hub = Hub(lambda: None)
    try:
        [tool] = await hub.discover()
        with pytest.raises(FerriteError, match="timed out"):
            await hub.call(invoke(tool.name))
        assert not await hub.discover()
        hub.reload()
        assert await hub.discover() == (tool,)
    finally:
        await hub.finish()


async def test_cancel_running_mcp_call_stops_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    started = tmp_path / "started"
    monkeypatch.setenv("TEST_STARTED", str(started))
    server = stdio("slow")
    server.env = {"STARTED": "TEST_STARTED"}
    configure(test=server)
    hub = Hub(lambda: None)
    try:
        [tool] = await hub.discover()
        task = asyncio.create_task(hub.call(invoke(tool.name)))
        async with asyncio.timeout(5):
            for _ in range(200):
                if started.exists():
                    break
                await asyncio.sleep(0.02)
        pid = int(started.read_text())
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        await hub.finish()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
