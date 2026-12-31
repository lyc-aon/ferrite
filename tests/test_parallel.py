"""Parallel read batches, their boundaries and the order seen by the model."""

import asyncio
import json
import threading
from pathlib import Path

import httpx
import pytest
from conftest import STOP, Serve, call, events, make_model, text

from ferrite import tools, web
from ferrite.agent import Agent
from ferrite.chat import Chat, Phase, Prompt
from ferrite.errors import FerriteError
from ferrite.jobs import Jobs, News
from ferrite.models import Call, Json, Output
from ferrite.python import Python


def tool(name: str, **args: str | int) -> Call:
    return Call(id=name, name=name, arguments=json.dumps(args))


async def collect(calls: list[Call]) -> dict[int, Output]:
    running = tools.run(calls, tools.Work(jobs=Jobs(), python=Python()), lambda index, text: None)
    return {index: output async for index, output in running}


async def test_local_reads_overlap_but_never_cross_a_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    file = tmp_path / "value"
    file.write_text("before")
    path = str(file)
    barrier = threading.Barrier(2, timeout=5)
    original = tools.read

    def read(args: tools.Read, room: int) -> Output:
        barrier.wait()  # Each pair of reads must run at the same time.
        return original(args, room)

    monkeypatch.setattr(tools, "read", read)
    pair = [tool("read", path=path), tool("read", path=str(tmp_path))]
    results = await collect([*pair, tool("write", path=path, content="after"), *pair])
    assert results[0].text == "1: before\n" and "6 bytes" in results[1].text
    assert not results[2].failed
    assert results[3].text == "1: after\n" and "5 bytes" in results[4].text


async def test_a_page_and_its_continuation_use_one_snapshot(monkeypatch: pytest.MonkeyPatch):
    fetched = 0

    async def answer(request: httpx.Request) -> httpx.Response:
        nonlocal fetched
        fetched += 1
        version = fetched
        await asyncio.sleep(0)  # Let the continuation start while we're fetching.
        return httpx.Response(200, text=f"start {version}\nend {version}\n")

    def client() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(answer))

    monkeypatch.setattr(web, "client", client)
    url = "https://example.org/snapshot"
    results = await collect([tool("read", path=url, limit=1), tool("read", path=url, offset=2)])
    assert fetched == 1
    assert "start 1" in results[0].text and "end 1" in results[1].text


async def test_limit_and_refill_without_waiting_for_the_slowest(monkeypatch: pytest.MonkeyPatch):
    started: list[str] = []
    gates = [asyncio.Event() for _ in range(7)]
    full, refilled = asyncio.Event(), asyncio.Event()

    async def search(query: str) -> str:
        started.append(query)
        if len(started) == 4:
            full.set()
        if len(started) == 5:
            refilled.set()
        await gates[int(query)].wait()
        if query == "1":
            raise FerriteError("unavailable")
        return query

    monkeypatch.setattr(web, "search", search)
    calls = [tool("search", query=str(i)) for i in range(7)]
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        batch = group.create_task(collect(calls))
        await full.wait()
        assert started == ["0", "1", "2", "3"]
        gates[1].set()
        await refilled.wait()
        assert started[-1] == "4"
        for gate in gates:
            gate.set()
    results = batch.result()
    assert len(results) == 7 and results[1].failed and "unavailable" in results[1].text
    assert all(results[i].text == str(i) for i in range(7) if i != 1)


async def test_show_results_as_ready_but_send_in_call_order(
    serve: Serve, monkeypatch: pytest.MonkeyPatch
):
    chat = Chat(model=make_model())
    release, quick = asyncio.Event(), asyncio.Event()
    requests: list[Json] = []

    async def page(url: str, *, again: bool) -> str:
        await release.wait()
        return "slow page"

    async def search(query: str) -> str:
        return "fast search"

    def answer(body: Json) -> str:
        requests.append(body)
        if len(requests) == 1:
            read = call("a", "read", {"path": "https://example.org"})
            find = call("b", "search", {"query": "query"})
            return events(*read, *find, STOP)
        return events(text("done"), STOP)

    def changed(_: object) -> None:
        if chat.pending_calls and chat.pending_calls[1].output:
            quick.set()

    monkeypatch.setattr(web, "page", page)
    monkeypatch.setattr(web, "search", search)
    agent = Agent(serve(answer), chat, on_event=changed)
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        group.create_task(agent.run(Prompt(prompt="go")))
        await quick.wait()
        assert not chat.pending_calls[0].output and len(requests) == 1
        # A job finishes after the last call by index, but before the slow read.
        monkeypatch.setattr(agent.jobs, "news", lambda: News("built", "build finished"))
        release.set()
    blocks = requests[1]["messages"][-1]["content"]
    assert [block["tool_use_id"] for block in blocks] == ["a", "b"]
    assert "slow page" in blocks[0]["content"] and "build finished" in blocks[0]["content"]
    assert blocks[1]["content"] == "fast search"
    assert all(turn.phase == Phase.DONE for turn in chat.turns)


async def test_stop_cancels_reads_and_skips_later_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    started: list[str] = []
    stopped: set[str] = set()
    full = asyncio.Event()

    async def search(query: str) -> str:
        started.append(query)
        if len(started) == 4:
            full.set()
        try:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")
        finally:
            stopped.add(query)

    monkeypatch.setattr(web, "search", search)
    path = tmp_path / "not written"
    calls = [tool("search", query=str(i)) for i in range(6)]
    calls.append(tool("write", path=str(path), content="oops"))
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        task = group.create_task(collect(calls))
        await full.wait()
        task.cancel()
    assert task.cancelled() and not path.exists()
    assert stopped == set(started) == {"0", "1", "2", "3"}
