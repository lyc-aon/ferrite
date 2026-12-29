"""Drive the Python tool against a small Tern script server, never a user's window."""

import asyncio
import base64
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from PIL import Image
from test_python import run

from ferrite.chat import Chat
from ferrite.models import Json
from ferrite.preferences import Settings
from ferrite.python import Python


@pytest.fixture
def closed() -> asyncio.Queue[int]:
    return asyncio.Queue()


@pytest.fixture
async def tern(monkeypatch: pytest.MonkeyPatch, closed: asyncio.Queue[int]):
    ops: list[Json] = []
    png = io.BytesIO()
    Image.new("RGB", (16, 8), "blue").save(png, format="PNG")

    def answer(request: Json) -> Json:
        ops.append(request)
        match request["op"]:
            case "open":
                return {"block": len(ops)}
            case "close":
                closed.put_nowait(request["block"])
                return {}
            case "state":
                return {"loading": ops[-2]["op"] == "open"}
            case "snapshot":
                if request.get("format") == "text":
                    return {"title": "Plan", "url": "about:blank", "text": "City [e3]", "more": 2}
                fields = [
                    {"name": name, "ref": f"e{i}"} for i, name in enumerate(("A", "A", "Save"))
                ]
                return {"tree": {"children": fields}}
            case "capture":
                return {"data": base64.b64encode(png.getvalue()).decode()}
            case "eval":
                return {"value": [1, "two"]}
            case _:
                return {}

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        async def receive() -> Json:
            size = int.from_bytes(await reader.readexactly(4), "little")
            return json.loads(await reader.readexactly(size))

        def send(reply: Json) -> None:
            data = json.dumps(reply).encode()
            writer.write(len(data).to_bytes(4, "little") + data)

        assert await receive() == {"hello": {}}
        send({"welcome": {"ops": ["browser"]}})
        request = await receive()
        send({"id": request["id"], "browser": {"ok": answer(request["browser"])}})
        writer.close()
        await writer.wait_closed()

    # Short enough for a Unix socket even on macOS.
    with TemporaryDirectory(dir="/tmp") as folder:
        path = Path(folder) / "tern"
        monkeypatch.setenv("TERN_PANE_SOCKET", str(path))
        monkeypatch.setenv("TERN_PANE", "42")
        monkeypatch.setenv("VIRTUAL_ENV", sys.prefix)
        async with await asyncio.start_unix_server(serve, path):
            yield ops


async def test_tern_page_lives_across_calls(tern: list[Json]):
    session = Python()
    try:
        opened = await run(session, "p = browser.open('https://example.org'); p.snapshot()")
        assert "City [e3]" in opened.text and "2 nodes omitted" in opened.text
        assert tern[0] == {"op": "open", "url": "https://example.org", "show": True, "owner": 42}
        assert [op["op"] for op in tern[1:]] == ["state", "state", "snapshot"]
        assert "2 matches" in (await run(session, "p.click('A')")).text
        assert not (await run(session, "p.fill('e3', 'Zürich'); p.click('Save')")).failed
        assert tern[-3] == {
            "op": "act",
            "block": 1,
            "action": "fill",
            "ref": "e3",
            "text": "Zürich",
        }
        assert tern[-1] == {"op": "act", "block": 1, "action": "click", "ref": "e2"}
        result = await run(session, "p.screenshot(); p.evaluate('() => [1, \"two\"]')")
        assert "[1, 'two']" in result.text and result.files[0].detail == "16×8"
        await run(session, "p.goto('about:blank'); p.close(); p.close()")
        assert tern[-1] == {"op": "close", "block": 1}
        assert all(op.get("block") == 1 for op in tern[1:])
        assert "Page closed" in (await run(session, "p.snapshot()")).text
    finally:
        session.stop()


async def test_reset_and_exit_close_their_tabs(tern: list[Json], closed: asyncio.Queue[int]):
    session = Python()
    try:
        for fresh in (False, True):
            assert not (await run(session, "p = browser.open(show=False)", fresh=fresh)).failed
    finally:
        session.stop()
    async with asyncio.timeout(3):
        blocks = [await closed.get(), await closed.get()]
    opened = [i for i, op in enumerate(tern, 1) if op["op"] == "open" and not op["show"]]
    assert sorted(blocks) == opened


async def test_web_switch_also_covers_existing_handles(tern: list[Json]):
    assert "browser.open" in Chat().instructions
    assert "browser.open" not in Chat(settings=Settings(web=False)).instructions
    assert "browser.open" not in Chat(settings=Settings(access="Read only")).instructions
    session = Python()
    try:
        await run(session, "p = browser.open()")
        count = len(tern)
        for code in ("browser.open()", "p.snapshot()"):
            result = await session.run(
                code, seconds=3, room=2000, fresh=False, on_output=print, web=False
            )
            assert "disabled by /settings" in result.text
        assert len(tern) == count
        assert not (await run(session, "p.snapshot(); p.close()")).failed
    finally:
        session.stop()
