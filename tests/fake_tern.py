"""A stand-in for Tern: it speaks the real protocol with the real SDK, but draws nothing.

It keeps the document that ferrite describes, and refuses what makes no sense, such as a
change to a part that is not there. The other way go key presses, as a terminal sends
them, and clicks. So a test can do what a user does, and see what the user would see.
"""

import asyncio
import json
import os
from collections import deque
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import pytest
from tern_sdk import Session, wire

from ferrite.app import App, Start
from ferrite.models import Json
from ferrite.tern import Window

_KEYS = {
    "enter": "\r",
    "escape": "\x1b",
    "tab": "\t",
    "shift+tab": "\x1b[Z",
    "backspace": "\x7f",
    "up": "\x1b[A",
    "down": "\x1b[B",
    "right": "\x1b[C",
    "left": "\x1b[D",
    "pageup": "\x1b[5~",
    "pagedown": "\x1b[6~",
    "delete": "\x1b[3~",
    "home": "\x1b[H",
    "end": "\x1b[F",
    "alt+up": "\x1b[1;3A",
    "shift+enter": "\x1b[13;2u",
    "ctrl+enter": "\x1b[13;5u",
}


@dataclass
class Part:
    """A node of the document."""

    id: str
    kind: str
    props: Json
    parts: list["Part"] = field(default_factory=list["Part"])

    @classmethod
    def read(cls, node: Json) -> "Part":
        return cls(
            node["id"], node["k"], node.get("p", {}), [cls.read(c) for c in node.get("c", ())]
        )

    def all(self) -> list["Part"]:
        return [self, *(part for child in self.parts for part in child.all())]

    @property
    def text(self) -> str:
        """All the words in it."""
        return "\n".join(word for part in self.all() for word in _words(part.props))


_SHOWN = frozenset(
    [
        "text",
        "spans",
        "t",
        "head",
        "title",
        "subtitle",
        "label",
        "detail",
        "value",
        "items",
        "facts",
        "target",
        "meta",
        "total",
        "query",
        "placeholder",
        "ghost",
        "empty",
        "confirm",
    ]
)
"""The properties with words that a user sees."""


def _words(props: Any) -> list[str]:
    match props:
        case {**named}:
            return [word for name in named if name in _SHOWN for word in _words(named[name])]
        case [*several]:
            return [word for value in several for word in _words(value)]
        case str(word):
            return [word]
        case _:
            return []


class FakeTern:
    """Both ends of the connection for a `Session`: what it reads and writes."""

    def __init__(self) -> None:
        self.regions: dict[str, Part] = {}
        self.focus: str | None = None
        self.title = ""
        self.sent = b""
        """All that ferrite wrote."""
        self._chunks = b""
        self._typed: deque[bytes] = deque()
        """Each is read on its own, as nobody types and clicks at the same instant."""
        input, self._keyboard = os.pipe()
        self.keyboard = os.fdopen(input, "rb", buffering=0)
        """What ferrite takes for its standard input. It has a byte for each of those."""

    # From ferrite

    def write(self, data: bytes) -> None:
        self.sent += data
        for piece in data.split(b"\x1b_tsp;")[1:]:
            message = wire.split(piece.partition(b"\x1b\\")[0])
            assert message
            params = dict(message.params)
            self._chunks += message.body
            if "m" in params:
                continue
            body, self._chunks = self._chunks, b""
            match message.verb:
                case "f":
                    frame = json.loads(body)
                    for op in frame["ops"]:
                        self._apply(op)
                    self._send({"ev": "ack", "s": frame["s"]}, frame["sf"])
                case _:
                    pass
        if b"\x1b]0;" in data:
            self.title = data.rpartition(b"\x1b]0;")[2].partition(b"\x07")[0].decode()

    def _apply(self, op: list[Any]) -> None:
        match op:
            case ["add", id, parent, before, node]:
                assert not self.find(id), f"{id} is there already"
                if "." not in id:
                    self.regions[id] = Part.read(node)
                    return
                parts = self.part(parent).parts
                at = parts.index(self.part(before)) if before else len(parts)
                parts.insert(at, Part.read(node))
            case ["set", id, props]:
                part = self.part(id)
                part.props = {k: v for k, v in (part.props | props).items() if v is not None}
            case ["text", id, how, text]:
                part = self.part(id)
                before = part.props.get("text", "") if how == "append" else ""
                part.props["text"] = before + text
            case ["del", id]:
                part = self.part(id)
                if id in self.regions:
                    del self.regions[id]
                else:
                    self.part(id.rpartition(".")[0]).parts.remove(part)
            case ["move", id, parent, before]:
                part, parts = self.part(id), self.part(parent).parts
                parts.remove(part)
                parts.insert(parts.index(self.part(before)) if before else len(parts), part)
            case ["focus", id]:
                self.focus = id
            case _:
                pytest.fail(f"unknown op {op[0]}")

    # What a user sees

    def find(self, id: str) -> Part | None:
        """The part whose id is or ends like this."""
        parts = (part for region in self.regions.values() for part in region.all())
        return next((x for x in parts if x.id == id or x.id.endswith(f".{id}")), None)

    def part(self, id: str) -> Part:
        found = self.find(id)
        assert found, f"there is no {id}"
        return found

    def text(self, id: str) -> str:
        """The words in a part, none if it is not there."""
        found = self.find(id)
        return found.text if found else ""

    @property
    def chat(self) -> str:
        return self.text("main")

    @property
    def dock(self) -> str:
        return self.text("dock")

    @property
    def layer(self) -> str:
        """What is open over the chat."""
        return self.text("layer")

    @property
    def field(self) -> str:
        return self.part("line.editor").props.get("text", "")

    # What a user does

    def press(self, *keys: str) -> None:
        for key in keys:
            if key.startswith("ctrl+") and len(key) == 6:
                self._type(chr(ord(key[-1]) & 31))
            else:
                self._type(_KEYS.get(key, key))

    def write_message(self, text: str) -> None:
        self.press(text, "enter")

    def paste(self, text: str) -> None:
        self._type(f"\x1b[200~{text}\x1b[201~")

    def click(self, id: str, action: str = "click") -> None:
        part = self.part(id)
        actions: Any = part.props.get("actions")
        if isinstance(actions, dict):
            action = str(actions[action])  # pyright: ignore[reportUnknownArgumentType]
        self._send({"ev": "action", "id": part.id, "act": action}, "s1")

    def event(self, kind: str, id: str, **facts: object) -> None:
        self._send({"ev": kind, "id": self.part(id).id, **facts}, "s1")

    def hang_up(self) -> None:
        os.close(self._keyboard)

    def _type(self, keys: str) -> None:
        self._typed.append(keys.encode())
        os.write(self._keyboard, b".")

    def _send(self, event: Json, surface: str) -> None:
        self._type(f"\x1b_tsp;e;{json.dumps(event | {'sf': surface})}\x1b\\")

    def read(self, timeout: float | None) -> bytes | None:
        waits = self.keyboard.read(1)  # None if not, and empty at the end.
        return self._typed.popleft() if waits else waits


@asynccontextmanager
async def tern_window(
    app: App, monkeypatch: pytest.MonkeyPatch, start: Start = Start.NEW
) -> AsyncGenerator[FakeTern]:
    """The whole window, as `ferrite` runs it."""
    tern = FakeTern()
    os.set_blocking(tern.keyboard.fileno(), False)
    monkeypatch.setattr("sys.stdin", tern.keyboard)
    ends: Any = tern
    window = Window(app, Session(ends, ends, None, paste=True, kitty=True))
    running = asyncio.create_task(window.run(start))
    try:
        await until(lambda: "dock" in tern.regions and app.chat.model is not None)
        yield tern
    finally:
        window.quit()
        await asyncio.wait_for(running, 5)
        tern.keyboard.close()


async def until(ready: Callable[[], object]) -> None:
    async with asyncio.timeout(5):
        while not ready():  # noqa: ASYNC110
            await asyncio.sleep(0.005)
