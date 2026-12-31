"""How much time and memory ferrite takes for itself, without a network, a model or a window.

    uv run python scripts/bench.py                     # all of it, about a minute
    uv run python scripts/bench.py --save before.json  # and keep the numbers
    uv run python scripts/bench.py --against before.json
    uv run python scripts/bench.py --only tern         # what has this in its name
    uv run python scripts/bench.py --only "step" --profile

The long chat is made up, but has the shape of a few days of real work.
"""

import argparse
import asyncio
import base64
import cProfile
import gc
import json
import os
import pstats
import random
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from statistics import median
from typing import Any

HOME = Path(tempfile.mkdtemp(prefix="ferrite-bench-"))
os.environ["XDG_CONFIG_HOME"] = str(HOME)

import httpx  # noqa: E402
from tern_sdk import Key, Session  # noqa: E402

from ferrite import sessions  # noqa: E402
from ferrite.agent import Agent  # noqa: E402
from ferrite.app import App, Start  # noqa: E402
from ferrite.attachments import Attachment  # noqa: E402
from ferrite.auth import ANTHROPIC, CHATGPT, Auth  # noqa: E402
from ferrite.backends import Backends, anthropic, keyed, responses  # noqa: E402
from ferrite.chat import RESULTS, Chat, Prompt  # noqa: E402
from ferrite.models import (  # noqa: E402
    Answer,
    Call,
    CallMade,
    Done,
    Effort,
    Model,
    Output,
    Provider,
    Thinking,
)
from ferrite.preferences import Settings  # noqa: E402
from ferrite.tern import Window  # noqa: E402
from ferrite.tui import Tui  # noqa: E402

TURNS = 2_000
MODEL = Model(Provider.SERVER, "m", "m", 1_000_000, (Effort.OFF, Effort.HIGH))
WORDS = [
    "the",
    "cart",
    "total",
    "rounds",
    "each",
    "price",
    "before",
    "it",
    "adds",
    "them",
    "up",
    "so",
    "a",
    "test",
    "fails",
    "now",
]


# A long chat


def prose(rng: random.Random, words: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(words))


def reply(rng: random.Random) -> str:
    rows = "".join(f"| step {i} | {rng.randint(1, 90)} |\n" for i in range(5))
    code = "".join(f"    total += round(price_{i}, 2)\n" for i in range(8))
    return (
        f"**Fixed.** {prose(rng, 60)}\n\n- `cart.py`: {prose(rng, 12)}\n- {prose(rng, 12)}\n\n"
        f"```python\ndef total():\n{code}```\n\n| Step | ms |\n|---|---:|\n{rows}\n{prose(rng, 40)}"
    )


def long_chat(turns: int = TURNS) -> Chat:
    rng = random.Random(4)
    chat = Chat(model=MODEL)
    picture = base64.b64encode(rng.randbytes(90_000)).decode()
    for index in range(turns):
        first, last = index % 8 == 0, index % 8 == 7
        chat.ask(Prompt(prompt=prose(rng, 40)) if first else RESULTS)
        chat.receive(Thinking(prose(rng, 50)))
        if last:
            chat.receive(Answer(reply(rng)))
            chat.receive(Done(200_000, 400))
            continue
        kind = rng.choice(["read", "read", "bash", "edit"])
        arguments = (
            {"command": f"pytest -k {index}"} if kind == "bash" else {"path": f"f{index}.py"}
        )
        chat.receive(CallMade(Call(id=f"c{index}", name=kind, arguments=json.dumps(arguments))))
        chat.receive(Done(200_000, 100))
        lines = [f"{i}: {prose(rng, 10)}" for i in range(rng.randint(20, 300))]
        files: tuple[Attachment, ...] = ()
        if index % 100 == 3:
            path = Path(f"shot{index}.png")
            files = (
                Attachment(
                    path=path, size=9, modified=0, mime="image/png", detail="", images=(picture,)
                ),
            )
        diff = "@@ -1,2 +1,2 @@\n-    old\n+    new\n     same\n" if kind == "edit" else ""
        output = Output(
            text="\n".join(lines), summary="", failed=False, took=0.2, files=files, diff=diff
        )
        chat.called(0, output)
    if turns > 1_000:
        # Nearly a million tokens are left.
        chat.compacted("## Task\n" + prose(rng, 900), turns - 300)
    chat.used = 200_000
    return chat


# Stand-ins for what is around ferrite


class Out:
    """Takes what would go to Tern."""

    size = 0

    def write(self, data: bytes) -> None:
        self.size += len(data)


class In:
    def read(self, timeout: float | None) -> bytes | None:
        return None


def events(*items: dict[str, Any]) -> str:
    return "".join(f"data: {json.dumps(item)}\n\n" for item in items)


def backends(answer: Callable[[httpx.Request], str] = lambda _: "") -> Backends:
    http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, text=answer(request)))
    )
    return Backends(
        server=anthropic.Client(http, "http://server"),
        chatgpt=responses.Client(http, "http://openai", Auth(http, CHATGPT, HOME / "a")),
        claude=anthropic.Subscription(http, Auth(http, ANTHROPIC, HOME / "b")),
        keyed=keyed(http),
    )


def make_app(chat: Chat) -> App:
    listed = json.dumps({"data": [{"id": MODEL.id, "max_model_len": MODEL.context_len}]})
    return App(backends(lambda _: listed), chat, Settings(suggest=False))


class Tern:
    """The Tern window, connected to nothing."""

    def __init__(self, chat: Chat) -> None:
        self.out = Out()
        session = Session(In(), self.out, None, paste=False, kitty=False)
        self.app = make_app(chat)
        self.window = Window(self.app, session)
        self.app.view = self.window
        self.surface = self.window._surface

    def draw(self) -> None:
        self.window._frames.full = True
        self.window._draw()
        # Tern has seen it.
        self.surface._acked = self.surface._seq


@asynccontextmanager
async def text_window(chat: Chat) -> AsyncIterator[Tui]:
    tui = Tui(make_app(chat), Start.NEW)
    async with tui.run_test(size=(120, 45)) as user:
        await user.pause()
        yield tui


# What is measured


class Bench:
    def __init__(self, only: str, profile: bool) -> None:
        self.only = only
        self.profile = profile
        self.found: dict[str, tuple[float, str]] = {}

    def wants(self, name: str) -> bool:
        """`name` can also be the beginning that a group has in common."""
        return self.only.lower() in name.lower() or name.lower() in self.only.lower()

    def note(self, name: str, value: float, unit: str) -> None:
        self.found[name] = value, unit
        print(f"{name:<44}{value:>10,.2f} {unit}", flush=True)

    async def time(
        self,
        name: str,
        work: Callable[[], Any],
        times: int = 5,
        clock: Callable[[], float] = time.perf_counter,
        share: int = 1,
    ) -> None:
        """The median, in milliseconds, for one of the `share` things `work` does."""
        if not self.wants(name):
            return
        took: list[float] = []
        profiler = cProfile.Profile() if self.profile else None
        for _ in range(times):
            gc.collect()
            began = clock()
            if profiler:
                profiler.enable()
            made = work()
            if isinstance(made, Awaitable):
                await made
            if profiler:
                profiler.disable()
            took.append((clock() - began) * 1000)
        self.note(name, median(took) / share, "ms")
        if profiler:
            pstats.Stats(profiler).sort_stats("cumulative").print_stats(28)


def run_python(code: str) -> None:
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


async def startup(bench: Bench) -> None:
    await bench.time("start: Python alone", lambda: run_python("pass"), 9)
    await bench.time(
        "start: load for Tern", lambda: run_python("import ferrite.cli, ferrite.tern"), 9
    )
    await bench.time(
        "start: load for text", lambda: run_python("import ferrite.cli, ferrite.tui"), 9
    )


async def files(bench: Bench, chat: Chat) -> None:
    session = sessions.Session()
    session.save(chat)
    session.close()
    path = session.path
    assert path

    def load() -> None:
        sessions.load(path).session.close()

    if bench.wants("chat: size on disk"):
        bench.note("chat: size on disk", path.stat().st_size / 1e6, "MB")
    await bench.time("chat: load", load)
    small = long_chat(40)
    for _ in range(100):
        each = sessions.Session()
        each.save(small)
        each.close()
    await bench.time("chat: list it and 100 others", sessions.summaries)


async def tern(bench: Bench, chat: Chat) -> None:
    if not bench.wants("tern:"):
        return
    await bench.time("tern: open the long chat", lambda: Tern(chat).draw(), 3)
    window = Tern(chat)
    window.draw()
    if bench.wants("tern: sent to open it"):
        bench.note("tern: sent to open it", window.out.size / 1e6, "MB")

    def key() -> None:
        window.window._key(Key("x", text="x"))
        window.draw()

    await bench.time("tern: a key typed", key, 40)
    await bench.time("tern: a frame with nothing new", window.draw, 40)
    await stream(bench, "tern", chat, window.draw)


async def stream(
    bench: Bench,
    name: str,
    chat: Chat,
    draw: Callable[[], Any],
    clock: Callable[[], float] = time.perf_counter,
) -> None:
    """A reply that is long already, and grows by a few words."""
    rng = random.Random(1)
    for size, parts in (("short", 1), ("long", 12)):
        chat.ask(Prompt(prompt="go"))
        chat.receive(Answer("\n\n".join(reply(rng) for _ in range(parts)) + "\n\n"))
        made = draw()
        if isinstance(made, Awaitable):
            await made

        def more() -> Any:
            chat.receive(Answer(prose(rng, 4) + " "))
            return draw()

        await bench.time(f"{name}: more of a {size} reply", more, 40, clock)
        chat.stop()
        chat.turns.pop()


async def text(bench: Bench, chat: Chat) -> None:
    if not bench.wants("text:"):
        return

    # Textual waits a little here and there, which is not work.
    clock = time.process_time

    async def opened() -> None:
        async with text_window(chat):
            pass

    await bench.time("text: open the long chat", opened, 3, clock)
    async with text_window(chat) as tui:

        async def draw() -> None:
            tui.changed()
            # Until it is laid out and painted.
            await asyncio.sleep(0.06)

        def key() -> Awaitable[None]:
            tui._composer.insert("x")
            return draw()

        await bench.time("text: a key typed", key, 20, clock)
        await bench.time("text: a frame with nothing new", draw, 20, clock)
        await stream(bench, "text", chat, draw, clock)

        title = "text: load while a long reply streams"
        if bench.wants(title):
            # At more than that, typing and scrolling lag behind.
            rng = random.Random(1)
            chat.ask(Prompt(prompt="go"))
            chat.receive(Answer("\n\n".join(reply(rng) for _ in range(12)) + "\n\n"))
            await draw()
            began, used = time.perf_counter(), time.process_time()
            while time.perf_counter() - began < 4:
                chat.receive(Answer(prose(rng, 4) + " "))
                tui.changed(transcript_only=True)
                await asyncio.sleep(1 / 60)
            share = (time.process_time() - used) / (time.perf_counter() - began)
            bench.note(title, share * 100, "%")
            chat.stop()
            chat.turns.pop()


async def steps(bench: Bench, chat: Chat) -> None:
    """All that happens between a reply and the next request: running a quick
    tool, saving, drawing and writing the request."""
    count = 30
    read = {"type": "tool_use", "id": "x", "name": "read", "input": {}}
    target = json.dumps({"path": str(HOME / "small.txt")})
    (HOME / "small.txt").write_text("one line\n")
    call = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 200_000}}},
        {"type": "content_block_start", "content_block": read},
        {
            "type": "content_block_delta",
            "delta": {"type": "input_json_delta", "partial_json": target},
        },
        {"type": "content_block_stop"},
        {"type": "message_stop"},
    ]
    done = [
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "message_stop"},
    ]

    async def run(title: str, history: Chat) -> None:
        asked = 0

        def answer(request: httpx.Request) -> str:
            nonlocal asked
            asked += 1
            return events(*(call if asked % count else done))

        def show(_: object) -> None:
            session.save(history)
            window.draw()

        turns, used = len(history.turns), history.used
        window = Tern(history)
        window.draw()
        session = window.app.session
        session.save(history)
        agent = Agent(backends(answer), history, on_event=show)
        await bench.time(title, lambda: agent.run(Prompt(prompt="go")), 1, share=count)
        agent.end()
        session.close()
        del history.turns[turns:]
        history.used = used

    await run("step: one in a new chat", Chat(model=MODEL))
    await run("step: one in the long chat", chat)


MEMORY = """
import gc, os, resource, subprocess, sys
sys.path.insert(0, {scripts!r})
import bench
from ferrite import sessions
def used():
    gc.collect()
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) / 1024
if {path!r}:
    loaded = sessions.load(bench.Path({path!r}))
    chat = bench.Chat(model=bench.MODEL, turns=loaded.turns, compactions=loaded.compactions)
else:
    chat = bench.Chat(model=bench.MODEL)
window = bench.Tern(chat)
window.draw()
print(used())
"""


def memory(bench: Bench, chat: Chat) -> None:
    session = sessions.Session()
    session.save(chat)
    session.close()
    for name, path in (("a new chat", ""), ("the long chat", str(session.path))):
        title = f"memory: Tern with {name}"
        if bench.wants(title):
            code = MEMORY.format(scripts=str(Path(__file__).parent), path=path)
            made = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
            bench.note(title, float(made.stdout), "MB")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Measures ferrite itself.")
    parser.add_argument("--only", default="", help="just what has this in its name")
    parser.add_argument("--profile", action="store_true", help="and say where the time goes")
    parser.add_argument("--save", type=Path, help="keep the numbers in this file")
    parser.add_argument("--against", type=Path, help="compare with a file from --save")
    options = parser.parse_args()
    bench = Bench(options.only, options.profile)
    chat = long_chat()
    await startup(bench)
    await files(bench, chat)
    await tern(bench, chat)
    await text(bench, chat)
    await steps(bench, chat)
    memory(bench, chat)
    if options.save:
        options.save.write_text(json.dumps(bench.found, indent=1))
    if options.against:
        print(f"\n{'':<44}{'before':>10}{'now':>10}")
        for name, (value, unit) in json.loads(options.against.read_text()).items():
            if name in bench.found:
                now = bench.found[name][0]
                print(f"{name:<44}{value:>10,.2f}{now:>10,.2f} {unit:<3}{value / now:>7.1f}x")


if __name__ == "__main__":
    asyncio.run(main())
