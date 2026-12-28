"""Runs shell commands for the model."""

import asyncio
import os
import signal
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager, suppress

LIVE_EVERY = 0.1
"""How often the user sees new output, in seconds."""
_LIVE_BYTES = 4_000
_GRACE = 0.3
"""How long to wait for the last output once a command has ended."""
_KILL_AFTER = 2.0

ENVIRONMENT = {
    # Nobody is there to page through output or answer questions.
    "PAGER": "cat",
    "GIT_PAGER": "cat",
    "GIT_TERMINAL_PROMPT": "0",
    "TERM": "dumb",
    "NO_COLOR": "1",
}


async def run(
    command: str, *, seconds: float, room: int, on_output: Callable[[str], object]
) -> tuple[str, str | None]:
    """Runs a command to its end. Returns its output, at most about `room`
    bytes, and how it failed if it did."""
    kept = Kept(room)
    ending = await follow(command, kept, seconds=seconds, on_output=on_output)
    text = kept.take()
    if not text and ending is None:
        text = "[no output]"
    if ending is not None:
        separator = "\n" if text and not text.endswith("\n") else ""
        text += f"{separator}[{ending}]"
    return text, ending


async def follow(
    command: str, kept: "Kept", *, seconds: float | None, on_output: Callable[[str], object]
) -> str | None:
    """Runs a command to its end, or for so many `seconds`. Its output goes into
    `kept`. Returns how it failed if it did. Cancelling this stops the command
    and everything it started."""
    async with _started(command) as (process, output):
        reading = asyncio.create_task(_read(output, kept, on_output))
        try:
            try:
                async with asyncio.timeout(seconds):
                    status = await process.wait()
            except TimeoutError:
                _stop(process.pid)
                await process.wait()
                ending = f"timed out after {seconds:g} s"
            else:
                ending = how_it_ended(status)
            # Take what is left, but do not wait for what runs on in the
            # background.
            await asyncio.wait([reading], timeout=_GRACE)
        finally:
            reading.cancel()
    return ending


@asynccontextmanager
async def _started(
    command: str,
) -> AsyncGenerator[tuple[asyncio.subprocess.Process, asyncio.StreamReader]]:
    """Starts a command, and stops it if it is still running at the end."""
    # A pipe of our own, as asyncio's would have `wait` go on until everything
    # that inherited it has ended too.
    read_end, write_end = os.pipe()
    output = asyncio.StreamReader()
    pipe, _ = await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(output), os.fdopen(read_end, "rb", 0)
    )
    try:
        try:
            process = await asyncio.create_subprocess_exec(
                "bash",
                "-c",
                command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=write_end,
                stderr=write_end,
                env=os.environ | ENVIRONMENT,
                # A session of its own has no terminal, so nothing can draw over
                # the chat or wait there for a password. It also groups what the
                # command starts.
                start_new_session=True,
            )
        finally:
            os.close(write_end)
        try:
            yield process, output
        finally:
            if process.returncode is None:
                _stop(process.pid)
    finally:
        pipe.close()


async def _read(
    output: asyncio.StreamReader, kept: "Kept", on_output: Callable[[str], object]
) -> None:
    """Takes in the output, showing the latest at a steady pace."""
    loop = asyncio.get_running_loop()
    shown = 0.0
    while chunk := await output.read(64 * 1024):
        kept.push(chunk)
        if (wait := shown + LIVE_EVERY - loop.time()) > 0:
            # More may come meanwhile, but not without end.
            try:
                async with asyncio.timeout(wait):
                    while chunk := await output.read(64 * 1024):
                        kept.push(chunk)
            except TimeoutError:
                pass
        on_output(kept.live())
        shown = loop.time()


def _stop(group: int) -> None:
    """Ends a command and everything it started."""

    def send(kind: signal.Signals) -> None:
        # macOS gives the latter if only zombies are left.
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(group, kind)

    send(signal.SIGTERM)
    # For those that do not listen.
    asyncio.get_running_loop().call_later(_KILL_AFTER, send, signal.SIGKILL)


def how_it_ended(status: int) -> str | None:
    """How a command failed, if it did."""
    if status == 0:
        return None
    return f"exit code {status}" if status > 0 else f"killed by signal {-status}"


class Kept:
    """Output of any length in bounded space: how it began and how it ended."""

    def __init__(self, room: int) -> None:
        # Errors tend to come last, so the end gets more room.
        self._head_room = room // 4
        self._tail_room = room // 4 * 3
        self._empty()

    def _empty(self) -> None:
        self._head = bytearray()
        self._tail = bytearray()
        self._left_out = 0

    def push(self, data: bytes) -> None:
        fits = self._head_room - len(self._head)
        self._head += data[:fits]
        self._tail += data[fits:]
        excess = max(len(self._tail) - self._tail_room, 0)
        del self._tail[:excess]
        self._left_out += excess

    def take(self) -> str:
        """All of it. What comes after this starts afresh."""
        text = self._text()
        self._empty()
        return text

    def _text(self) -> str:
        if not self._left_out:
            return _clean(self._head + self._tail)
        # Whole lines, if there are any.
        head_end = self._head.rfind(b"\n") + 1 or len(self._head)
        tail_start = self._tail.find(b"\n") + 1
        if tail_start == len(self._tail):
            tail_start = 0
        left_out = self._left_out + len(self._head) - head_end + tail_start
        head = _clean(self._head[:head_end]).rstrip("\n")
        return f"{head}\n[… {left_out} bytes left out …]\n{_clean(self._tail[tail_start:])}"

    def live(self) -> str:
        """The end of it, for the user to watch."""
        return _clean((self._head + self._tail)[-_LIVE_BYTES:])


def _clean(data: bytes | bytearray) -> str:
    """Turns output into text. Of lines that redraw themselves, as progress
    bars do, only the last state is kept."""
    text = data.decode(errors="replace")
    if "\r" not in text:
        return text
    return "\n".join(line.rstrip("\r").rpartition("\r")[2] for line in text.split("\n"))
