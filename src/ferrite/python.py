"""A Python session for the model: what one piece of code defines, the next can use."""

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from ferrite import attachments, shell
from ferrite.attachments import Attachment
from ferrite.errors import FerriteError
from ferrite.models import Json

_STARTING = 10.0
"""How long Python may take to start, in seconds."""
_PATIENCE = 5.0
"""And to stop what it does when asked to, before it is ended."""
_PICTURES = 8


@dataclass(frozen=True)
class Ran:
    text: str
    """What the code printed, and what became of it."""
    failure: str | None
    pictures: tuple[Attachment, ...] = ()


class Python:
    """The session of one chat. It starts when it is first needed."""

    def __init__(self) -> None:
        self._process: _Process | None = None
        self._stopping: asyncio.Task[None] | None = None
        """Waits for code that was told to stop."""

    async def run(
        self,
        code: str,
        *,
        seconds: float,
        room: int,
        fresh: bool,
        on_output: Callable[[str], object],
        web: bool = True,
    ) -> Ran:
        """Runs code to its end, or for so many `seconds`. Cancelling this stops
        the code, but keeps the session if it can."""
        if self._stopping:
            await asyncio.shield(self._stopping)
        if fresh or (self._process and self._process.ended):
            self.stop()
        news = ""
        if self._process is None:
            self._process = await _start()
            # In a chat that was resumed, or after a crash, it may expect more.
            news = f"[new session: {self._process.about}]\n"
        process = self._process
        process.kept = shell.Kept(room)
        pictures: tuple[Attachment, ...] = ()
        with TemporaryDirectory(prefix="ferrite-", ignore_cleanup_errors=True) as folder:
            try:
                async with asyncio.timeout(seconds):
                    reply = await process.run(code, folder, on_output, web)
            except TimeoutError:
                await asyncio.shield(self._interrupt(process))
                failure = f"timed out after {seconds:g} s"
                left = "the variables are still there" if self._process else _LOST
                ending = f"[{failure}; {left}]"
            except asyncio.CancelledError:
                self._interrupt(process)
                raise
            else:
                if reply is None:
                    failure = f"Python ended: {process.ending}"
                    ending = f"[{failure}; {_LOST}]"
                    self.stop()
                else:
                    failure = reply["failure"]
                    pictures, ending = await asyncio.to_thread(_pictures, Path(folder))
        text = process.kept.take()
        if text and ending and not text.endswith("\n"):
            text += "\n"
        return Ran(news + (text + ending or "[no output]"), failure, pictures)

    def _interrupt(self, process: "_Process") -> asyncio.Task[None]:
        async def wait() -> None:
            try:
                async with asyncio.timeout(_PATIENCE):
                    listened = await process.reply() is not None
            except TimeoutError:
                listened = False
            if not listened:
                self.stop()
            self._stopping = None

        process.interrupt()
        self._stopping = asyncio.create_task(wait())
        return self._stopping

    def stop(self) -> None:
        """Ends the session, and everything its code has started."""
        if self._process:
            self._process.stop()
            self._process = None


_LOST = "the session is over and its variables are gone"


def _pictures(folder: Path) -> tuple[tuple[Attachment, ...], str]:
    """What the code showed, and a few words on it."""
    paths = sorted(folder.iterdir(), key=lambda path: int(path.stem))
    files = attachments.prepare([str(path) for path in paths[:_PICTURES]])
    lines = [f"[picture: {file.detail}]" for file in files]
    if len(paths) > _PICTURES:
        lines.append(f"[{len(paths) - _PICTURES} more left out]")
    return files, "\n".join(lines)


def _candidates() -> Iterator[Path]:
    """The project's own Python, then the user's, then ferrite's."""
    active = map(os.environ.get, ("VIRTUAL_ENV", "CONDA_PREFIX"))
    for folder in (*filter(None, active), ".venv", "venv"):
        yield Path(folder, "bin/python")
    for name in ("python3", "python"):
        if found := shutil.which(name):
            yield Path(found)
    yield Path(sys.executable)


async def _start() -> "_Process":
    for python in _candidates():
        try:
            process = _Process(python)
        except OSError:
            # Not there, most of the time.
            continue
        try:
            async with asyncio.timeout(_STARTING):
                if await process.begin():
                    return process
        except TimeoutError:
            pass
        except asyncio.CancelledError:
            process.stop()
            raise
        process.stop()
    raise FerriteError("no Python could be started")


class _Process:
    def __init__(self, python: Path) -> None:
        self.about = ""
        """Which Python this is."""
        self.kept = shell.Kept(0)
        """The output of the code that is running."""
        self._unseen = False
        self._stopped = False
        self._writer: asyncio.StreamWriter | None = None
        # Requests and replies stay clear of what the code prints.
        self._ours, theirs = socket.socketpair()
        self._output, write_end = os.pipe()
        os.set_blocking(self._output, False)
        try:
            self._popen = subprocess.Popen(
                [python, Path(__file__).with_name("kernel.py"), str(theirs.fileno())],
                stdin=subprocess.DEVNULL,
                stdout=write_end,
                stderr=write_end,
                pass_fds=[theirs.fileno()],
                env=_environment(python),
                # As for shell commands: no terminal, and one group for all of it.
                start_new_session=True,
            )
        except OSError:
            self._ours.close()
            os.close(self._output)
            raise
        finally:
            theirs.close()
            os.close(write_end)
        asyncio.get_running_loop().add_reader(self._output, self._take)

    async def begin(self) -> bool:
        """Returns whether this Python works."""
        self._reader, self._writer = await asyncio.open_connection(sock=self._ours)
        hello = await self.reply()
        self.about = hello["about"] if hello else ""
        return hello is not None

    async def run(
        self, code: str, folder: str, on_output: Callable[[str], object], web: bool
    ) -> Json | None:
        assert self._writer
        request = {"code": code, "folder": folder, "web": web}
        self._writer.write(json.dumps(request).encode() + b"\n")
        return await self.reply(on_output)

    async def reply(self, on_output: Callable[[str], object] = lambda _: None) -> Json | None:
        """Waits for what is running. `None` means that Python has ended."""
        while True:
            try:
                async with asyncio.timeout(shell.LIVE_EVERY):
                    line = await self._reader.readline()
                break
            except TimeoutError:
                if self._unseen:
                    self._unseen = False
                    on_output(self.kept.live())
            except ConnectionError:
                line = b""
                break
        # All it printed is in the pipe by now, but others may go on printing.
        for _ in range(64):
            if not self._take():
                break
        return json.loads(line) if line else None

    def _take(self) -> bool:
        """Takes in some output. Returns whether there may be more."""
        if self._stopped:
            return False
        try:
            data = os.read(self._output, 64 * 1024)
        except BlockingIOError:
            return False
        if data:
            self.kept.push(data)
            self._unseen = True
        else:
            asyncio.get_running_loop().remove_reader(self._output)
        return bool(data)

    @property
    def ended(self) -> bool:
        return self._popen.poll() is not None

    @property
    def ending(self) -> str:
        """How it ended, once it has."""
        with suppress(subprocess.TimeoutExpired):
            return shell.how_it_ended(self._popen.wait(1)) or "exit code 0"
        return "it no longer answers"

    def interrupt(self) -> None:
        self._signal(signal.SIGINT)

    def stop(self) -> None:
        self._stopped = True
        self._signal(signal.SIGKILL)
        with suppress(subprocess.TimeoutExpired):
            self._popen.wait(1)
        asyncio.get_running_loop().remove_reader(self._output)
        os.close(self._output)
        (self._writer or self._ours).close()

    def _signal(self, kind: signal.Signals) -> None:
        # macOS gives the latter if only zombies are left.
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(self._popen.pid, kind)


def _environment(python: Path) -> dict[str, str]:
    variables = {name: value for name, value in os.environ.items() if not name.endswith("_API_KEY")}
    variables |= shell.ENVIRONMENT
    # Charts are drawn into files, not windows.
    variables["MPLBACKEND"] = "agg"
    environment = python.absolute().parent.parent
    if (environment / "pyvenv.cfg").exists():
        # For the commands it runs.
        variables["VIRTUAL_ENV"] = str(environment)
        variables["PATH"] = f"{environment / 'bin'}{os.pathsep}{variables.get('PATH', os.defpath)}"
    return variables
