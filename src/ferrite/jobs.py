"""The commands the model runs. Those that go on in the background are jobs, and the
model is told when they end."""

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass

from ferrite import shell
from ferrite.errors import FerriteError

_ROOM = 50_000
"""How much output of a job is kept until the model looks at it, in bytes."""
_AT_ONCE = 0.5
"""How long to see whether a job ends right after it started, in seconds."""


@dataclass(frozen=True)
class News:
    """What the model has yet to hear."""

    label: str
    """For the user."""
    text: str


class Job:
    def __init__(
        self, number: int, command: str, on_end: Callable[[], object], room: int = _ROOM
    ) -> None:
        self.number = number
        self.command = command
        self.failure: str | None = None
        self.ended = asyncio.Event()
        self.told = False
        """The model knows that it has ended."""
        self.watch: Callable[[str], object] | None = None
        """Hears of its output while someone looks."""
        self._kept = shell.Kept(room)
        self._began = time.monotonic()
        self._on_end = on_end
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        try:
            self.failure = await shell.follow(self.command, self._kept, self._show)
        except asyncio.CancelledError:
            self.failure = self.failure or "stopped"
            raise
        except OSError as error:
            self.failure = error.strerror or str(error)
        finally:
            self.ended.set()
            self._on_end()

    def _show(self, text: str) -> None:
        if self.watch:
            self.watch(text)

    def stop(self, why: str | None = None) -> None:
        self.failure = why
        self._task.cancel()

    def take(self) -> str:
        """The output nobody has seen yet."""
        return self._kept.take()

    @property
    def state(self) -> str:
        if self.ended.is_set():
            return self.failure or "done"
        return f"running for {time.monotonic() - self._began:.0f} s"

    def report(self) -> str:
        """Its state, and the output nobody has seen yet."""
        self.told = self.ended.is_set()
        output = _line(self.take())
        return f"{output or '[no new output]\n'}[job {self.number}: {self.state}]"


class Jobs:
    """The jobs of one chat."""

    def __init__(self, on_end: Callable[[], object] = lambda: None) -> None:
        self._on_end = on_end
        self._jobs: dict[int, Job] = {}
        self._count = 0

    @property
    def running(self) -> list[Job]:
        return [job for job in self._jobs.values() if not job.ended.is_set()]

    async def run(
        self,
        command: str,
        *,
        seconds: float,
        room: int,
        on_output: Callable[[str], object],
        aside: asyncio.Event | None = None,
    ) -> tuple[str, str | None, str]:
        """Runs a command to its end, unless `aside` is set meanwhile: then it goes on
        as a job. Returns its output, at most about `room` bytes, how it failed if it
        did, and a word for the user."""
        job = Job(0, command, self._on_end, room)
        job.watch = on_output
        try:
            if not await _ends(job, seconds, aside):
                if aside and aside.is_set():
                    self._count += 1
                    job.number, self._jobs[self._count] = self._count, job
                    note = (
                        f"[this goes on as job {job.number}, because the user has something to "
                        "say. You will be told when it ends. The job tool shows its output and "
                        "stops it.]"
                    )
                    return _line(job.take()) + note, None, f"now job {job.number}"
                job.stop(f"timed out after {seconds:g} s")
                await job.ended.wait()
        except asyncio.CancelledError:
            job.stop()
            raise
        finally:
            job.watch = None
        if job.failure is None:
            return job.take() or "[no output]", None, ""
        return f"{_line(job.take())}[{job.failure}]", job.failure, job.failure

    async def start(self, command: str) -> tuple[str, str | None]:
        """Returns what to tell the model, and how the job failed if it has."""
        self._count += 1
        job = self._jobs[self._count] = Job(self._count, command, self._on_end)
        if await _ends(job, _AT_ONCE):
            return job.report(), job.failure
        return (
            f"[job {job.number} is running. Go on with something else or end your reply: you will "
            "be told when it ends. The job tool shows its output and stops it.]",
            None,
        )

    async def look(
        self,
        number: int | None,
        *,
        wait: float,
        stop: bool,
        on_output: Callable[[str], object],
        aside: asyncio.Event | None = None,
    ) -> tuple[str, str]:
        """What a job, or all of them, are doing: for the model, and in short
        for the user."""
        if number is None:
            lines = [
                f"[job {job.number}: {job.state}] {job.command}" for job in self._jobs.values()
            ]
            return "\n".join(lines) or "[there are no jobs]", f"{len(self.running)} running"
        job = self._jobs.get(number)
        if job is None:
            raise FerriteError(f"there is no job {number}; jobs end when ferrite closes")
        if stop:
            job.stop()
            await job.ended.wait()
        job.watch = on_output
        try:
            await _ends(job, wait, aside)
        finally:
            job.watch = None
        return job.report(), job.state

    def stop(self, number: int | None = None) -> int:
        """Stops a job, or all of them, for the user. Returns how many."""
        stopped = [job for job in self.running if number in (None, job.number)]
        for job in stopped:
            job.stop()
        return len(stopped)

    def clear(self) -> None:
        """Stops all jobs and forgets them."""
        self.stop()
        self._jobs.clear()

    def news(self) -> News | None:
        """Which jobs have ended since the model last heard of them."""
        ended = [job for job in self._jobs.values() if job.ended.is_set() and not job.told]
        if not ended:
            return None
        label = " · ".join(f"Job {job.number}: {job.state}" for job in ended)
        return News(label, "\n\n".join(f"$ {job.command}\n{job.report()}" for job in ended))


async def _ends(job: Job, seconds: float, aside: asyncio.Event | None = None) -> bool:
    """Waits for its end. Once `aside` is set, only a moment more."""
    waits = [asyncio.create_task(event.wait()) for event in (job.ended, aside) if event]
    try:
        await asyncio.wait(waits, timeout=seconds, return_when=asyncio.FIRST_COMPLETED)
        if aside and aside.is_set():
            await asyncio.wait(waits[:1], timeout=_AT_ONCE)
    finally:
        for wait in waits:
            wait.cancel()
    return job.ended.is_set()


def _line(text: str) -> str:
    return text + "\n" if text and not text.endswith("\n") else text
