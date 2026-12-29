"""Coalesce streaming updates without delaying the first or last answer frame."""

import asyncio
import time

from ferrite.app import App
from ferrite.chat import Phase


class Frames:
    def __init__(self, app: App, interval: float) -> None:
        self._app = app
        self._interval = interval
        self._changed = asyncio.Event()
        self._urgent = asyncio.Event()
        self._began = 0.0
        self._due = 0.0
        self._answering = False
        self._full = True
        self.full = True
        """Whether this frame includes changes outside the transcript."""

    def _writing(self) -> bool:
        turn = self._app.chat.live
        return turn is not None and turn.phase == Phase.ANSWERING

    def changed(self, *, transcript_only: bool = False) -> None:
        if not transcript_only:
            self._full = True
        self._changed.set()
        if self._writing() != self._answering:
            self._urgent.set()

    async def wait(self, tick: float | None = None) -> None:
        """Wait for work, or a timer tick for a running spinner."""
        try:
            async with asyncio.timeout(tick):
                await self._changed.wait()
        except TimeoutError:
            pass
        delay = self._due - time.monotonic()
        if delay > 0 and not self._urgent.is_set():
            try:
                async with asyncio.timeout(delay):
                    await self._urgent.wait()
            except TimeoutError:
                pass
        self.full, self._full = self._full, False
        self._changed.clear()
        self._urgent.clear()
        self._answering = self._writing()
        self._began = time.monotonic()

    def drawn(self) -> None:
        # Count drawing towards the frame interval, but give expensive frames
        # breathing room so they can't monopolize the event loop.
        cost = time.monotonic() - self._began
        self._due = self._began + max(self._interval, 3 * cost)
