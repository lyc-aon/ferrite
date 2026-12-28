"""Composer completions shared by Tern and the text UI. Choosing edits the draft,
never reads the contents of a file or submits a message."""

import asyncio
import heapq
import os
import re
import shlex
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_SKIP = {"node_modules", "__pycache__", "target", "venv", "dist", "build"}
_MAX_PATHS = 20_000
_ROWS = 6

_COMMANDS = {
    "/help": "Show commands and shortcuts",
    "/new": "Start a new chat",
    "/resume": "Open a saved chat",
    "/rename": "Name this chat",
    "/model": "Choose a model",
    "/effort": "Change reasoning effort",
    "/attach": "Attach files by path",
    "/detach": "Remove one or all attachments",
    "/agents": "Review AGENTS.md instructions",
    "/compact": "Shorten the conversation history",
    "/jobs": "Show background jobs",
    "/suggest": "Toggle suggested messages",
    "/login": "Sign in or switch accounts",
    "/logout": "Sign out",
    "/quit": "Quit Ferrite",
    "/exit": "Quit Ferrite",
}


@dataclass(frozen=True)
class Choice:
    label: str
    value: str
    detail: str = ""


def _files(root: Path) -> list[str]:
    """Breadth first so a large dependency tree can't crowd out nearby files.
    Bound the work even when launched in a home folder or at the filesystem root."""
    paths: list[str] = []
    folders = deque([""])
    until = time.monotonic() + 2
    while folders and time.monotonic() < until:
        prefix = folders.popleft()
        try:
            with os.scandir(root / prefix) as entries:
                for entry in entries:
                    name = entry.name
                    if name.startswith(".") or not name.isprintable():
                        continue
                    path = prefix + name
                    if entry.is_dir(follow_symlinks=False):
                        if name in _SKIP or (path == "Library" and root == Path.home()):
                            continue
                        path += "/"
                        folders.append(path)
                    elif not entry.is_file(follow_symlinks=False):
                        continue
                    paths.append(path)
                    if len(paths) >= _MAX_PATHS:
                        return paths
        except OSError:
            continue
    return paths


def _matches(paths: list[str], query: str) -> list[Choice]:
    """Prefer names over parent paths, and contiguous matches over initials."""
    query = query.casefold()

    def score(path: str) -> tuple[int, int, str]:
        name = path.rstrip("/").rpartition("/")[2]
        if name == query:
            rank = 0
        elif name.startswith(query) or path.startswith(query):
            rank = 1
        elif query in name:
            rank = 2
        elif query in path:
            rank = 3
        else:
            rank = 4
        return rank, len(path), path

    def matches(path: str) -> bool:
        letters = iter(path)
        return all(char in letters for char in query)

    ranked = ((score(key), path) for path in paths if matches(key := path.casefold()))
    return [Choice(path, shlex.quote(path)) for _, path in heapq.nsmallest(50, ranked)]


class Completions:
    def __init__(
        self, changed: Callable[[], None], replace: Callable[[int, int, str], None]
    ) -> None:
        self._changed = changed
        self._replace = replace
        self._draft = ("", 0)
        self._start = 0
        self._query = ""
        self._paths: list[str] | None = None
        self._task: asyncio.Task[None] | None = None
        self.title = ""
        self.choices: list[Choice] = []
        self.marked = 0

    @property
    def rows(self) -> list[tuple[int, Choice]]:
        start = max(0, self.marked - _ROWS + 1)
        return list(enumerate(self.choices[start : start + _ROWS], start))

    def close(self) -> None:
        if self._task:
            self._task.cancel()
            self._task = None
        self._paths = None
        self.title = ""
        self.choices = []
        self.marked = 0

    def update(self, text: str, caret: int) -> None:
        if self._draft == (text, caret):
            return
        self._draft = text, caret
        self.marked = 0
        if caret < len(text) and not text[caret].isspace():
            self.close()
            return
        before = text[:caret]
        if re.fullmatch(r"/[a-zA-Z]*", before):
            self.close()
            if before not in _COMMANDS:
                self._start = 0
                self.choices = [
                    Choice(name, name, detail)
                    for name, detail in _COMMANDS.items()
                    if name.startswith(before.lower())
                ]
                if self.choices:
                    self.title = "Commands"
            return
        match = re.search(r"(?<!\S)@([^\s@]*)\Z", before)
        if not match:
            self.close()
            return
        self._start, self._query = match.start(), match[1]
        self.title = "Files"
        if self._paths is not None:
            self.choices = _matches(self._paths, self._query)
        elif not self._task:
            self.choices = []
            self._task = asyncio.create_task(self._scan())

    async def _scan(self) -> None:
        await asyncio.sleep(0.04)
        try:
            self._paths = await asyncio.to_thread(_files, Path.cwd())
        except OSError:
            self._paths = []
        self._task = None
        self.choices = _matches(self._paths, self._query)
        self._changed()

    @property
    def empty(self) -> str:
        return "Looking for files…" if self._task else "No matches"

    def choose(self, index: int) -> None:
        if index >= len(self.choices):
            return
        value = self.choices[index].value
        text, end = self._draft
        if end == len(text) and not self.choices[index].label.endswith("/"):
            value += " "
        self.close()
        self._replace(self._start, end, value)
        self._changed()

    def key(self, key: str) -> bool:
        """Whether the menu took this key instead of the composer."""
        if not self.title:
            return False
        if key == "escape":
            self.close()
        elif key in ("up", "down") and self.choices:
            step = 1 if key == "down" else -1
            self.marked = (self.marked + step) % len(self.choices)
        elif key in ("tab", "enter") and (self.choices or self._task):
            self.choose(self.marked)
        else:
            return False
        self._changed()
        return True
