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

COMMANDS = {
    "/help": "Show commands and shortcuts",
    "/new": "Start a new chat",
    "/resume": "Open a saved chat",
    "/rename": "Name this chat",
    "/rewind": "Edit an earlier message in a new chat",
    "/model": "Choose a model",
    "/effort": "Change reasoning effort",
    "/attach": "Attach files by path",
    "/detach": "Remove one or all attachments",
    "/agents": "Review AGENTS.md instructions",
    "/compact": "Shorten the history, and say what to keep if you like",
    "/jobs": "Show background jobs",
    "/suggest": "Toggle suggested messages",
    "/settings": "Change preferences",
    "/mcp": "Manage tool servers and permissions",
    "/usage": "Show what is left of your plans",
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


def _path_word(before: str) -> tuple[int, str] | None:
    """Find the last path, including quoted or escaped spaces as in /attach."""
    start = before.rfind("\n") + 1
    quote = ""
    escaped = False
    for i in range(start, len(before)):
        char = before[i]
        if escaped:
            escaped = False
        elif char == "\\" and quote != "'":
            escaped = True
        elif quote:
            if char == quote:
                quote = ""
        elif char.isspace():
            start = i + 1
        elif char in "\"'" and (i == start or before[i - 1] in "\"'"):
            quote = char
    if start == len(before):
        return (start, "") if before.startswith("/attach ") else None
    try:
        [word] = shlex.split(before[start:] + quote)
    except ValueError:
        return None
    if "://" in word or (not start and word in COMMANDS):
        return None
    return start, word


def _prefixes(root: Path, word: str) -> list[Choice]:
    """Look only in the directory specified, keeping the spelling of its path."""
    if word in ("~", ".", ".."):
        return [Choice(word + "/", word + "/")]
    parent, slash, prefix = word.rpartition("/")
    base = parent + slash
    matches: list[str] = []
    try:
        with os.scandir(root / Path(base).expanduser()) as entries:
            for entry in entries:
                name = entry.name
                if not name.casefold().startswith(prefix.casefold()) or not name.isprintable():
                    continue
                if name.startswith(".") and not prefix.startswith("."):
                    continue
                matches.append(name + "/" if entry.is_dir() else name)
    except (OSError, RuntimeError, ValueError):
        return []
    matches.sort(key=lambda name: (not name.startswith(prefix), name.casefold(), name))
    choices: list[Choice] = []
    for name in matches[:50]:
        path = base + name
        value = path if re.fullmatch(r"[\w./~+-]+", path) else shlex.quote(path)
        choices.append(Choice(name, value))
    return choices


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
        self._auto = False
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
        self._auto = False
        self.title = ""
        self.choices = []
        self.marked = 0

    def update(self, text: str, caret: int) -> None:
        if self._draft == (text, caret):
            # Never insert a result into text that changed during directory I/O.
            if self._auto and len(self.choices) == 1:
                self.choose(0)
            return
        old, end = self._draft
        refining = (
            self.title == "Paths"
            and caret >= self._start
            and text[: self._start] == old[: self._start]
            and text[caret:] == old[end:]
        )
        self._draft = text, caret
        self.marked = 0
        if caret < len(text) and not text[caret].isspace():
            self.close()
            return
        before = text[:caret]
        if self.title == "Paths":
            self.close()
            if refining and self._complete_path(auto=False):
                return
        if re.fullmatch(r"/[a-zA-Z]*", before):
            self.close()
            if before not in COMMANDS:
                self._start = 0
                self.choices = [
                    Choice(name, name, detail)
                    for name, detail in COMMANDS.items()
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

    def _complete_path(self, *, auto: bool) -> bool:
        text, caret = self._draft
        if caret < len(text) and not text[caret].isspace():
            return False
        found = _path_word(text[:caret])
        if not found or (not auto and found[0] != self._start):
            return False
        self._start, word = found
        self._auto = auto
        self.title = "Paths"
        self._task = asyncio.create_task(self._lookup(word))
        self._changed()
        return True

    async def _lookup(self, word: str) -> None:
        try:
            self.choices = await asyncio.to_thread(_prefixes, Path.cwd(), word)
        except OSError:
            self.choices = []
        self._task = None
        self._changed()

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
            return key == "tab" and self._complete_path(auto=True)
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
