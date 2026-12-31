"""Saved chats: one file each, with a line of JSON for everything that happened.
Lines are only ever added, so a crash costs at most the last one."""

import fcntl
import io
import json
import os
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, cast

from pydantic import ValidationError

from ferrite import store
from ferrite.chat import Chat, Compaction, Seen, Turn
from ferrite.errors import FerriteError
from ferrite.models import Json, Provider

_NAME_EVERY = 5
"""How many prompts until a model checks again whether the name fits."""

# Each line is an object with one key:
#
# - `folder`: the folder the chat is about. Always first.
# - `turn`: a `turn`, and the tokens the conversation took up by then (`used`).
# - `compaction`
# - `title`: the name a model gave the chat.
# - `renamed`: the name the user gave it.


_NO_PROMPT = b'{"turn":{"turn":{"input":"'
"""How most lines begin: with what is not from the user, so the list can skip them."""


class Session:
    """The chat's place on disk."""

    def __init__(self) -> None:
        self.path: Path | None = None
        """Set once there is something to save."""
        self.name: str | None = None
        self.own_name = False
        """The user chose the name, so it stays."""
        self._file: BinaryIO | None = None
        """Locked, so that no other ferrite writes to it."""
        self._named_at = 0
        """How many prompts there were when a model last thought about the name."""
        self._saved = Seen()
        self._usage: list[int] = []
        """Context size recorded with each turn, for copying an earlier prefix."""

    def save(self, chat: Chat) -> None:
        """Writes what has happened since the last time."""
        for index, what in chat.news(self._saved):
            lines: list[Json] = []
            if self._file is None:
                lines.append({"folder": str(Path.cwd())})
                if self.name is not None:
                    lines.append(self._name_line(self.name))
                self.path, self._file = _create()
            data = what.model_dump(mode="json")
            match what:
                case Turn():
                    if index == len(self._usage):
                        self._usage.append(chat.used)
                    lines.append({"turn": {"turn": data, "used": self._usage[index]}})
                case Compaction():
                    lines.append({"compaction": data})
            self._write(lines)

    def before(self, chat: Chat, index: int, name: str) -> "Loaded":
        """Save a separate chat as it was just before turn `index`. A note may
        cover only old turns but have been written much later: check `at`."""
        if not 0 <= index < len(self._usage):
            raise FerriteError("that message hasn't been saved")
        copy = Session()
        prefix = Loaded(copy, Path.cwd())
        if not index:
            return prefix
        prefix.turns = chat.turns[:index]
        prefix.compactions = [note for note in chat.compactions if note.at <= index]
        copy._usage = self._usage[:index]
        prefix.used = copy._usage[-1]
        if prefix.compactions and prefix.compactions[-1].at == index:
            prefix.used = prefix.compactions[-1].after
        copy.set_name(name, own=False)
        try:
            copy.save(Chat(turns=prefix.turns, compactions=prefix.compactions, used=prefix.used))
        except (FerriteError, OSError):
            copy.close()
            if copy.path:
                copy.path.unlink(missing_ok=True)
            raise
        return prefix

    def wants_name(self, prompts: int) -> bool:
        """Whether it is time for a model to think about the name, with this
        many prompts in the chat. If so, the next time is a while off."""
        due = self.name is None or prompts >= self._named_at + _NAME_EVERY
        if self.own_name or not due:
            return False
        self._named_at = prompts
        return True

    def set_name(self, name: str, *, own: bool) -> None:
        """Sets the name. One from the user (`own`) is never changed again by a
        model."""
        if (self.name, self.own_name) == (name, own):
            return
        self.name, self.own_name = name, own
        # Before the first turn there is no file, and it goes in with that.
        if self._file is not None:
            self._write([self._name_line(name)])

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def _name_line(self, name: str) -> Json:
        return {"renamed" if self.own_name else "title": name}

    def _write(self, lines: Iterable[Json]) -> None:
        assert self._file is not None
        text = "".join(
            json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n" for line in lines
        )
        data = text.encode()
        try:
            if self._file.write(data) != len(data):
                raise FerriteError(f"incomplete write to {self.path}")
        except OSError as error:
            raise FerriteError(f"cannot write {self.path}: {error.strerror}") from error


def _folder() -> Path:
    return store.make_folder(store.path("sessions"))


def _create() -> tuple[Path, BinaryIO]:
    number = time.time_ns() // 1_000_000
    while True:
        path = _folder() / f"{number}.jsonl"
        try:
            number_of_file = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)
        except FileExistsError:
            number += 1
        except OSError as error:
            raise FerriteError(f"cannot write {path}: {error.strerror}") from error
        else:
            file = os.fdopen(number_of_file, "r+b", buffering=0)
            fcntl.flock(file, fcntl.LOCK_EX)
            return path, file


def _open_locked(path: Path) -> BinaryIO:
    """Opens a file no other ferrite has open."""
    try:
        file = os.fdopen(os.open(path, os.O_RDWR | os.O_APPEND), "r+b", buffering=0)
    except OSError as error:
        raise FerriteError(f"cannot read {path}: {error.strerror}") from error
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        file.close()
        raise FerriteError(
            "this chat is open in another ferrite. Use /new or quit there, then try again."
        ) from None
    return file


@dataclass
class Loaded:
    """A chat read back."""

    session: Session
    folder: Path = Path()
    turns: list[Turn] = field(default_factory=list[Turn])
    compactions: list[Compaction] = field(default_factory=list[Compaction])
    used: int = 0

    @property
    def model(self) -> tuple[Provider, str]:
        """The model that wrote the last reply."""
        return self.turns[-1].model


def load(path: Path) -> Loaded:
    file = _open_locked(path)
    try:
        return _parse(path, file)
    except BaseException:
        file.close()
        raise


def _lines(file: BinaryIO) -> Iterator[bytes]:
    """One at a time, as copies of a whole long chat would take a lot of memory."""
    reader = io.BufferedReader(cast(io.RawIOBase, file), 1 << 20)
    try:
        for line in reader:
            if not line.endswith(b"\n"):
                # A crash can leave half a line at the end.
                file.truncate(os.fstat(file.fileno()).st_size - len(line))
                return
            yield line
    finally:
        # It would close the file, and with that give up the lock.
        reader.detach()


def _parse(path: Path, file: BinaryIO) -> Loaded:
    session = Session()
    loaded = Loaded(session)
    try:
        for line in _lines(file):
            match json.loads(line):
                case {"folder": str(folder)}:
                    loaded.folder = Path(folder)
                case {"turn": {"turn": turn, "used": int(used)}}:
                    loaded.turns.append(Turn.model_validate(turn))
                    session._usage.append(used)  # pyright: ignore[reportPrivateUsage]
                    loaded.used = used
                case {"compaction": compaction}:
                    loaded.compactions.append(Compaction.model_validate(compaction))
                    loaded.used = loaded.compactions[-1].after
                case {"title": str(name)}:
                    session.name = name
                    session._named_at = prompts(loaded.turns)  # pyright: ignore[reportPrivateUsage]
                case {"renamed": str(name)}:
                    session.name, session.own_name = name, True
                case _:
                    raise ValueError("unknown line")
    except (ValueError, ValidationError) as error:
        raise FerriteError(f"{path} is damaged") from error
    if not loaded.turns:
        raise FerriteError(f"{path} is empty")
    session.path = path
    session._file = file  # pyright: ignore[reportPrivateUsage]
    session._saved = Seen(len(loaded.turns), len(loaded.compactions))  # pyright: ignore[reportPrivateUsage]
    return loaded


def prompts(turns: Iterable[Turn]) -> int:
    """How many prompts there are in `turns`."""
    return sum(turn.prompt is not None for turn in turns)


def delete(path: Path) -> None:
    """Deletes a chat for good."""
    with _open_locked(path):
        path.unlink()


@dataclass(frozen=True)
class Summary:
    """What the list of chats shows."""

    path: Path
    title: str
    text: str
    """The title and all the user wrote, in lower case, to search in."""
    folder: Path
    changed: float
    """Unix seconds."""
    size: int
    locked: bool
    """Open elsewhere when the picker was opened. Loading still checks the lock."""


def summaries(*, current: Path | None = None) -> list[Summary]:
    """This folder's chats first, then all others, newest first within each group."""
    here = Path.cwd()
    found = [
        summary for path in _folder().glob("*.jsonl") if (summary := _summarize(path, current))
    ]
    return sorted(found, key=lambda chat: (chat.folder != here, -chat.changed))


def last() -> Path | None:
    """The chat in this folder that changed last."""
    here = Path.cwd()
    return next((chat.path for chat in summaries() if chat.folder == here), None)


def search(chats: Sequence[Summary], query: str, folder: Path | None) -> list[Summary]:
    """The chats that match every word of the query, in `folder` if given."""
    words = query.lower().split()
    return [
        chat
        for chat in chats
        if (folder is None or chat.folder == folder) and all(word in chat.text for word in words)
    ]


def _summarize(path: Path, current: Path | None) -> Summary | None:
    """`None` for a file that cannot be read, which should not hide the others."""
    locked = False
    try:
        with path.open("rb") as file:
            data = file.read()
            changed = os.fstat(file.fileno()).st_mtime
            if path != current:
                # Probe after reading so we never hold a lock while scanning a chat.
                # Closing the file immediately releases any shared lock we got.
                try:
                    fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    locked = True
                except OSError:
                    # A failed probe shouldn't hide an otherwise readable chat.
                    pass
    except OSError:
        return None
    folder = title = None
    asked: list[str] = []
    for line in data.splitlines():
        if line.startswith(_NO_PROMPT):
            continue
        try:
            entry: Any = json.loads(line)
        except ValueError:
            # The last line may be cut short.
            continue
        match entry:
            case {"folder": str(folder)}:
                pass
            case {"title": str(title)} | {"renamed": str(title)}:
                pass
            case {"turn": {"turn": {"input": {"prompt": str(prompt)} as message}}} if not (
                message.get("label")
            ):
                asked.append(prompt)
                if isinstance(files := message.get("attachments"), list):
                    for file in cast(list[Any], files):
                        match file:
                            case {"path": str(name)}:
                                asked.append(Path(name).name)
                            case _:
                                pass
            case _:
                pass
    if folder is None or not asked:
        return None
    first = next((text.strip() for text in asked if text.strip()), "")
    title = title or first.partition("\n")[0][:100]
    return Summary(
        path=path,
        title=title,
        text="\n".join([title, *asked]).lower(),
        folder=Path(folder),
        changed=changed,
        size=len(data),
        locked=locked,
    )
