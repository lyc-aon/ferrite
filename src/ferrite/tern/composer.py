"""A text field whose drawing and selection are Tern's: the text, caret, undo and
history are kept here."""

import re
from dataclasses import dataclass, field

from tern_sdk import EditEvent, Key


def chord(key: Key) -> str:
    """The key with its modifiers, as in `ctrl+shift+a`."""
    held = (("ctrl", key.ctrl), ("alt", key.alt), ("shift", key.shift), ("meta", key.meta))
    return "+".join([name for name, on in held if on] + [key.name])


@dataclass
class Composer:
    text: str = ""
    caret: int = 0
    _undo: list[tuple[str, int]] = field(default_factory=list[tuple[str, int]])
    """Earlier states, newest last."""
    _typing: bool = False
    """Whether the last change was typing, which extends its undo step."""
    _history: list[str] = field(default_factory=list[str])
    """Sent messages, oldest first."""
    _browsing: tuple[int, str] | None = None
    """The history entry shown, with the draft it replaced."""

    @property
    def cursor(self) -> int:
        """The caret in UTF-16 units, as Tern counts."""
        return _utf16_len(self.text[: self.caret])

    def take(self) -> str:
        """Empties the field and returns the message, remembering it."""
        text, self.text = self.text, ""
        self.remember(text)
        return text

    def remember(self, text: str) -> None:
        self.caret = len(self.text)
        self._undo.clear()
        self._typing = False
        self._browsing = None
        if text.strip() != "." and self._history[-1:] != [text]:
            self._history.append(text)

    def clear(self) -> None:
        self.replace(0, len(self.text), "")

    def insert(self, text: str) -> None:
        """Types `text` at the caret."""
        self.replace(self.caret, self.caret, text)

    def edit(self, edit: EditEvent) -> None:
        """Applies a native edit, unless the text changed since Tern saw it."""
        if edit.len != _utf16_len(self.text) or edit.from_ is None or edit.to is None:
            return
        start, end = _index(self.text, edit.from_), _index(self.text, edit.to)
        if start != end or edit.text:
            self.replace(start, end, edit.text or "")
        if edit.cursor is not None:
            self._move(_index(self.text, edit.cursor))

    def undo(self) -> None:
        if self._undo:
            self.text, self.caret = self._undo.pop()
            self._typing = False

    def key(self, key: Key) -> bool:
        """Applies an editing key. Returns whether it was one."""
        caret, end = self.caret, len(self.text)
        match chord(key):
            case "shift+enter" | "alt+enter" | "ctrl+j":
                self.insert("\n")
            case "paste":
                self.insert((key.text or "").replace("\r\n", "\n").replace("\r", "\n"))
            case "backspace" | "shift+backspace":
                self.replace(max(caret - 1, 0), caret, "")
            case "delete":
                self.replace(caret, min(caret + 1, end), "")
            case "alt+backspace" | "ctrl+w":
                self.replace(self._word_left(), caret, "")
            case "alt+delete" | "alt+d":
                self.replace(caret, self._word_right(), "")
            case "ctrl+u" | "meta+backspace":
                self.replace(self._line_start(), caret, "")
            case "ctrl+k":
                self.replace(caret, self._line_end(), "")
            case "left" | "ctrl+b":
                self._move(max(caret - 1, 0))
            case "right" | "ctrl+f":
                self._move(min(caret + 1, end))
            case "alt+left" | "ctrl+left" | "alt+b":
                self._move(self._word_left())
            case "alt+right" | "ctrl+right" | "alt+f":
                self._move(self._word_right())
            case "home" | "ctrl+a":
                self._move(self._line_start())
            case "end" | "ctrl+e":
                self._move(self._line_end())
            case "ctrl+home":
                self._move(0)
            case "ctrl+end":
                self._move(end)
            # Tern moves between drawn lines itself; these arrive only at the
            # first and last one.
            case "up" | "ctrl+p":
                self._browse(-1)
            case "down" | "ctrl+n":
                self._browse(1)
            case _ if key.text and not (key.ctrl or key.alt or key.meta):
                self._type(key.text)
            case _:
                return False
        return True

    def _type(self, text: str) -> None:
        """Typing joins the undo step before it; a space starts a new one."""
        joins = self._typing and text != " "
        self.replace(self.caret, self.caret, text)
        if joins:
            self._undo.pop()
        self._typing = True

    def replace(self, start: int, end: int, text: str) -> None:
        if start == end and not text:
            return
        self._undo.append((self.text, self.caret))
        self.text = self.text[:start] + text + self.text[end:]
        self.caret = start + len(text)
        self._typing = False

    def _move(self, caret: int) -> None:
        self.caret = caret
        self._typing = False

    def _browse(self, step: int) -> None:
        at, draft = self._browsing or (len(self._history), self.text)
        to = min(max(at + step, 0), len(self._history))
        if to != at:
            text = self._history[to] if to < len(self._history) else draft
            self.replace(0, len(self.text), text)
        self._browsing = (to, draft) if to < len(self._history) else None

    def _word_left(self) -> int:
        words = re.finditer(r"\S+", self.text[: self.caret])
        return max((word.start() for word in words), default=0)

    def _word_right(self) -> int:
        word = re.compile(r"\s*\S+").match(self.text, self.caret)
        return word.end() if word else len(self.text)

    def _line_start(self) -> int:
        return self.text.rfind("\n", 0, self.caret) + 1

    def _line_end(self) -> int:
        end = self.text.find("\n", self.caret)
        return end if end >= 0 else len(self.text)


def _utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def _index(text: str, utf16: int) -> int:
    """The index of the character that `utf16` units come before."""
    units = 0
    for index, char in enumerate(text):
        if units >= utf16:
            return index
        units += _utf16_len(char)
    return len(text)
