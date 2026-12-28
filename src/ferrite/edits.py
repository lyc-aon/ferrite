"""Changes to files, and what they look like as a diff."""

import difflib
from dataclasses import dataclass
from pathlib import Path

from ferrite.errors import FerriteError

_MAX_DIFF = 1_000
"""The most lines of a diff that are kept for the user."""


@dataclass(frozen=True)
class Change:
    text: str
    """What was done, for the model."""
    summary: str
    diff: str


def edit(path: Path, old: str, new: str, *, everywhere: bool = False) -> Change:
    """Puts `new` in place of `old`, which must be there exactly once unless
    it is to be replaced `everywhere`."""
    if not old:
        raise FerriteError("old is empty")
    before = _text(path)
    if "\r\n" in before:
        # Models write plain line breaks.
        old, new = (text.replace("\r\n", "\n").replace("\n", "\r\n") for text in (old, new))
    if old == new:
        raise FerriteError("old and new are the same")
    lines: list[str] = []
    at = before.find(old)
    while at >= 0:
        lines.append(str(before.count("\n", 0, at) + 1))
        at = before.find(old, at + len(old))
    if not lines:
        raise FerriteError(
            f"old is not in {path}. It must match exactly, spaces and line breaks included, "
            "without the line numbers that read adds. Read that part of the file again."
        )
    if len(lines) > 1 and not everywhere:
        raise FerriteError(
            f"old is in {path} {len(lines)} times, at lines {', '.join(lines[:20])}. Add lines "
            "around it until it is unique, or set all to replace every one."
        )
    after = before.replace(old, new)
    path.write_bytes(after.encode())
    where = f"line {lines[0]}" if len(lines) == 1 else f"lines {', '.join(lines[:20])}"
    return _change(f"Changed {path} at {where}.", path, before, after)


def write(path: Path, content: str) -> Change:
    """Makes a file, with the folders it needs, or replaces all of it."""
    try:
        before = _text(path)
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        before, did = "", "Made"
    else:
        did = "Replaced"
    path.write_bytes(content.encode())
    return _change(f"{did} {path}.", path, before, content)


def _text(path: Path) -> str:
    path.stat()
    if not path.is_file():
        raise FerriteError(f"{path} is not a file")
    try:
        return path.read_bytes().decode()
    except UnicodeDecodeError:
        raise FerriteError(f"{path} is not UTF-8 text") from None


def _change(text: str, path: Path, before: str, after: str) -> Change:
    diff = list(
        difflib.unified_diff(
            _lines(before), _lines(after), f"a/{path.name}", f"b/{path.name}", lineterm=""
        )
    )
    added = sum(line.startswith("+") for line in diff[2:])
    removed = sum(line.startswith("-") for line in diff[2:])
    if len(diff) > _MAX_DIFF:
        diff[_MAX_DIFF:] = [f" [… {len(diff) - _MAX_DIFF} more lines]"]
    summary = "no change" if before == after else f"+{added} −{removed}"
    return Change(text, summary, "\n".join(diff))


def _lines(text: str) -> list[str]:
    lines = text.replace("\r\n", "\n").split("\n")
    # What follows the last line break is not a line.
    return lines if lines[-1] else lines[:-1]
