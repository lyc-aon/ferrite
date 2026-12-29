"""AGENTS.md snapshots. A project can supply instructions only with the user's consent."""

import hashlib
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from ferrite import store
from ferrite.errors import FerriteError

_NAME = "AGENTS.md"
_MAX_FILE_BYTES = 4 * 1024 * 1024
"""Bound each read, including untrusted files, without a shared instruction budget."""


class Trust(BaseModel):
    files: dict[str, str] = {}
    """Absolute path to digest. Neither a new checkout nor new contents inherit trust."""


@dataclass(frozen=True)
class Guide:
    path: Path
    text: str
    personal: bool
    size: int
    digest: str


@dataclass
class Guidance:
    files: list[Guide] = field(default_factory=list[Guide])
    problems: list[str] = field(default_factory=list[str])
    trusted: Trust = field(default_factory=Trust)

    def active(self, guide: Guide) -> bool:
        return guide.personal or self.trusted.files.get(str(guide.path)) == guide.digest

    @property
    def prompt(self) -> str:
        parts = [f"From {g.path}:\n{g.text}" for g in self.files if self.active(g)]
        if not parts:
            return ""
        intro = (
            "User-approved AGENTS.md instructions. Follow them unless the user asks otherwise. "
            "Where they conflict, prefer the instructions closest to the working directory."
        )
        return "\n\n".join([intro, *parts])

    def report(self, *, brief: bool = False) -> str:
        """Show paths, never render project instructions as part of a notice."""
        lines = list(self.problems)
        pending = False
        loaded = 0
        for guide in self.files:
            size = f"{guide.size:,} B" if guide.size < 1024 else f"{guide.size / 1024:,.1f} KiB"
            if self.active(guide):
                loaded += guide.size
                if not brief:
                    lines.append(f"Loaded: `{guide.path}` · {size}")
            else:
                pending = True
                lines.append(f"Not loaded: `{guide.path}` · {size}")
        if loaded and not brief:
            lines.append(f"Loaded instructions: roughly {(loaded + 2) // 3:,} tokens.")
        if pending:
            lines.append("Review these files first. **/agents trust** approves the listed files.")
        if not brief:
            if not lines:
                lines.append("No AGENTS.md files found.")
            lines.append("**/agents reload** check again · **/agents forget** revoke project trust")
        return "\n\n".join(lines)

    def approve(self, *, forget: bool = False) -> None:
        """Approve the snapshots already discovered, not newer files at those paths."""
        path = store.path("trusted-agents.json")
        with store.locked(path):
            trusted = store.read(path, Trust)
            for guide in self.files:
                if not guide.personal:
                    if forget:
                        trusted.files.pop(str(guide.path), None)
                    else:
                        trusted.files[str(guide.path)] = guide.digest
            store.write(path, trusted)
        self.trusted = trusted


def discover() -> Guidance:
    """Personal instructions first, then ancestors from the root down. No subtree scan."""
    result = Guidance()
    try:
        result.trusted = store.read(store.path("trusted-agents.json"), Trust)
    except FerriteError as error:
        result.problems.append(str(error))
    personal = store.path(_NAME).absolute()
    paths = [personal]
    try:
        here = Path.cwd()
    except OSError:
        result.problems.append("Cannot look for AGENTS.md: working directory unavailable.")
    else:
        paths.extend(folder / _NAME for folder in (*reversed(here.parents), here))
    for path in dict.fromkeys(paths):
        try:
            mode = path.lstat().st_mode
            if not str(path).isprintable() or "`" in str(path):
                result.problems.append("Skipped AGENTS.md with an unsafe path for display.")
                continue
            if not stat.S_ISREG(mode):
                raise ValueError("not a regular file")
            # Don't follow a link or block on a pipe swapped in since lstat.
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
                if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                    raise ValueError("not a regular file")
                data = f.read(_MAX_FILE_BYTES + 1)
            if len(data) > _MAX_FILE_BYTES:
                raise ValueError("over the 4 MiB per-file safety limit")
            text = data.decode("utf-8")
            if text.strip():
                result.files.append(
                    Guide(path, text, path == personal, len(data), hashlib.sha256(data).hexdigest())
                )
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as error:
            result.problems.append(f"Skipped `{path}`: {error}")
    return result
