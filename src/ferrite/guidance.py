"""Personal and project AGENTS.md snapshots for the current chat."""

import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

from ferrite import store

_NAME = "AGENTS.md"
_MAX_FILE_BYTES = 4 * 1024 * 1024
"""Bound each read without a shared instruction budget."""


@dataclass(frozen=True)
class Guide:
    path: Path
    text: str
    size: int


@dataclass
class Guidance:
    files: list[Guide] = field(default_factory=list[Guide])
    problems: list[str] = field(default_factory=list[str])

    @property
    def prompt(self) -> str:
        if not self.files:
            return ""
        intro = (
            "AGENTS.md instructions. Follow them unless the user asks otherwise. "
            "Where they conflict, prefer the instructions closest to the working directory."
        )
        return "\n\n".join([intro, *(f"From {g.path}:\n{g.text}" for g in self.files)])

    def report(self, *, brief: bool = False) -> str:
        """Show paths, never render project instructions as part of a notice."""
        if brief:
            return "\n\n".join(self.problems)
        lines = list(self.problems)
        loaded = 0
        for guide in self.files:
            size = f"{guide.size:,} B" if guide.size < 1024 else f"{guide.size / 1024:,.1f} KiB"
            loaded += guide.size
            lines.append(f"Loaded: `{guide.path}` · {size}")
        if loaded:
            lines.append(f"Loaded instructions: roughly {(loaded + 2) // 3:,} tokens.")
        if not lines:
            lines.append("No AGENTS.md files found.")
        lines.append("**/agents reload** check again")
        return "\n\n".join(lines)


def discover() -> Guidance:
    """Personal instructions first, then those of the profile, then ancestors from the root
    down. No subtree scan."""
    result = Guidance()
    paths = [store.path(_NAME).absolute(), store.own(_NAME).absolute()]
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
                result.files.append(Guide(path, text, len(data)))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as error:
            result.problems.append(f"Skipped `{path}`: {error}")
    return result
