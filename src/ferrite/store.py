"""Ferrite's own files, readable only by their owner."""

import fcntl
import os
import re
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from pydantic import BaseModel, ValidationError

from ferrite.errors import FerriteError


def path(name: str) -> Path:
    """Where the file `name` belongs: `~/.config/ferrite`."""
    config = os.environ.get("XDG_CONFIG_HOME")
    return (Path(config) if config else Path.home() / ".config") / "ferrite" / name


_profile = ""


def use_profile(name: str) -> None:
    """From here on, ferrite has the role, settings, tools and chats of this profile.
    Sign-ins are the same for all."""
    global _profile
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,30}", name):
        raise FerriteError("a profile's name has only small letters, digits, - and _")
    folder = path("profiles") / name
    if not folder.is_dir():
        raise FerriteError(f"there is no profile {name}; say what it is for in {folder}/AGENTS.md")
    _profile = name


def own(name: str) -> Path:
    """Where the file `name` belongs if every profile has one of its own."""
    return path("profiles") / _profile / name if _profile else path(name)


def make_folder(folder: Path) -> Path:
    # `mkdir` gives its mode only to the last folder it makes.
    for missing in reversed([folder, *folder.parents]):
        if not missing.exists():
            missing.mkdir(mode=0o700, exist_ok=True)
    return folder


def read[T: BaseModel](path: Path, kind: type[T]) -> T:
    """Reads a JSON file. A missing one gives the default."""
    try:
        return kind.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return kind()
    except ValidationError as error:
        raise FerriteError(f"{path} is damaged") from error
    except OSError as error:
        raise FerriteError(f"cannot read {path}: {error.strerror}") from error


def write(path: Path, value: BaseModel) -> None:
    """Replaces a JSON file."""
    save(path, value.model_dump_json(indent=2).encode())


def save(path: Path, data: bytes) -> None:
    """Replaces a file in one step, so a crash leaves the old or the new one."""
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        with open(_create(temporary), "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    except OSError as error:
        raise FerriteError(f"cannot write {path}: {error.strerror}") from error


@contextmanager
def locked(path: Path) -> Generator[None]:
    """Waits for exclusive use of `path` among ferrite processes."""
    file = _create(path.with_suffix(".lock"))
    try:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield
    finally:
        os.close(file)


def _create(path: Path) -> int:
    make_folder(path.parent)
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
