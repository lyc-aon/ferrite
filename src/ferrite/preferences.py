"""Saved defaults and the small settings panels used in both interfaces."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from ferrite import store
from ferrite.models import Effort, Provider


class Settings(BaseModel):
    model: tuple[Provider, str] | None = None
    effort: Effort = Effort.HIGH
    suggest: bool | None = None  # Older settings used null for the default.
    compact: Literal[60, 70, 80, 90] = 80
    reasoning: bool = True
    expand: bool = False
    access: Literal["Full", "Read only", "Off"] = "Full"
    parallel: Literal[1, 2, 4, 8] = 4
    web: bool = True

    @property
    def suggests(self) -> bool:
        return self.suggest is not False


_FILE = "settings.json"


def load() -> Settings:
    """A profile starts out with the user's settings, until one is changed in it."""
    own = store.own(_FILE)
    return store.read(own if own.exists() else store.path(_FILE), Settings)


def remember(**changes: object) -> None:
    """Saves changed settings for the next time. This run may have started with others
    than those saved, so only the changes go in."""
    path = store.own(_FILE)
    with store.locked(path):
        store.write(path, load().model_copy(update=changes))


@dataclass(frozen=True)
class Row:
    label: str
    value: str
    change: Callable[[int], None] | None = None
    """Change in place; otherwise dismiss the panel and run `open`."""
    open: Callable[[], object] | None = None


@dataclass(frozen=True)
class Panel:
    title: str
    rows: Callable[[], list[Row]]
