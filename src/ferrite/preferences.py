"""Saved defaults and the small settings panels used in both interfaces."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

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

    def allows(self, name: str) -> bool:
        if name == "search" and not self.web:
            return False
        # A to-do list changes nothing but itself.
        harmless = ("read", "search", "todo")
        return self.access == "Full" or (self.access == "Read only" and name in harmless)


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
