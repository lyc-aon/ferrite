"""What is left of the plans signed in to. Both interfaces show it for `/usage`."""

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import ceil
from typing import Literal

from pydantic import ValidationError

from ferrite.backends import Backends, anthropic, responses
from ferrite.errors import FerriteError
from ferrite.models import Limit

type Level = Literal["ok", "low", "out"]


def level(limit: Limit) -> Level:
    return "out" if limit.used >= 100 else "low" if limit.used >= 90 else "ok"


def short_wait(until: float) -> str:
    minutes = max(1, ceil((until - time.time()) / 60))
    if minutes < 60:
        return f"{minutes}m"
    if minutes < 1440:
        return f"{minutes // 60}h {minutes % 60}m"
    return f"{minutes // 1440}d {minutes % 1440 // 60}h"


def resets(limit: Limit) -> str:
    return f"resets in {short_wait(limit.resets_at)}" if limit.resets_at else ""


@dataclass(frozen=True)
class Plan:
    name: str
    url: str
    """Where to manage it."""
    limits: tuple[Limit, ...] = ()
    problem: str = ""
    """Why there is nothing newer to show."""

    @property
    def level(self) -> Level | None:
        """That of the limit that runs out first."""
        fullest = max(self.limits, key=lambda limit: limit.used, default=None)
        return level(fullest) if fullest else None


class Usage:
    def __init__(self, backends: Backends, changed: Callable[[], object]) -> None:
        self.plans: list[Plan] = []
        self.checked: float | None = None
        """When, in Unix seconds."""
        self.busy = False
        self._backends = backends
        self._changed = changed

    async def check(self) -> None:
        """Asks the services. That uses nothing of the plans."""
        if self.busy:
            return
        self.busy = True
        self._changed()
        try:
            found = await asyncio.gather(
                self._ask(self._backends.claude, anthropic.USAGE_URL),
                self._ask(self._backends.chatgpt, responses.USAGE_URL),
            )
            self.plans = [plan for plan in found if plan]
            self.checked = time.time()
        finally:
            self.busy = False
            self._changed()

    async def _ask(
        self, source: anthropic.Subscription | responses.Client, url: str
    ) -> Plan | None:
        name = source.auth.service.name
        try:
            if source.auth.email() is None:
                return None
            return Plan(name, url, await source.usage())
        except ValidationError:
            problem = "Unexpected answer"
        except FerriteError as error:
            problem = str(error)
        # What was known before is better than nothing.
        before = next((plan for plan in self.plans if plan.name == name), Plan(name, url))
        return replace(before, problem=problem)
