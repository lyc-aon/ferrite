"""One retry budget per provider request. Never retry an agent step or a tool."""

import random
from asyncio import sleep
from collections.abc import Awaitable, Callable
from math import ceil

from ferrite.errors import FerriteError

type Notify = Callable[[str | None], None]


class TransientError(FerriteError):
    def __init__(self, message: str, *, status: int | None = None, after: float = 0) -> None:
        super().__init__(message)
        self.status = status
        self.after = after


async def run[T](
    send: Callable[[], Awaitable[T]],
    *,
    retries: int = 1,
    notify: Notify | None = None,
    scope: Callable[[], object] | None = None,
) -> T:
    """Close the failed response before sleeping. Don't replay across a sign-in change."""
    account = scope() if scope else None
    attempt = 0
    while True:
        try:
            return await send()
        except TransientError as error:
            if attempt >= retries or error.after > 60:
                raise
            delay = max(error.after, min(0.5 * 2**attempt, 8) * random.uniform(0.75, 1))
            attempt += 1
            reason = "Rate limited" if error.status == 429 else "Reconnecting"
        if notify:
            while delay > 0:
                seconds = ceil(delay) if delay >= 1 else ceil(delay * 10) / 10
                notify(f"{reason} · {attempt}/{retries} · {seconds:g}s")
                remaining = ceil(delay) - 1
                await sleep(delay - remaining)
                delay = remaining
            notify(None)
        else:
            await sleep(delay)
        if scope and account != scope():
            raise FerriteError("account changed; request not retried")
