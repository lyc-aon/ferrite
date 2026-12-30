"""API keys, for the services that bill by use instead of by plan."""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
from pydantic import BaseModel

from ferrite import store
from ferrite.errors import FerriteError
from ferrite.models import Provider

if TYPE_CHECKING:
    from ferrite.backends.http import LazyClient


@dataclass(frozen=True)
class KeyService:
    provider: Provider
    name: str
    page: str
    """Where to get a key."""
    check: str
    """An address that only answers those who have one."""
    variable: str
    """The environment variable that can hold it."""


DEEPSEEK = KeyService(
    Provider.DEEPSEEK,
    "DeepSeek",
    "https://platform.deepseek.com/api_keys",
    "https://api.deepseek.com/v1/models",
    "DEEPSEEK_API_KEY",
)


class _Saved(BaseModel):
    key: str = ""


class KeyAuth:
    def __init__(
        self, http: "httpx.AsyncClient | LazyClient", service: KeyService, path: Path
    ) -> None:
        self._http = http
        self.service = service
        self._path = path

    @property
    def is_saved(self) -> bool:
        return bool(store.read(self._path, _Saved).key)

    def find(self) -> str | None:
        """The key: the one saved here, else the one in the environment."""
        saved = store.read(self._path, _Saved).key
        return saved or os.environ.get(self.service.variable, "").strip() or None

    def key(self) -> str:
        if key := self.find():
            return key
        raise FerriteError(f"no {self.service.name} key; use /login")

    async def save(self, key: str) -> None:
        """Keeps a key if the service accepts it."""
        name = self.service.name
        key = key.strip().removeprefix("Bearer ").strip()
        # Errors about malformed headers would repeat it.
        if not re.fullmatch(r"[!-~]+", key):
            raise FerriteError("that does not look like a key")
        headers = {"authorization": f"Bearer {key}"}
        try:
            response = await self._http.get(self.service.check, headers=headers, timeout=10)
        except httpx.TransportError as error:
            raise FerriteError(f"cannot reach {name}") from error
        if response.status_code in (401, 403):
            raise FerriteError(f"{name} does not accept that key")
        if not response.is_success:
            raise FerriteError(f"{name} could not check the key ({response.status_code})")
        with store.locked(self._path):
            store.write(self._path, _Saved(key=key))

    def remove(self) -> None:
        with store.locked(self._path):
            store.write(self._path, _Saved())
