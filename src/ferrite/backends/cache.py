"""Short-lived model metadata, never credentials or provider responses."""

import hashlib
import json
import time
from contextlib import suppress
from pathlib import Path

from pydantic import BaseModel, ValidationError

from ferrite import store
from ferrite.errors import FerriteError
from ferrite.models import Model, Provider

_LIFETIME = 24 * 60 * 60


class Snapshot(BaseModel, defer_build=True):
    saved: float
    models: list[Model]


def path(provider: Provider, url: str, scope: str) -> Path:
    digest = hashlib.sha256(json.dumps([url, scope]).encode()).hexdigest()
    return store.path("models") / f"{provider}-{digest}.json"


def read(file: Path, provider: Provider) -> list[Model]:
    try:
        snapshot = Snapshot.model_validate_json(file.read_bytes())
    except (OSError, ValidationError):
        return []
    if not 0 <= time.time() - snapshot.saved < _LIFETIME:
        return []
    for model in snapshot.models:
        if model.provider != provider or not model.efforts or not model.id:
            return []
    return snapshot.models


def save(file: Path, models: list[Model]) -> None:
    # A read-only config folder must not prevent a fresh listing from working.
    with suppress(OSError, FerriteError):
        store.write(file, Snapshot(saved=time.time(), models=models))
