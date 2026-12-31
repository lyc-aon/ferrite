"""Profiles: a role, settings, tools and chats of their own, but the same sign-ins."""

from pathlib import Path

import pytest

from ferrite import guidance, preferences, sessions, store
from ferrite.mcp_client import Hub
from ferrite.models import Effort
from ferrite.preferences import Settings


@pytest.fixture
def tester(config: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = config / "profiles" / "tester"
    folder.mkdir(parents=True)
    (config / "AGENTS.md").write_text("Speak plainly.")
    (folder / "AGENTS.md").write_text("You test what others build.")
    store.write(config / "settings.json", Settings(effort=Effort.LOW, compact=60))
    monkeypatch.setattr(store, "_profile", "")
    store.use_profile("tester")
    return folder


def test_the_role_comes_after_personal_instructions(tester: Path):
    prompt = guidance.discover().prompt
    assert prompt.index("Speak plainly.") < prompt.index("You test what others build.")


def test_settings_start_as_the_users_and_then_go_their_own_way(tester: Path, config: Path):
    assert preferences.load().effort == Effort.LOW
    preferences.remember(effort=Effort.MAX)
    assert preferences.load() == Settings(effort=Effort.MAX, compact=60)
    assert store.read(config / "settings.json", Settings).effort == Effort.LOW


def test_chats_and_tools_are_its_own_but_not_sign_ins(tester: Path, config: Path):
    (tester / "mcp.json").write_text('{"mcpServers": {"team": {"url": "http://127.0.0.1:1/x"}}}')
    assert list(Hub(lambda: None).servers) == ["team"]
    assert store.path("anthropic.json") == config / "anthropic.json"
    assert store.own("sessions") == tester / "sessions"
    assert not sessions.summaries() and (tester / "sessions").is_dir()
    assert not (config / "sessions").exists()
