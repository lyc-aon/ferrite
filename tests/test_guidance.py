"""Project instructions are local until approved and never part of a saved turn."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from conftest import STOP, Serve, events, make_model, text
from test_tui import running, until, write

from ferrite import cli, guidance
from ferrite.backends import Backends
from ferrite.chat import Chat, Prompt
from ferrite.models import Json, Provider


@pytest.fixture
def project(tmp_path: Path, config: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    config.mkdir(parents=True)
    (config / "AGENTS.md").write_text("personal rules")
    folder = tmp_path / "dev" / "my project"
    folder.mkdir(parents=True)
    (folder.parent / "AGENTS.md").write_text("parent rules")
    (folder / "AGENTS.md").write_text("project rules")
    (folder / "sub").mkdir()
    (folder / "sub" / "AGENTS.md").write_text("unrelated rules")
    monkeypatch.chdir(folder)
    return folder


@pytest.mark.parametrize("provider", [Provider.SERVER, Provider.CHATGPT, Provider.ANTHROPIC])
def test_discovery_order_trust_and_override(project: Path, provider: Provider):
    guides = guidance.discover()
    chat = Chat(model=make_model(provider=provider), guidance=guides, display="terminal rules")
    assert "personal rules" in chat.instructions and "terminal rules" in chat.instructions
    assert "project rules" not in chat.instructions and "parent rules" not in chat.instructions
    assert str(project / "AGENTS.md") in guides.report(brief=True)
    guides.approve()
    chat.guidance = guidance.discover()
    assert not chat.guidance.report(brief=True)
    body = chat.ask(Prompt(prompt="hello")).body
    system = str(body.get("instructions", body.get("system")))
    assert (
        system.index("personal rules")
        < system.index("parent rules")
        < system.index("project rules")
    )
    assert "unrelated rules" not in system
    assert system.count("project rules") == 1
    chat.system = "just this"
    assert chat.instructions == "just this"


def test_changed_files_are_not_silently_approved(project: Path):
    guides = guidance.discover()
    (project / "AGENTS.md").write_text("replacement")
    guides.approve()
    assert "project rules" in guides.prompt
    updated = guidance.discover()
    assert "parent rules" in updated.prompt and "replacement" not in updated.prompt
    assert "Not loaded" in updated.report()
    updated.approve(forget=True)
    assert "parent rules" not in guidance.discover().prompt


@pytest.mark.parametrize("provider", [Provider.SERVER, Provider.CHATGPT, Provider.ANTHROPIC])
def test_large_instructions_reach_model_in_full(project: Path, config: Path, provider: Provider):
    personal = "Personal rule.\n" * 1500
    parent = "Parent rule.\n" * 1600
    local = "Project rule.\n" * 10000 + "Final rule: café."
    (config / "AGENTS.md").write_text(personal)
    (project.parent / "AGENTS.md").write_text(parent)
    path = project / "AGENTS.md"
    path.write_text(local)

    guides = guidance.discover()
    assert not guides.problems and len(guides.files) == 3
    assert personal in guides.prompt and parent not in guides.prompt and local not in guides.prompt
    assert "136.7 KiB" in guides.report()
    guides.approve()
    model = make_model(provider=provider, context_len=272_000)
    chat = Chat(model=model, guidance=guidance.discover())
    assert "tokens" in chat.guidance.report()
    body = chat.ask(Prompt(prompt="hello")).body
    system = body.get("instructions", body.get("system"))
    if provider == Provider.ANTHROPIC:
        system = "\n".join(block["text"] for block in body["system"])
    assert isinstance(system, str)
    assert system.index(personal) < system.index(parent) < system.index(local)

    # A change beyond the old limit still invalidates the snapshot.
    path.write_text(local + "!")
    updated = guidance.discover()
    assert parent in updated.prompt and local not in updated.prompt


def test_large_pending_parent_cannot_crowd_out_approved_project(project: Path):
    guidance.discover().approve()
    (project.parent / "AGENTS.md").write_bytes(b"x" * (4 * 1024 * 1024))
    guides = guidance.discover()
    assert not guides.problems and len(guides.files) == 3
    assert "project rules" in guides.prompt and "xxxx" not in guides.prompt
    assert "Not loaded" in guides.report(brief=True)


def test_unsafe_and_oversized_files_are_skipped(project: Path):
    path = project / "AGENTS.md"
    path.write_bytes(b"\xff")
    assert guidance.discover().problems
    path.write_bytes(b"a" * (4 * 1024 * 1024 + 1))
    guides = guidance.discover()
    assert "4 MiB per-file" in guides.report()
    assert all(guide.path != path for guide in guides.files)
    path.unlink()
    path.symlink_to(project / "sub" / "AGENTS.md")
    guides = guidance.discover()
    assert "not a regular file" in guides.report()
    guides.approve()
    assert "unrelated rules" not in guides.prompt


def test_one_shot_uses_same_trust_and_keeps_stdout_clean(
    project: Path, serve: Serve, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    prompts: list[str] = []

    def reply(body: Json) -> str:
        prompts.append(body["system"])
        return events(text("ok"), STOP)

    @asynccontextmanager
    async def backends(url: str) -> AsyncGenerator[Backends]:
        yield serve(reply)

    monkeypatch.setattr(cli, "_backends", backends)
    assert cli.main(["hello"]) == 0
    output = capsys.readouterr()
    assert output.out == "ok\n" and "Not loaded" in output.err
    assert "personal rules" in prompts[0] and "project rules" not in prompts[0]
    guidance.discover().approve()
    assert cli.main(["hello"]) == 0
    assert "project rules" in prompts[1]
    assert cli.main(["--system", "custom", "hello"]) == 0
    assert prompts[2] == "custom"


async def test_commands_new_chat_and_resume(serve: Serve, project: Path):
    requests: list[Json] = []

    def reply(body: Json) -> str:
        requests.append(body)
        return events(text("hello"), STOP)

    async with running(serve(reply)) as (user, app, tui):
        assert app.notice and "/agents trust" in app.notice
        app.submit("/suggest")
        app.session.set_name("named", own=True)
        await write(user, tui, "/agents trust")
        assert app.notice and "Loaded" in app.notice
        await write(user, tui, "question")
        await until(user, lambda: not app.is_busy and bool(requests))
        assert "project rules" in requests[0]["system"]
        path = app.session.path
        assert path and "project rules" not in path.read_text()
        (project / "AGENTS.md").write_text("new rules")
        app.submit("/agents reload")
        assert "new rules" not in app.chat.instructions
        app.submit("/agents trust")
        assert "new rules" in app.chat.instructions
        app.submit("/new")
        assert "new rules" in app.chat.instructions
        (project / "AGENTS.md").unlink()
        app.open_chat(path)
        assert "parent rules" in app.chat.instructions and "new rules" not in app.chat.instructions
        app.submit("/agents forget")
        assert "parent rules" not in app.chat.instructions
        assert len(requests) == 1
