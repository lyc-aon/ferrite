"""Project instructions load automatically and never become part of a saved turn."""

import json
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryFile

import pytest
from conftest import STOP, Serve, events, make_model, text
from test_tui import running, until, write

from ferrite import cli, guidance, sessions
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
def test_automatic_discovery_order_and_override(project: Path, provider: Provider):
    guides = guidance.discover()
    chat = Chat(model=make_model(provider=provider), guidance=guides, display="terminal rules")
    assert "personal rules" in chat.instructions and "terminal rules" in chat.instructions
    assert str(project / "AGENTS.md") in guides.report()
    assert not guides.report(brief=True)
    body = chat.ask(Prompt(prompt="hello")).body
    system = str(body.get("system") or body["input"][0]["content"])
    assert (
        system.index("personal rules")
        < system.index("parent rules")
        < system.index("project rules")
    )
    assert "unrelated rules" not in system
    assert system.count("project rules") == 1
    chat.system = "just this"
    assert chat.instructions == "just this"


def test_changes_load_on_next_discovery_even_with_old_trust_file(project: Path, config: Path):
    (config / "trusted-agents.json").write_text("invalid old data")
    guides = guidance.discover()
    (project / "AGENTS.md").write_text("replacement")
    assert "project rules" in guides.prompt
    updated = guidance.discover()
    assert "parent rules" in updated.prompt and "replacement" in updated.prompt
    assert "project rules" not in updated.prompt and not updated.problems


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
    assert personal in guides.prompt and parent in guides.prompt and local in guides.prompt
    assert "136.7 KiB" in guides.report()
    model = make_model(provider=provider, context_len=272_000)
    chat = Chat(model=model, guidance=guidance.discover())
    assert "tokens" in chat.guidance.report()
    body = chat.ask(Prompt(prompt="hello")).body
    system = body.get("system") or body["input"][0]["content"]
    if provider == Provider.ANTHROPIC:
        system = "\n".join(block["text"] for block in body["system"])
    assert isinstance(system, str)
    assert system.index(personal) < system.index(parent) < system.index(local)

    path.write_text(local + "!")
    assert local + "!" in guidance.discover().prompt


def test_large_parent_does_not_crowd_out_project(project: Path):
    (project.parent / "AGENTS.md").write_bytes(b"x" * (4 * 1024 * 1024))
    guides = guidance.discover()
    assert not guides.problems and len(guides.files) == 3
    assert "project rules" in guides.prompt and "xxxx" in guides.prompt
    assert not guides.report(brief=True)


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
    assert "unrelated rules" not in guides.prompt


def test_one_shot_loads_automatically_and_keeps_stdout_clean(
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
    assert output.out == "ok\n" and not output.err
    assert "personal rules" in prompts[0] and "project rules" in prompts[0]
    assert cli.main(["--system", "custom", "hello"]) == 0
    assert prompts[1] == "custom"


def test_what_is_piped_in_goes_with_the_question(
    serve: Serve, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    asked: list[str] = []

    def reply(body: Json) -> str:
        asked.append(body["messages"][-1]["content"][-1]["text"])
        return events(text("ok"), STOP)

    @asynccontextmanager
    async def backends(url: str) -> AsyncGenerator[Backends]:
        yield serve(reply)

    def run(data: bytes, *args: str) -> int:
        with TemporaryFile() as file:
            file.write(data)
            file.seek(0)
            saved = os.dup(0)
            os.dup2(file.fileno(), 0)
            try:
                return cli.main(list(args))
            finally:
                os.dup2(saved, 0)
                os.close(saved)

    monkeypatch.setattr(cli, "_backends", backends)
    assert run(b"  a caf\xc3\xa9\n", "Review", "this") == 0
    assert run(b"What is 1+1?\n") == 0
    # Nothing in it, as from a script that runs without a terminal.
    assert run(b" \n", "hello") == 0
    assert asked == [
        "<stdin>\n  a caf\u00e9\n</stdin>\n\nReview this",
        "What is 1+1?",
        "hello",
    ]
    assert run(b"\x89PNG\0", "What is it?") == run(b"a" * 4_000_001, "Sum it up") == 1
    errors = capsys.readouterr().err
    assert "not text" in errors and "over 4 MB" in errors and len(asked) == 3


def test_a_question_can_go_on_with_the_last_chat(
    serve: Serve,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    bodies: list[Json] = []

    def reply(body: Json) -> str:
        bodies.append(body)
        return events(text(f"answer {len(bodies)}"), STOP)

    @asynccontextmanager
    async def backends(url: str) -> AsyncGenerator[Backends]:
        yield serve(reply)

    monkeypatch.setattr(cli, "_backends", backends)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["-c", "hello"]) == 1
    assert "no earlier chat" in capsys.readouterr().err and not bodies

    assert cli.main(["first"]) == 0
    assert cli.main(["-c", "second"]) == 0
    sent = json.dumps(bodies[1]["messages"])
    assert "first" in sent and "answer 1" in sent and "second" in sent
    (chat,) = sessions.summaries()
    assert [turn.prompt for turn in sessions.load(chat.path).turns] == ["first", "second"]

    # Another question is another chat, and the window finds both.
    assert cli.main(["third"]) == 0
    assert "first" not in json.dumps(bodies[2]["messages"])
    assert len(sessions.summaries()) == 2
    assert cli.main(["-r", "hello"]) == 1 and len(bodies) == 3

    # Not while it is open elsewhere.
    path = sessions.last()
    assert path
    held = sessions.load(path)
    assert cli.main(["-c", "more"]) == 1
    assert "open in another ferrite" in capsys.readouterr().err and len(bodies) == 3
    held.session.close()


async def test_commands_new_chat_and_resume(serve: Serve, project: Path):
    requests: list[Json] = []

    def reply(body: Json) -> str:
        requests.append(body)
        return events(text("hello"), STOP)

    async with running(serve(reply)) as (user, app, tui):
        assert not app.notice and "project rules" in app.chat.instructions
        app.submit("/suggest")
        app.session.set_name("named", own=True)
        await write(user, tui, "/agents")
        assert app.notice and "Loaded" in app.notice
        await write(user, tui, "question")
        await until(user, lambda: not app.is_busy and bool(requests))
        assert "project rules" in requests[0]["system"]
        path = app.session.path
        assert path and "project rules" not in path.read_text()
        (project / "AGENTS.md").write_text("new rules")
        assert "new rules" not in app.chat.instructions
        app.submit("/agents reload")
        assert "new rules" in app.chat.instructions
        app.submit("/new")
        assert "new rules" in app.chat.instructions
        (project / "AGENTS.md").unlink()
        app.open_chat(path)
        assert "parent rules" in app.chat.instructions and "new rules" not in app.chat.instructions
        assert len(requests) == 1
