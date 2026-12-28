"""Changing files."""

import json
from pathlib import Path

import pytest
from conftest import STOP, Serve, call, events, make_model, text
from test_tui import running, until, write
from textual.widgets import Static

from ferrite import tools
from ferrite.edits import edit
from ferrite.errors import FerriteError
from ferrite.jobs import Jobs
from ferrite.models import Call, Json, Output
from ferrite.python import Python


async def use(
    name: str, jobs: Jobs | None = None, python: Python | None = None, **arguments: object
) -> Output:
    """Runs one tool as the model would."""
    calls = [Call(id="1", name=name, arguments=json.dumps(arguments))]

    def ignore(index: int, text: str) -> None:
        pass

    running = tools.run(calls, make_model(), jobs or Jobs(), python or Python(), ignore)
    [output] = [each async for _, each in running]
    return output


async def test_edit_changes_only_what_it_should(tmp_path: Path):
    file = tmp_path / "a.py"
    file.write_text("one\n  two é\nthree\n")
    file.chmod(0o755)
    link = tmp_path / "link.py"
    link.symlink_to(file)
    done = await use("edit", path=str(link), old="  two é\n", new="  2\n  2½\n")
    assert file.read_text() == "one\n  2\n  2½\nthree\n"
    assert link.is_symlink()
    assert file.stat().st_mode & 0o777 == 0o755
    assert (done.failed, done.summary) == (False, "+2 −1")
    assert "line 2" in done.text
    assert done.diff.split("\n")[2:] == [
        "@@ -1,3 +1,4 @@",
        " one",
        "-  two é",
        "+  2",
        "+  2½",
        " three",
    ]


async def test_edit_wants_one_clear_place(tmp_path: Path):
    file = tmp_path / "a.txt"
    before = "x = 1\ny = 2\nx = 1\n"
    file.write_text(before)
    twice = await use("edit", path=str(file), old="x = 1", new="x = 3")
    assert twice.failed
    assert "2 times, at lines 1, 3" in twice.text
    gone = await use("edit", path=str(file), old="1: x = 1", new="x = 3")
    assert gone.failed
    assert "not in" in gone.text
    for old, new in (("", "a"), ("y", "y")):
        assert (await use("edit", path=str(file), old=old, new=new)).failed
    assert file.read_text() == before
    every = await use("edit", path=str(file), old="x = 1", new="x = 3", all=True)
    assert file.read_text() == "x = 3\ny = 2\nx = 3\n"
    assert "lines 1, 3" in every.text

    assert "No such file" in (await use("edit", path=str(tmp_path / "b"), old="a", new="b")).text
    assert "not a file" in (await use("edit", path=str(tmp_path), old="a", new="b")).text


def test_edit_keeps_line_breaks_and_refuses_what_is_not_text(tmp_path: Path):
    file = tmp_path / "a.txt"
    file.write_bytes(b"one\r\ntwo\r\nthree")
    change = edit(file, "one\ntwo", "1\n2")
    assert file.read_bytes() == b"1\r\n2\r\nthree"
    assert "\r" not in change.diff
    file.write_bytes(b"caf\xe9")
    with pytest.raises(FerriteError, match="UTF-8"):
        edit(file, "caf", "tea")
    assert file.read_bytes() == b"caf\xe9"


async def test_the_diff_shows_without_unfolding(serve: Serve, tmp_path: Path):
    file = tmp_path / "a.txt"
    file.write_text("before\n")

    def answer(body: Json) -> str:
        if body["messages"][-1]["content"][-1]["type"] == "tool_result":
            return events(text("Done."), STOP)
        change = {"path": str(file), "old": "before", "new": "after"}
        return events(*call("c", "edit", change), STOP)

    async with running(serve(answer)) as (user, app, tui):
        app.submit("/suggest")
        await write(user, tui, "go")
        await until(user, lambda: not app.is_busy and bool(tui.query(".output")))
        shown = str(tui.query_one(".output", Static).render())
        assert shown == "1 - before\n1 + after"
        assert file.read_text() == "after\n"


async def test_write_makes_and_replaces_files(tmp_path: Path):
    file = tmp_path / "new" / "folder" / "a.sh"
    made = await use("write", path=str(file), content="echo é\r\n")
    assert file.read_bytes() == "echo é\r\n".encode()
    assert (made.failed, made.summary) == (False, "+1 −0")
    assert made.text.startswith("Made")
    file.chmod(0o755)
    replaced = await use("write", path=str(file), content="")
    assert file.read_bytes() == b""
    assert file.stat().st_mode & 0o777 == 0o755
    assert (replaced.text.split()[0], replaced.summary) == ("Replaced", "+0 −1")
    assert (await use("write", path=str(file), content="")).summary == "no change"

    assert "not a file" in (await use("write", path=str(tmp_path), content="x")).text
    # Replacing what cannot be shown as text would lose it unseen.
    file.write_bytes(b"\xff\xfe\x00")
    assert (await use("write", path=str(file), content="x")).failed
    assert file.read_bytes() == b"\xff\xfe\x00"
    assert (await use("write", path=str(file / "below"), content="x")).failed


async def test_a_huge_diff_is_cut_for_the_user_only(tmp_path: Path):
    file = tmp_path / "a.txt"
    content = "line\n" * 5_000
    done = await use("write", path=str(file), content=content)
    assert file.read_text() == content
    assert done.summary == "+5000 −0"
    assert len(done.diff.split("\n")) == 1_001
    assert done.diff.endswith("more lines]")
    assert len(done.text) < 500
