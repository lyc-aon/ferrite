import asyncio
import json
import os
import signal
import time
from pathlib import Path

import pytest
from conftest import make_model

from ferrite import tools
from ferrite.errors import FerriteError
from ferrite.jobs import Jobs
from ferrite.models import Call
from ferrite.python import Python
from ferrite.tools import Read, read


def test_long_files_come_in_parts_without_gaps(tmp_path: Path):
    file = tmp_path / "a.txt"
    file.write_text("\n".join(f"é line {number}" for number in range(1, 101)))
    whole = read(Read(path=str(file)), 50_000)
    assert whole.summary == "100 lines"
    parts, offset = "", 1
    while True:
        part = read(Read(path=str(file), offset=offset), 500).text
        assert len(part.encode()) < 600
        text, more, rest = part.partition("[")
        parts += text
        if not more:
            break
        offset = int(rest.rsplit(" ", 1)[1].removesuffix("]"))
    assert parts == whole.text

    some = read(Read(path=str(file), offset=99, limit=1), 500)
    assert some.summary == "lines 99–99 of 100"
    assert some.text.startswith("99: é line 99\n[")
    assert some.text.endswith("offset 100]")
    with pytest.raises(FerriteError, match="only 100 lines"):
        read(Read(path=str(file), offset=101), 500)


def test_odd_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    file = tmp_path / "a.txt"
    # One line longer than the room, and what is not text at all.
    file.write_text("é" * 1_000)
    cut = read(Read(path=str(file)), 501).text
    assert cut.endswith("[line cut]\n")
    assert len(cut.encode()) < 600
    file.write_bytes(b"\x7fELF\0\0")
    with pytest.raises(FerriteError, match="not text"):
        read(Read(path=str(file)), 500)
    file.write_text("")
    assert read(Read(path=str(file)), 500).summary == "empty"
    with pytest.raises(FerriteError, match="not a file"):
        read(Read(path="/dev/zero"), 500)
    (tmp_path / "sub").mkdir()
    assert read(Read(path=str(tmp_path)), 500).text == "a.txt  0 bytes\nsub/\n"
    monkeypatch.chdir(tmp_path)
    assert read(Read(path="."), 500).text == "a.txt  0 bytes\nsub/\n"


async def test_what_goes_wrong_is_told_to_the_model():
    calls = [
        Call(id="1", name="read", arguments='{"path": "/no/such"}'),
        Call(id="2", name="read", arguments="{}"),
        Call(id="3", name="nonsense", arguments="{}"),
    ]

    def ignore(index: int, text: str) -> None:
        pass

    running = tools.run(calls, make_model(), Jobs(), Python(), ignore)
    outputs = {index: output async for index, output in running}
    assert all(output.failed for output in outputs.values())
    assert "/no/such: No such file" in outputs[0].text
    assert "path: Field required" in outputs[1].text
    assert "no tool called nonsense" in outputs[2].text


def test_calls_are_described_whatever_the_model_wrote():
    assert tools.describe(Call(id="", name="bash", arguments='{"command": "ls"}')) == ("Run", "ls")
    assert tools.describe(Call(id="", name="job", arguments='{"id": 2}')) == ("Job", "2")
    assert tools.describe(Call(id="", name="job", arguments="{}")) == ("Jobs", "")
    code = {"code": "import os\n\n# Count them\nlen(os.listdir())\n"}
    counted = Call(id="", name="python", arguments=json.dumps(code))
    assert tools.describe(counted) == ("Python", "Count them …")
    assert tools.code(counted) == code["code"].strip()
    counted.arguments = '{"code": 1}'
    assert (tools.describe(counted), tools.code(counted)) == (("Python", '{"code": 1}'), "")
    for odd in ("{", "[]", '{"command": 1}'):
        assert tools.describe(Call(id="", name="bash", arguments=odd)) == ("Run", odd)


# Shell commands


async def bash(command: str, seconds: float = 120) -> tuple[str, str | None]:
    text, failure, _ = await Jobs().run(
        command, seconds=seconds, room=4_000, on_output=lambda _: None
    )
    return text, failure


def is_running(process: int) -> bool:
    try:
        os.kill(process, 0)
    except ProcessLookupError:
        return False
    return True


async def test_returns_output_and_how_it_ended():
    assert await bash("echo out; echo err >&2; echo more") == ("out\nerr\nmore\n", None)
    assert await bash("printf half; exit 3") == ("half\n[exit code 3]", "exit code 3")
    assert await bash("true") == ("[no output]", None)
    assert await bash(r"printf '1%%\r50%%\r100%%\n'") == ("100%\n", None)
    # Neither input nor a terminal to wait for.
    text, failure = await bash("cat; read -r x < /dev/tty", 5)
    assert failure
    assert "timed out" not in text


async def test_endless_output_keeps_its_ends():
    text, _ = await bash("seq 1 200000")
    assert len(text) < 4_200
    assert text.startswith("1\n2\n")
    assert text.endswith("\n199999\n200000\n")
    before, _, after = text.partition("\n[… ")
    assert all(line.isdigit() for line in before.splitlines())
    assert all(line.isdigit() for line in after.partition("…]\n")[2].splitlines())
    text, failure = await bash("yes", 1)
    assert text.endswith("\ny\n[timed out after 1 s]")
    assert failure


async def test_a_background_process_does_not_hold_it_up():
    began = time.monotonic()
    text, _ = await bash("sleep 30 & echo $!")
    assert time.monotonic() - began < 5
    assert is_running(int(text))
    os.kill(int(text), signal.SIGKILL)


async def test_stopping_takes_everything_along():
    live = ""

    def show(text: str) -> None:
        nonlocal live
        live = text

    # Ignores the polite signal, and so does its child.
    command = "trap '' TERM; sleep 30 & echo $!; wait; sleep 30"
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(1):
            await Jobs().run(command, seconds=120, room=4_000, on_output=show)
    assert is_running(int(live))
    await asyncio.sleep(2.5)
    assert not is_running(int(live))
