"""The Python session."""

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import STOP, Serve, call, events, text
from test_edits import use
from test_jobs import gone, pid
from test_tools import is_running
from test_tui import running, until, write

from ferrite import python as python_module
from ferrite.backends import anthropic
from ferrite.models import Call, Json, Output, ToolResult
from ferrite.python import Python


async def run(
    python: Python, code: str, *, seconds: int | None = None, fresh: bool = False
) -> Output:
    return await use("python", python=python, code=code, timeout=seconds, fresh=fresh)


@pytest.fixture
async def python(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VIRTUAL_ENV", sys.prefix)
    session = Python()
    yield session
    session.stop()


async def test_the_next_code_can_use_what_the_last_defined(python: Python):
    first = await run(
        python, "import math\ndef double(x):\n    return 2 * x\nprint('é', flush=True)"
    )
    assert not first.failed
    news, _, output = first.text.partition("\n")
    assert news.startswith("[new session: Python 3.") and news.endswith(f"{sys.prefix}/bin/python]")
    assert output == "é\n"
    assert (await run(python, "double(math.floor(4.5))")).text == "8\n"
    assert (await run(python, "x = double(1)")).text == "[no output]"
    # What a shell command prints too, and in order.
    mixed = "import os, sys\nprint(1)\nos.system('echo 2')\nprint(3, file=sys.stderr)\nx + 2"
    assert (await run(python, mixed)).text == "1\n2\n3\n4\n"
    fresh = await run(python, "'x' in globals()", fresh=True)
    assert fresh.text.startswith("[new session")
    assert fresh.text.endswith("]\nFalse\n")


async def test_mistakes_are_explained_and_change_nothing_else(python: Python):
    await run(python, "def half(x):\n    y = 1\n    return x / 0")
    failed = await run(python, "z = 5\nhalf(z)")
    assert (failed.failed, failed.summary) == (True, "ZeroDivisionError")
    assert 'File "code 2", line 2' in failed.text
    assert "return x / 0" in failed.text
    assert "kernel.py" not in failed.text
    wrong = await run(python, "z = 6\nif z")
    assert wrong.summary == "SyntaxError"
    assert "kernel.py" not in wrong.text
    assert (await run(python, "z")).text == "5\n"
    # No one is there to answer.
    assert (await run(python, "input()")).summary == "EOFError"
    assert not (await run(python, "import sys\nsys.exit()")).failed
    left = await run(python, "sys.exit('no luck')")
    assert (left.summary, left.text) == ("exit code 1", "no luck\n[exit code 1]\n")
    assert (await run(python, "z")).text == "5\n"


async def test_code_that_takes_too_long_is_stopped_but_nothing_lost(python: Python):
    code = "import time\nkept = 1\nprint('on it')\ntime.sleep(60)"
    began = time.monotonic()
    late = await run(python, code, seconds=1)
    assert time.monotonic() - began < 4
    assert late.summary == "timed out after 1 s"
    assert "on it\n" in late.text
    assert late.text.endswith("[timed out after 1 s; the variables are still there]")
    assert (await run(python, "kept")).text == "1\n"


async def test_code_that_does_not_listen_is_ended(python: Python, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(python_module, "_PATIENCE", 0.5)
    late = await run(python, "sum(range(10**12))", seconds=1)
    assert late.text.endswith(
        "[timed out after 1 s; the session is over and its variables are gone]"
    )
    assert (await run(python, "1")).text.startswith("[new session")


async def test_a_crash_is_noticed(python: Python):
    crashed = await run(python, "import os\nprint('bye')\nos.kill(os.getpid(), 11)")
    assert crashed.summary == "Python ended: killed by signal 11"
    assert "bye\n[Python ended: killed by signal 11; the session is over" in crashed.text
    assert (await run(python, "import os, threading\n1")).text.endswith("]\n1\n")
    # Between two pieces of code as well.
    await run(python, "threading.Timer(0.1, os._exit, (0,)).start()")
    await asyncio.sleep(0.4)
    assert (await run(python, "2")).text.startswith("[new session")


async def test_the_user_can_stop_code(python: Python):
    await run(python, "import subprocess\nkept = 1")
    live = asyncio.create_task(run(python, "print(1)\nsubprocess.run('sleep 60', shell=True)"))
    await asyncio.sleep(0.4)
    live.cancel()
    with pytest.raises(asyncio.CancelledError):
        await live
    # At once, and nothing of the last output is left.
    assert (await run(python, "kept")).text == "1\n"

    # Leaving the chat right after.
    live = asyncio.create_task(run(python, "subprocess.run('sleep 60', shell=True)"))
    await asyncio.sleep(0.2)
    live.cancel()
    with pytest.raises(asyncio.CancelledError):
        await live
    python.stop()
    assert (await run(python, "2")).text.endswith("]\n2\n")


async def test_ending_takes_everything_along(python: Python):
    started = await run(
        python,
        "import os, subprocess\nprint('pid', os.getpid())",
    )
    child = await run(python, "print('pid', subprocess.Popen(['sleep', '60']).pid)")
    processes = pid(started.text), pid(child.text)
    assert all(map(is_running, processes))
    python.stop()
    for process in processes:
        assert await gone(process)


async def test_it_does_not_outlive_ferrite(tmp_path: Path):
    """Even if that is killed while code runs."""
    script = """
import asyncio, os
from ferrite.python import Python
code = "import os, time\\nprint('pid', os.getpid())\\ntime.sleep(60)"
show = lambda text: print(text, flush=True)
asyncio.run(Python().run(code, seconds=60, room=4000, fresh=False, on_output=show))
"""
    ferrite = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    assert ferrite.stdout
    process = pid(ferrite.stdout.readline())
    assert is_running(process)
    ferrite.kill()
    ferrite.wait()
    ferrite.stdout.close()
    assert await gone(process)


async def test_long_output_and_what_is_printed_later(python: Python):
    long = await run(python, "for i in range(200_000): print(i)")
    assert len(long.text) < 26_000
    assert "bytes left out" in long.text
    assert long.text.endswith("\n199999\n")
    endless = "import threading\ndef f():\n    while True: print('x' * 999)"
    began = time.monotonic()
    await run(python, endless + "\nthreading.Thread(target=f, daemon=True).start()")
    assert "x" in (await run(python, "import time; time.sleep(0.2)")).text
    assert time.monotonic() - began < 5


async def test_it_shows_pictures(python: Python):
    draw = "from PIL import Image\nred = Image.new('RGB', (30, 20), 'red')\n"
    one = await run(python, draw + "print('here')\nred")
    assert one.summary == "1 picture"
    assert one.text.endswith("here\n[picture: 30×20]")
    assert one.files[0].images
    # The model gets both.
    made = Call(id="1", name="python", arguments="{}", output=one)
    [message] = anthropic.messages([ToolResult(made, one.files)])
    printed, picture = message["content"][0]["content"]
    assert printed["text"] == one.text
    assert picture["type"] == "image"
    many = await run(python, "for i in range(1, 11): display(red.resize((i, 1)))")
    assert many.summary == "8 pictures"
    assert [file.detail for file in many.files] == [f"{i}×1" for i in range(1, 9)]
    assert many.text.endswith("[2 more left out]")


async def test_it_picks_the_python_of_the_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setenv("SOME_API_KEY", "secret")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "web.py").write_text("mine = True\n")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", ".venv"], check=True)
    python = Python()
    code = "import os, shutil, web\nprint(web.mine, 'SOME_API_KEY' in os.environ)\n"
    try:
        found = (await run(python, code + "shutil.which('python')")).text
        folder = tmp_path / ".venv" / "bin"
        assert found.split("\n")[1:] == ["True False", str(folder / "python"), ""]
        assert f"{folder}/python]" in found
        # One that does not work is passed over.
        (folder / "python").unlink()
        (folder / "python").write_text("#!/bin/sh\nexit 1\n")
        (folder / "python").chmod(0o755)
        other = (await run(python, "1", fresh=True)).text
        assert other.endswith("]\n1\n")
        assert str(folder) not in other
    finally:
        python.stop()


async def test_esc_keeps_the_session_and_leaving_the_chat_ends_it(serve: Serve, python: Python):
    def answer(body: Json) -> str:
        last = body["messages"][-1]["content"][-1]
        if last["type"] == "tool_result":
            return events(text("Done."), STOP)
        return events(*call("c", "python", {"code": last["text"]}), STOP)

    async with running(serve(answer)) as (user, app, tui):
        app.submit("/suggest")
        app.session.set_name("named", own=True)
        await write(user, tui, "import os, time; kept = os.getpid(); print('pid', kept)")
        await until(user, lambda: not app.is_busy and len(app.chat.turns) == 2)
        process = pid(app.chat.turns[0].calls[0].result)
        await write(user, tui, "print('zzz'); time.sleep(60)")
        await until(user, lambda: any("zzz" in c.live for c in app.chat.turns[-1].calls))
        await user.press("escape")
        await until(user, lambda: not app.is_busy)
        await write(user, tui, "print('still', kept)")
        await until(user, lambda: not app.is_busy and len(app.chat.turns) == 5)
        assert app.chat.turns[-2].calls[0].result == f"still {process}\n"
        app.submit("/new")
        assert await gone(process)
