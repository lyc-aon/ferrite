"""The other side of `python.py`: runs what the model wrote in a process of its own.

It runs on whichever Python the project has, so it keeps to the standard library
and to what Python 3.8 knows."""

from __future__ import annotations

import ast
import base64
import json
import linecache
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import traceback
import types
import warnings
from contextlib import suppress
from pathlib import Path
from typing import Any

_folder = Path()
"""Where the pictures of the code that is running go."""


_web = True


class Page:
    """A tab opened by browser.open. Actions use exact labels or Tern refs like 'e1'."""

    def __init__(self, show: bool) -> None:
        if not _web:
            raise RuntimeError("Browser disabled by /settings")
        self._driver = subprocess.Popen(
            [sys.executable, Path(__file__).with_name("browser.py"), "show" if show else "hide"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # Survive the kernel's process group long enough to close the page on EOF.
            start_new_session=True,
        )

    def _call(self, op: str, **args: Any) -> Any:
        if not _web:
            raise RuntimeError("Browser disabled by /settings")
        source, sink = self._driver.stdout, self._driver.stdin
        assert source and sink
        if sink.closed:
            raise RuntimeError("Page closed")
        try:
            sink.write(json.dumps([op, args]).encode() + b"\n")
            sink.flush()
            line = source.readline()
        except BaseException:
            # Never mistake an interrupted operation's answer for the next one.
            self.close()
            raise
        if not line:
            self.close()
            raise RuntimeError("Browser stopped")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["value"]

    def goto(self, url: str) -> None:
        """Navigate this page to another URL."""
        self._call("goto", url=url)

    def snapshot(self) -> str:
        """Read the title, URL, page text and controls. Never inspect credential forms."""
        return self._call("snapshot")

    def click(self, target: str) -> None:
        """Click by exact text or a Tern ref from snapshot()."""
        self._call("act", action="click", target=target)

    def fill(self, target: str, text: str) -> None:
        """Fill a field by exact label or a Tern ref from snapshot()."""
        self._call("act", action="fill", target=target, text=text)

    def evaluate(self, function: str) -> Any:
        """Run a JavaScript function like '() => document.title' and return its JSON value."""
        return self._call("evaluate", function=function)

    def screenshot(self) -> None:
        """Show the current viewport to the model, even in the middle of a cell."""
        _next_picture().write_bytes(base64.b64decode(self._call("screenshot")))

    def close(self) -> None:
        """Close this page. Leaving the session also closes it."""
        source, sink = self._driver.stdout, self._driver.stdin
        assert source and sink
        if sink.closed:
            return
        with suppress(BrokenPipeError):
            sink.close()
        source.close()
        try:
            self._driver.wait(timeout=1)
        except subprocess.TimeoutExpired:
            # A cancelled navigation can still be finishing in Tern.
            threading.Thread(target=self._driver.wait, daemon=True).start()


class Browser:
    """Use browser.open(url) for interactive pages. See help(browser.open)."""

    @staticmethod
    def open(url: str = "about:blank", *, show: bool = True) -> Page:
        """Open a new Tern picture-in-picture (show=False hides it), headless elsewhere.

        Keep the returned page for later calls. Use page.snapshot(), page.click('Save'),
        page.fill('City', 'Rome'), page.evaluate('() => document.title'), page.screenshot(),
        page.goto(url) and page.close(). Never capture credential forms or secrets.
        """
        page = Page(show)
        try:
            page.goto(url)
        except BaseException:
            page.close()
            raise
        return page


def _next_picture() -> Path:
    return _folder / f"{len(list(_folder.iterdir())) + 1}.png"


def display(*values: Any) -> None:
    """Shows values to the model: pictures and charts as such, others as text."""
    for value in values:
        path = _next_picture()
        if _can(value, "savefig"):
            value.savefig(path, bbox_inches="tight")
            if pyplot := sys.modules.get("matplotlib.pyplot"):
                # It need not come again at the end.
                pyplot.close(getattr(value, "figure", value))
        elif _can(value, "_repr_png_") and (picture := value._repr_png_()):
            path.write_bytes(picture)
        else:
            print(value)


def _can(value: object, name: str) -> bool:
    # Asked of the type, as some objects claim to have any attribute.
    return hasattr(type(value), name)


def _show_charts() -> None:
    """Shows the charts that were drawn without being shown."""
    pyplot: Any = sys.modules.get("matplotlib.pyplot")
    for number in pyplot.get_fignums() if pyplot else ():
        display(pyplot.figure(number))


def _execute(code: str, name: str, scope: dict[str, Any]) -> None:
    tree: Any = compile(code, name, "exec", ast.PyCF_ONLY_AST, dont_inherit=True)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, name, "exec", dont_inherit=True), scope)
    if last:
        expression = ast.Expression(last.value)
        value = eval(compile(expression, name, "eval", dont_inherit=True), scope)
        if value is not None:
            display(value)
    _show_charts()


def _run(code: str, name: str, scope: dict[str, Any]) -> str | None:
    """Returns what went wrong, if anything did. The details are printed."""
    # For tracebacks to quote it.
    linecache.cache[name] = (len(code), None, code.splitlines(True), name)
    try:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            _execute(code, name, scope)
        finally:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
    except SystemExit as error:
        if not error.code:
            return None
        status = error.code if isinstance(error.code, int) else 1
        if status != error.code:
            print(error.code, file=sys.stderr)
        print(f"[exit code {status}]", file=sys.stderr)
        return f"exit code {status}"
    except BaseException as error:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        trace = error.__traceback__
        while trace and trace.tb_frame.f_code.co_filename == __file__:
            trace = trace.tb_next
        traceback.print_exception(type(error), error, trace)
        return type(error).__name__
    return None


def _listen(channel: Any, requests: queue.Queue[dict[str, Any]]) -> None:
    for line in channel:
        requests.put(json.loads(line))
    # Ferrite is gone, perhaps without a chance to say so.
    os.killpg(0, signal.SIGKILL)


def main() -> None:
    global _folder, _web
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Imports look in the working directory, not next to this file.
    sys.path[0] = ""
    out, err = sys.stdout, sys.stderr
    streams: tuple[Any, Any] = out, err
    for stream in streams:
        stream.reconfigure(encoding="utf-8", errors="backslashreplace", line_buffering=True)
    warnings.filterwarnings("ignore", message=".*is non-interactive")
    # Classes and the like expect to find the module they were made in.
    scope = sys.modules["__main__"] = types.ModuleType("__main__")
    scope.__dict__.update(display=display, browser=Browser())

    connection = socket.socket(fileno=int(sys.argv[1]))
    connection.set_inheritable(False)
    channel = connection.makefile("rw", encoding="utf-8")
    requests: queue.Queue[dict[str, Any]] = queue.Queue()
    threading.Thread(target=_listen, args=(channel, requests), daemon=True).start()

    def reply(**answer: Any) -> None:
        channel.write(json.dumps(answer) + "\n")
        channel.flush()

    reply(about=f"Python {sys.version.split()[0]}, {sys.executable}")
    count = 0
    while True:
        request = requests.get()
        count += 1
        _folder = Path(request["folder"])
        _web = request["web"]
        # The last code may have put something else there.
        sys.stdout, sys.stderr = out, err
        failure = _run(request["code"], f"code {count}", scope.__dict__)
        out.flush()
        err.flush()
        reply(failure=failure)


if __name__ == "__main__":
    main()
