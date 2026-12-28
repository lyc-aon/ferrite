"""The other side of `python.py`: runs what the model wrote in a process of its own.

It runs on whichever Python the project has, so it keeps to the standard library
and to what Python 3.8 knows."""

from __future__ import annotations

import ast
import json
import linecache
import os
import queue
import signal
import socket
import sys
import threading
import traceback
import types
import warnings
from pathlib import Path
from typing import Any

_folder = Path()
"""Where the pictures of the code that is running go."""


def display(*values: Any) -> None:
    """Shows values to the model: pictures and charts as such, others as text."""
    for value in values:
        path = _folder / f"{len(list(_folder.iterdir())) + 1}.png"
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


def _listen(channel: Any, requests: queue.Queue[dict[str, str]]) -> None:
    for line in channel:
        requests.put(json.loads(line))
    # Ferrite is gone, perhaps without a chance to say so.
    os.killpg(0, signal.SIGKILL)


def main() -> None:
    global _folder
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
    scope.__dict__["display"] = display

    connection = socket.socket(fileno=int(sys.argv[1]))
    connection.set_inheritable(False)
    channel = connection.makefile("rw", encoding="utf-8")
    requests: queue.Queue[dict[str, str]] = queue.Queue()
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
        # The last code may have put something else there.
        sys.stdout, sys.stderr = out, err
        failure = _run(request["code"], f"code {count}", scope.__dict__)
        out.flush()
        err.flush()
        reply(failure=failure)


if __name__ == "__main__":
    main()
