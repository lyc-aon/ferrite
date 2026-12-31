"""One page for the Python tool, on the project's Python (3.8+, like kernel.py).

This process owns only the tab it opened. It gets EOF even if the kernel is
killed, so it can close the tab. Neither scripts nor form data go in argv.
"""

from __future__ import annotations

import base64
import json
import os
import queue
import re
import socket
import sys
import threading
import time
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from importlib import import_module
from typing import Any


def _refs(node: dict[str, Any], label: str) -> Iterator[str]:
    if node.get("ref") and node.get("name") == label:
        yield node["ref"]
    for child in node.get("children", ()):
        yield from _refs(child, label)


class Tern:
    def __init__(self, path: str, owner: int, show: bool) -> None:
        self.path = path
        self.owner = owner
        self.show = show
        self.block: int | None = None

    def request(self, op: str, **args: Any) -> Any:
        # Tern's script protocol: little-endian length followed by UTF-8 JSON.
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(15)
            sock.connect(self.path)
            with sock.makefile("rb") as reader:

                def exchange(**message: Any) -> Any:
                    data = json.dumps(message).encode()
                    sock.sendall(len(data).to_bytes(4, "little") + data)
                    size = int.from_bytes(reader.read(4), "little")
                    if not 0 < size <= 256 << 20:
                        raise RuntimeError("Bad or missing reply from Tern")
                    return json.loads(reader.read(size))

                exchange(hello={})
                if self.block is not None:
                    args["block"] = self.block
                answer = exchange(id=1, browser=dict(op=op, **args))["browser"]
        if error := answer.get("error"):
            raise RuntimeError(error["message"])
        return answer["ok"]

    def goto(self, url: str) -> None:
        if self.block is None:
            # Opening about:blank first races its load against the real page.
            opened = self.request("open", owner=self.owner, url=url, show=self.show)
            self.block = opened["block"]
        else:
            self.request("goto", url=url)
        deadline = time.monotonic() + 15
        while (state := self.request("state"))["loading"]:
            if time.monotonic() >= deadline:
                raise TimeoutError("Page still loading")
            time.sleep(0.05)
        if state.get("error"):
            raise RuntimeError(state["error"])

    def snapshot(self) -> str:
        page = self.request("snapshot", format="text")
        more = f"\n[{page['more']} nodes omitted]" if page.get("more") else ""
        return f"{page['title']} · {page['url']}\n{page['text']}{more}"

    def act(self, action: str, target: str, **args: str) -> None:
        if not re.fullmatch(r"e\d+", target):
            matches = list(_refs(self.request("snapshot")["tree"], target))
            if len(matches) != 1:
                raise ValueError(f"{len(matches)} matches; use a ref like e1 from snapshot()")
            target = matches[0]
        self.request("act", action=action, ref=target, **args)

    def evaluate(self, function: str) -> Any:
        return self.request("eval", function=function).get("value")

    def screenshot(self) -> str:
        return self.request("capture")["data"]


class Headless:
    def __init__(self, page: Any) -> None:
        self.page = page
        page.set_default_timeout(15_000)

    def goto(self, url: str) -> None:
        self.page.goto(url)

    def snapshot(self) -> str:
        tree = self.page.locator("body").aria_snapshot()
        return f"{self.page.title()} · {self.page.url}\n{tree}"

    def act(self, action: str, target: str, **args: str) -> None:
        if action == "fill":
            self.page.get_by_label(target, exact=True).fill(args["text"])
        else:
            self.page.get_by_text(target, exact=True).click()

    def evaluate(self, function: str) -> Any:
        return self.page.evaluate(function)

    def screenshot(self) -> str:
        return base64.b64encode(self.page.screenshot()).decode()


def _headless_requests() -> Iterator[str]:
    # Playwright's evaluate can wait forever on a Promise. If Python disappears,
    # allow normal cleanup first, then break the driver's pipe so it shuts down.
    lines: queue.Queue[str] = queue.Queue()

    def listen() -> None:
        for line in sys.stdin:
            lines.put(line)
        lines.put("")
        time.sleep(0.5)
        os._exit(0)

    threading.Thread(target=listen, daemon=True).start()
    return iter(lines.get, "")


@contextmanager
def _open(show: bool) -> Generator[Tern | Headless]:
    path = os.environ.get("TERN_PANE_SOCKET")
    owner = os.environ.get("TERN_PANE")
    running = os.environ.get("FERRITE_BROWSER")
    if path and owner and not running:
        tab = Tern(path, int(owner), show)
        try:
            yield tab
        finally:
            if tab.block is not None:
                tab.request("close")
    else:
        try:
            playwright = import_module("playwright.sync_api")
        except ModuleNotFoundError:
            raise RuntimeError(
                "Outside Tern, install playwright>=1.49 in the project's Python and run "
                "python -m playwright install chromium --only-shell"
            ) from None
        with playwright.sync_playwright() as driver:
            if running:
                # Someone may be watching this one. Only the tab is ours to close.
                chrome = driver.chromium.connect_over_cdp(running)
                page = chrome.contexts[0].new_page()
                page.bring_to_front()
                yield Headless(page)
                page.close()
                return
            with driver.chromium.launch() as chrome:
                yield Headless(chrome.new_page())


def main() -> None:
    # The two ends speak one JSON line each way per operation.
    with _open(show=sys.argv[1] == "show") as page:
        actions = {
            "goto": page.goto,
            "snapshot": page.snapshot,
            "act": page.act,
            "evaluate": page.evaluate,
            "screenshot": page.screenshot,
        }
        lines = _headless_requests() if isinstance(page, Headless) else sys.stdin
        for line in lines:
            op, args = json.loads(line)
            try:
                result = actions[op](**args)
                print(json.dumps({"value": result}), flush=True)
            except Exception as error:
                print(json.dumps({"error": str(error)}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"error": str(error)}), flush=True)
