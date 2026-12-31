"""The sheet to pick an earlier chat from."""

import time
from collections.abc import Callable
from pathlib import Path

from tern_sdk import Key, Node, ui

from ferrite import sessions
from ferrite.formats import short_age, short_path, short_size
from ferrite.tern.composer import Composer, chord


class Chats:
    def __init__(
        self,
        current: Path | None,
        *,
        on_open: Callable[[Path], object],
        on_close: Callable[[], object],
    ) -> None:
        self._chats = sessions.summaries(current=current)
        self._here = Path.cwd()
        self._everywhere = True
        self._query = Composer()
        self._marked = 0
        """The row of those that show."""
        self._deleting = False
        """Asking whether to delete the marked chat."""
        self._current = current
        """The chat already open."""
        self._on_open = on_open
        self._on_close = on_close

    @property
    def _shown(self) -> list[sessions.Summary]:
        folder = None if self._everywhere else self._here
        return sessions.search(self._chats, self._query.text, folder)

    def key(self, key: Key) -> None:
        last = max(len(self._shown) - 1, 0)
        marked = self._marked
        match chord(key):
            case "enter":
                self._confirm()
            case "escape" | "ctrl+c":
                self._close()
            case "tab":
                self._toggle_everywhere()
            case "ctrl+d":
                self._ask_delete()
            case "up":
                self._mark(marked - 1 if marked else last)
            case "down":
                self._mark(marked + 1 if marked < last else 0)
            case "page_up":
                self._mark(max(marked - 10, 0))
            case "page_down":
                self._mark(min(marked + 10, last))
            case _:
                before = self._query.text
                self._query.key(key)
                if self._query.text != before:
                    self._mark(0)

    def _mark(self, row: int) -> None:
        self._marked = row
        self._deleting = False

    def _open(self, row: int) -> None:
        if row < len(self._shown):
            self._on_open(self._shown[row].path)

    def _confirm(self) -> None:
        """Opens the marked one, or deletes it if that is the question."""
        if not self._deleting:
            self._open(self._marked)
            return
        chat = self._shown[self._marked]
        sessions.delete(chat.path)
        self._chats.remove(chat)
        self._mark(min(self._marked, max(len(self._shown) - 1, 0)))

    def _close(self) -> None:
        # The first time only takes back the question.
        if self._deleting:
            self._deleting = False
        else:
            self._on_close()

    def _toggle_everywhere(self) -> None:
        self._everywhere = not self._everywhere
        self._mark(0)

    def _ask_delete(self) -> None:
        shown = self._shown
        self._deleting = bool(shown) and shown[self._marked].path != self._current

    def _clear_search(self) -> None:
        self._query = Composer()
        self._mark(0)

    def view(self) -> Node:
        shown = self._shown
        columns: list[ui.PickerColumn] = [
            {"id": "folder", "format": "text", "priority": 3},
            {"id": "age", "format": "time", "priority": 2},
            {"id": "size", "format": "dim", "priority": 1},
        ]
        where = "all chats" if self._everywhere else f"chats in {short_path(self._here)}"
        other = "This folder" if self._everywhere else "All folders"
        current = [str(row) for row, chat in enumerate(shown) if chat.path == self._current]
        return ui.picker(
            key="resume",
            size="lg",
            preview="none",
            icon="history",
            noun="chats",
            query=self._query.text,
            cursor=self._query.cursor,
            placeholder=f"Search {where}…",
            columns=columns,
            items=[self._item(row, chat) for row, chat in enumerate(shown)],
            selected=str(self._marked),
            current=current,
            actions=[
                {"id": "delete", "label": "Delete", "keys": ["ctrl+d"]},
                {"id": "everywhere", "label": other, "keys": ["tab"]},
                {"id": "close", "label": "Close", "keys": ["esc"], "end": True},
                {"id": "open", "label": "Resume", "keys": ["enter"], "primary": True},
            ],
            confirm={"text": "Delete this chat for good?"} if self._deleting else None,
            on_select=lambda event: self._mark(int(event.item or 0)),
            on_activate=lambda event: self._open(int(event.item or 0)),
            on_action={
                "delete": lambda _: self._ask_delete(),
                "everywhere": lambda _: self._toggle_everywhere(),
                "close": lambda _: self._close(),
                "open": lambda _: self._confirm(),
                "clear": lambda _: self._clear_search(),
                "confirm": lambda _: self._confirm(),
                "cancel": lambda _: self._close(),
            },
        )

    def _item(self, row: int, chat: sessions.Summary) -> ui.PickerItem:
        facts = {
            "folder": short_path(chat.folder),
            "age": short_age(time.time() - chat.changed),
            "size": short_size(chat.size),
        }
        item: ui.PickerItem = {"id": str(row), "label": chat.title, "facts": facts}
        if chat.locked:
            item["icon"] = "lock"
            item["title"] = "Open in another Ferrite"
        return item
