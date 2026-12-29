"""The message picker. A single click previews; activation restores the draft."""

from collections.abc import Callable

from tern_sdk import Key, Node, span, ui

from ferrite import rewind
from ferrite.tern.composer import Composer, chord


class Rewind:
    def __init__(
        self,
        messages: list[rewind.Message],
        on_pick: Callable[[rewind.Message], object],
        on_close: Callable[[], object],
    ) -> None:
        self._messages = messages
        self._shown = messages
        self._query = Composer()
        self._marked = 0
        self._on_pick = on_pick
        self._on_close = on_close

    def key(self, key: Key) -> None:
        count = len(self._shown)
        match chord(key):
            case "enter":
                self._pick()
            case "escape" | "ctrl+c":
                self._on_close()
            case "up" | "down" if count:
                self._marked = (self._marked + (1 if key.name == "down" else -1)) % count
            case "page_up":
                self._marked = max(0, self._marked - 10)
            case "page_down" if count:
                self._marked = min(count - 1, self._marked + 10)
            case _:
                before = self._query.text
                self._query.key(key)
                if self._query.text != before:
                    self._filter()

    def _filter(self) -> None:
        self._shown = rewind.search(self._messages, self._query.text)
        self._marked = 0

    def _clear(self) -> None:
        self._query.clear()
        self._filter()

    def _select(self, item: str | None, *, activate: bool = False) -> None:
        for row, message in enumerate(self._shown):
            if str(message.index) == item:
                self._marked = row
                if activate:
                    self._pick()
                return

    def _pick(self) -> None:
        if self._shown:
            self._on_close()
            self._on_pick(self._shown[self._marked])

    def view(self) -> Node:
        marked = self._shown[self._marked] if self._shown else None
        query = self._query.text
        return ui.picker(
            ui.col(
                ui.text([span(marked.heading, "strong")]),
                ui.text(marked.preview(query), wrap="word"),
                ui.text([span("Just before", "strong")]),
                ui.text(marked.before, tone="muted", wrap="word"),
                gap="sm",
            )
            if marked
            else None,
            key="rewind",
            title="Rewind",
            subtitle="Edit in a new chat · files stay as they are",
            size="lg",
            preview="side",
            tap="select",
            icon="history",
            noun="messages",
            placeholder=rewind.SEARCH,
            query=query,
            cursor=self._query.cursor,
            empty="No matching messages",
            items=[
                {
                    "id": str(m.index),
                    "label": [
                        span(f"#{m.number} ", "muted"),
                        span(m.label(query)),
                        span(m.hint, "muted"),
                    ],
                }
                for m in self._shown
            ],
            selected=str(marked.index) if marked else None,
            actions=[
                {"id": "close", "label": "Cancel", "keys": ["esc"], "end": True},
                {"id": "edit", "label": "Edit in new chat", "keys": ["enter"], "primary": True},
            ],
            on_select=lambda event: self._select(event.item),
            on_activate=lambda event: self._select(event.item, activate=True),
            on_action={
                "edit": lambda _: self._pick(),
                "clear": lambda _: self._clear(),
                "close": lambda _: self._on_close(),
            },
        )
