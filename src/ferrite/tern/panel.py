"""A native picker for preferences, kept open while values change."""

from collections.abc import Callable

from tern_sdk import Key, Node, ui

from ferrite.preferences import Panel
from ferrite.tern.composer import chord


class Controls:
    def __init__(self, panel: Panel, close: Callable[[], None]) -> None:
        self.panel = panel
        self.close = close
        self.marked = 0

    def key(self, key: Key) -> None:
        match chord(key):
            case "escape" | "ctrl+c":
                self.close()
            case "up" | "down":
                self.marked = (self.marked + (1 if key.name == "down" else -1)) % len(
                    self.panel.rows()
                )
            case "enter" | "right" | "left" | "space":
                self.activate(self.marked, -1 if key.name == "left" else 1)
            case _:
                pass

    def activate(self, index: int, step: int = 1) -> None:
        self.marked = index
        rows = self.panel.rows()
        if not 0 <= index < len(rows):
            return
        row = rows[index]
        if row.change:
            row.change(step)
        elif row.open:
            self.close()
            row.open()

    def view(self) -> Node:
        rows = self.panel.rows()
        self.marked = min(self.marked, len(rows) - 1)
        return ui.picker(
            key="preferences",
            size="md",
            icon="sliders",
            preview="none",
            title=self.panel.title,
            subtitle="← → change · Enter select · Esc done",
            columns=[{"id": "value", "format": "text", "priority": 1}],
            items=[
                {"id": str(i), "label": row.label, "facts": {"value": row.value}}
                for i, row in enumerate(rows)
            ],
            selected=str(self.marked),
            actions=[
                {"id": "close", "label": "Done", "keys": ["esc"], "end": True},
                {"id": "change", "label": "Change", "keys": ["enter"], "primary": True},
            ],
            on_select=lambda event: setattr(self, "marked", int(event.item or 0)),
            on_activate=lambda event: self.activate(int(event.item or 0)),
            on_action={
                "change": lambda _: self.activate(self.marked),
                "close": lambda _: self.close(),
            },
        )
