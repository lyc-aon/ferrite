"""The window that takes an API key. Tern only ever gets dots."""

from collections.abc import Callable

from tern_sdk import Key, Node, ui
from tern_sdk.ui import span

from ferrite.keys import KeyService
from ferrite.tern.composer import chord


class KeyWindow:
    def __init__(
        self, service: KeyService, save: Callable[[str], object], close: Callable[[], None]
    ) -> None:
        self._service = service
        self._save = save
        self._close = close
        self._text = ""

    def key(self, key: Key) -> None:
        match chord(key):
            case "escape" | "ctrl+c":
                self._close()
            case "enter":
                self._submit()
            case "backspace":
                self._text = self._text[:-1]
            case "ctrl+u" | "meta+backspace":
                self._text = ""
            case _ if key.text and not (key.ctrl or key.alt or key.meta):
                self._text += key.text.strip()
            case _:
                pass

    def _submit(self) -> None:
        if self._text:
            self._close()
            self._save(self._text)

    def view(self) -> Node:
        dots = "•" * len(self._text)
        return ui.overlay(
            ui.col(
                ui.input(dots, key="field", cursor=len(dots), placeholder="Paste your key"),
                ui.text(
                    [span(f"Get a key from {self._service.name}", "dim")],
                    key="page",
                    href=self._service.page,
                ),
                ui.row(
                    ui.col(key="space", grow=1),
                    ui.button(
                        "Cancel",
                        key="cancel",
                        role="omp.btn",
                        keys=["esc"],
                        on_click=lambda _: self._close(),
                    ),
                    ui.button(
                        "Save",
                        key="save",
                        role="omp.btn",
                        keys=["enter"],
                        variant="primary",
                        disabled=not self._text or None,
                        on_click=lambda _: self._submit(),
                    ),
                    key="actions",
                    role="omp.actions",
                    align="center",
                    gap="sm",
                ),
                key="content",
                gap="md",
            ),
            key="apikey",
            anchor="center",
            size="md",
            modal=True,
            icon="key",
            head=f"{self._service.name} API key",
            actions={"outside": "close"},
            on_action={"close": lambda _: self._close()},
        )
