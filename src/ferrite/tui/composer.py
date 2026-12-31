"""The field the user writes messages in."""

from typing import ClassVar

from textual import events
from textual.binding import Binding, BindingType
from textual.message import Message
from textual.widgets import TextArea
from textual.widgets.text_area import Document

from ferrite.app import App
from ferrite.completion import Completions
from ferrite.history import History


class Composer(TextArea):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("tab", "take_suggestion"),
        Binding("shift+tab", "app.cycle_effort"),
        Binding("ctrl+l", "app.choose_model"),
        Binding("ctrl+o", "app.unfold_all"),
        Binding("escape", "app.interrupt"),
        Binding("pageup", "app.scroll_chat(-1)"),
        Binding("pagedown", "app.scroll_chat(1)"),
    ]

    class Sent(Message):
        """The user wants to send what is in the field."""

    def __init__(self, core: App) -> None:
        super().__init__(placeholder="Message", highlight_cursor_line=False)
        self._core = core
        self.completions = Completions(lambda: core.view.changed(), self._complete)
        self._guess: str | None = None
        self._history = History()

    def suggest(self, guess: str | None) -> None:
        """Offers a guess at the message while the field is empty."""
        self._guess = guess
        self.placeholder = f"{guess}  ⇥" if guess else self._core.hint

    def take(self) -> str:
        """Empties the field and returns the message, remembering it."""
        text = self.text
        self.clear()
        self._history.add(text)
        return text

    def on_unmount(self) -> None:
        self.completions.close()

    def update_completions(self) -> None:
        assert isinstance(self.document, Document)
        caret = self.document.get_index_from_location(self.cursor_location)
        if self.selection.is_empty:
            self.completions.update(self.text, caret)
        else:
            self.completions.close()

    def _complete(self, start: int, end: int, text: str) -> None:
        assert isinstance(self.document, Document)
        location = self.document.get_location_from_index
        self.replace(text, location(start), location(end), maintain_selection_offset=False)

    async def _on_key(self, event: events.Key) -> None:
        if event.key != "escape":
            self._core.reset_escape()
        self.update_completions()
        if self.selection.is_empty and self.completions.key(event.key):
            event.stop()
            event.prevent_default()
            return
        match event.key:
            case key if self._core.form_key(key):
                pass
            case "enter":
                self.post_message(self.Sent())
            case "alt+up" | "shift+up" if self._core.agent.queued or self._core.drafts_label:
                self._core.dequeue()
            case "shift+enter" | "alt+enter" | "ctrl+j":
                self.insert("\n")
            case "ctrl+d" if not self.text:
                self._core.view.quit()
            case _:
                await super()._on_key(event)
                return
        event.stop()
        event.prevent_default()

    async def _on_paste(self, event: events.Paste) -> None:
        """Dropped files arrive as a paste of their paths. Textual itself
        inserts what is left alone here."""
        if self._core.paste(event.text):
            event.stop()
            event.prevent_default()

    def action_paste(self) -> None:
        """For the key, which terminals pass on without what is on the clipboard."""
        self._core.paste_clipboard(self._paste_copied)

    def _paste_copied(self) -> bool:
        """Pastes text that was copied in here."""
        before = self.text
        super().action_paste()
        return self.text != before

    def action_take_suggestion(self) -> None:
        """Puts the guess in the field, to be sent or changed."""
        if self._guess and not self.text:
            self.insert(self._guess)

    def action_cursor_right(self, select: bool = False) -> None:
        if self._guess and not self.text:
            self.action_take_suggestion()
        else:
            super().action_cursor_right(select)

    def action_cursor_up(self, select: bool = False) -> None:
        if self.navigator.is_first_wrapped_line(self.cursor_location) and not select:
            self._browse(-1)
        else:
            super().action_cursor_up(select)

    def action_cursor_down(self, select: bool = False) -> None:
        if self.navigator.is_last_wrapped_line(self.cursor_location) and not select:
            self._browse(1)
        else:
            super().action_cursor_down(select)

    def _browse(self, step: int) -> None:
        if (text := self._history.step(step, self.text)) is not None:
            self.text = text
            self.move_cursor(self.document.end)
