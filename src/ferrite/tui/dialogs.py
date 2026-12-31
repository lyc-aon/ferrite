"""What opens over the chat: the models, and the earlier chats."""

import time
from collections.abc import Callable
from math import ceil
from pathlib import Path
from typing import ClassVar, Literal

from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.geometry import Region
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from ferrite import rewind, sessions
from ferrite.app import App
from ferrite.errors import FerriteError
from ferrite.formats import short_age, short_path, short_size, tokens
from ferrite.keys import KeyService
from ferrite.login import Choice, Menu
from ferrite.models import Model
from ferrite.naming import without_icon
from ferrite.preferences import Panel, Row
from ferrite.usage import Level, Usage, level, resets

SIGN_IN = "sign-in"


def _line(left: Content, right: str, width: int) -> Content:
    """Text at both ends of a line."""
    room = max(width - Content(right).cell_length - 2, 1)
    left = left.truncate(room, ellipsis=True, pad=True)
    return Content.assemble(left, "  ", (right, "dim"))


class Dialog[T](ModalScreen[T | None]):
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "close")]

    def on_click(self, event: events.Click) -> None:
        """A click beside it closes it."""
        if event.widget is self:
            self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)


class ModelDialog(Dialog[Model | Choice | Literal["sign-in"] | str]):
    """The models to choose from. Gives the one picked, or `SIGN_IN`. Text that
    was typed instead comes back as is, as it belongs to the message."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("ctrl+l", "close")]

    def __init__(self, app: App, *, above: Region, menu: Menu | None = None) -> None:
        super().__init__()
        self._app = app
        self._menu = menu
        self._above = above
        """What it opens over."""
        self._models: list[Model] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="models", classes="dialog") as box:
            box.border_title = self._menu.title if self._menu else "Model"
            yield OptionList(id="list")
            yield Static(id="problems")

    def on_mount(self) -> None:
        bottom = max(self.size.height - self._above.y, 0)
        self.query_one("#models").styles.margin = (0, 0, bottom, self._above.x)
        self.call_after_refresh(self.show)

    def show(self) -> None:
        """Lists what the catalog has by now. The mark stays where it is."""
        app = self._app
        rows = self.query_one("#list", OptionList)
        marked = rows.highlighted_option.id if rows.highlighted_option else None
        if self._menu:
            if not rows.option_count:
                width = rows.scrollable_content_region.width
                rows.add_options(
                    [
                        Option(_line(Content(choice.label), choice.detail, width))
                        for choice in self._menu.options
                    ]
                )
                rows.highlighted = 0
            return
        self._models = app.catalog.models
        width = rows.scrollable_content_region.width
        options: list[Option] = []
        for model in self._models:
            source = model.provider.source
            size = tokens(model.context_len) if model.context_len is not None else ""
            name = Content.assemble((model.name, "bold"), "  ", (source, "dim"))
            options.append(Option(_line(name, size, width), id=_key(model)))
        if app.is_loading and not options:
            options.append(Option("Looking for models…", disabled=True))
        elif not app.is_loading:
            options.append(Option("Accounts · sign in or add an API key", id=SIGN_IN))
        rows.clear_options()
        rows.add_options(options)
        ids = [option.id for option in options]
        wanted = marked or (app.chat.model and _key(app.chat.model))
        rows.highlighted = ids.index(wanted) if wanted in ids else 0
        problems = self.query_one("#problems", Static)
        problems.update(Content("\n".join(app.catalog.problems)))
        problems.display = bool(app.catalog.problems)

    @on(OptionList.OptionSelected)
    def _pick(self, event: OptionList.OptionSelected) -> None:
        if self._menu:
            self.dismiss(self._menu.options[event.option_index])
        elif event.option.id == SIGN_IN:
            self.dismiss(SIGN_IN)
        else:
            self.dismiss(self._models[event.option_index])

    def on_key(self, event: events.Key) -> None:
        if event.is_printable and event.character:
            event.stop()
            self.dismiss(event.character)


def _key(model: Model) -> str:
    return f"{model.provider}:{model.id}"


class KeyDialog(Dialog[str]):
    """Takes an API key without showing it."""

    def __init__(self, service: KeyService) -> None:
        super().__init__()
        self._service = service

    def compose(self) -> ComposeResult:
        with Vertical(id="key", classes="dialog") as box:
            box.border_title = f"{self._service.name} API key"
            box.border_subtitle = "⏎ save · esc cancel"
            yield Input(placeholder="Paste your key", password=True, compact=True)
            yield Static(Content.assemble(("Get one at " + self._service.page, "dim")))

    @on(Input.Submitted)
    def _save(self, event: Input.Submitted) -> None:
        if event.value.strip():
            self.dismiss(event.value)


class PreferencesDialog(Dialog[Row]):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("left", "change(-1)"),
        Binding("right,space", "change(1)"),
    ]

    def __init__(self, panel: Panel) -> None:
        super().__init__()
        self.panel = panel
        self._rows: list[Row] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="preferences", classes="dialog") as box:
            box.border_title = self.panel.title
            box.border_subtitle = "← → change · ⏎ select · esc done"
            yield OptionList()

    def on_resize(self) -> None:
        self.show(force=True)

    def on_mount(self) -> None:
        self.call_after_refresh(self.show)

    def show(self, *, force: bool = False) -> None:
        rows = self.panel.rows()
        if not force and [(r.label, r.value) for r in rows] == [
            (r.label, r.value) for r in self._rows
        ]:
            return
        self._rows = rows
        options = self.query_one(OptionList)
        index = options.highlighted or 0
        width = options.scrollable_content_region.width
        options.clear_options()
        options.add_options([Option(_line(Content(r.label), r.value, width)) for r in rows])
        options.highlighted = min(index, len(rows) - 1)

    @on(OptionList.OptionSelected)
    def _pick(self) -> None:
        self.action_change(1)

    def action_change(self, step: int) -> None:
        index = self.query_one(OptionList).highlighted
        if index is None:
            return
        row = self._rows[index]
        if row.change:
            row.change(step)
            self.show()
        elif row.open:
            self.dismiss(row)


_BAR = 24
_COLORS: dict[Level | None, str] = {
    "ok": "$success",
    "low": "$warning",
    "out": "$error",
    None: "dim",
}


class UsageDialog(Dialog[None]):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "refresh"),
        Binding("enter", "close"),
    ]

    def __init__(self, usage: Usage, refresh: Callable[[], object]) -> None:
        super().__init__()
        self._usage = usage
        self._again = refresh

    def compose(self) -> ComposeResult:
        with Vertical(id="usage", classes="dialog") as box:
            box.border_title = "Usage"
            box.border_subtitle = "r refresh · esc close"
            yield Static()

    def on_mount(self) -> None:
        self.show()
        self.set_interval(30, self.show)

    def action_refresh(self) -> None:
        self._again()

    def show(self) -> None:
        usage = self._usage
        names = [limit.name for plan in usage.plans for limit in plan.limits]
        width = max(map(len, names), default=0)
        lines: list[Content] = []
        for plan in usage.plans:
            lines += [
                Content(""),
                Content.assemble(("● ", _COLORS[plan.level]), (plan.name, "bold")),
            ]
            for limit in plan.limits:
                color = _COLORS[level(limit)]
                # Only full once it is used up.
                full = min(ceil(limit.used / 100 * _BAR), _BAR - (limit.left > 0))
                lines.append(
                    Content.assemble(
                        f"  {limit.name:<{width}}  ",
                        ("━" * full, color),
                        ("─" * (_BAR - full), "dim"),
                        (f" {limit.left:>3}% left", "" if color == "$success" else color),
                        (f"  {resets(limit)}", "dim"),
                    )
                )
            if plan.problem:
                lines.append(Content.assemble((f"  {plan.problem}", "$warning")))
            elif not plan.limits:
                lines.append(Content.assemble(("  No limits", "dim")))
        if usage.busy:
            state = "Checking…"
        elif usage.checked and not usage.plans:
            state = "No plan signed in. Use /login."
        else:
            age = short_age(time.time() - usage.checked) if usage.checked else "now"
            state = "Updated just now" if age == "now" else f"Updated {age} ago"
        self.query_one(Static).update(
            Content("\n").join([Content.assemble((state, "dim")), *lines])
        )


class RewindDialog(Dialog[rewind.Message]):
    """Search earlier messages, with the context of the highlighted one."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "move('cursor_up')"),
        Binding("down", "move('cursor_down')"),
        Binding("pageup", "move('page_up')"),
        Binding("pagedown", "move('page_down')"),
    ]

    def __init__(self, messages: list[rewind.Message]) -> None:
        super().__init__()
        self._messages = messages
        self._shown = messages

    def compose(self) -> ComposeResult:
        with Vertical(id="rewind", classes="dialog") as box:
            box.border_title = "Rewind"
            box.border_subtitle = "↑↓ select · ⏎ edit in new chat · esc cancel"
            yield Input(placeholder=rewind.SEARCH, id="query", compact=True)
            yield OptionList()
            yield Static(id="preview")

    def on_mount(self) -> None:
        self.query_one(OptionList).can_focus = False
        self.call_after_refresh(self._show)

    @on(Input.Changed)
    def _show(self) -> None:
        query = self.query_one(Input).value
        self._shown = rewind.search(self._messages, query)
        rows = self.query_one(OptionList)
        width = max(1, rows.scrollable_content_region.width - 1)
        rows.clear_options()
        rows.add_options(
            [
                Option(
                    Content(f"#{m.number:<3} {m.label(query)}{m.hint}").truncate(
                        width, ellipsis=True
                    )
                )
                for m in self._shown
            ]
            or [Option(Content.styled("No matching messages", "dim"), disabled=True)]
        )
        if self._shown:
            rows.highlighted = 0
        self._preview()

    @property
    def _marked(self) -> rewind.Message | None:
        row = self.query_one(OptionList).highlighted
        return self._shown[row] if row is not None and row < len(self._shown) else None

    @on(OptionList.OptionHighlighted)
    def _preview(self) -> None:
        preview = self.query_one("#preview", Static)
        if message := self._marked:
            text = message.preview(self.query_one(Input).value)
            preview.update(
                Content.assemble(
                    (message.heading + "\n", "bold"), text, ("\nBefore · " + message.before, "dim")
                )
            )
            preview.scroll_home(animate=False)
        else:
            preview.update("")

    async def action_move(self, how: str) -> None:
        await self.query_one(OptionList).run_action(how)

    @on(Input.Submitted)
    @on(OptionList.OptionSelected)
    def _pick(self) -> None:
        if message := self._marked:
            self.dismiss(message)


class ChatDialog(Dialog[Path]):
    """The earlier chats. Gives the one to open."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "move('cursor_up')"),
        Binding("down", "move('cursor_down')"),
        Binding("pageup", "move('page_up')"),
        Binding("pagedown", "move('page_down')"),
        Binding("tab", "everywhere"),
        # Rather than deleting to the right in the search.
        Binding("ctrl+d", "ask_delete", priority=True),
    ]

    def __init__(self, current: Path | None) -> None:
        super().__init__()
        self._chats = sessions.summaries(current=current)
        self._here = Path.cwd()
        self._everywhere = True
        self._shown: list[sessions.Summary] = []
        self._deleting = False
        """Asking whether to delete the marked chat."""
        self._current = current
        """The chat already open."""

    def compose(self) -> ComposeResult:
        with Vertical(id="chats", classes="dialog") as box:
            box.border_title = "Resume"
            yield Input(id="query", compact=True)
            yield OptionList(id="list")

    def on_mount(self) -> None:
        self._list.can_focus = False
        self.call_after_refresh(self._show)

    def on_resize(self) -> None:
        self._show()

    @property
    def _list(self) -> OptionList:
        return self.query_one("#list", OptionList)

    @property
    def _marked(self) -> sessions.Summary | None:
        row = self._list.highlighted
        return self._shown[row] if row is not None and row < len(self._shown) else None

    def _show(self, marked: int = 0) -> None:
        query = self.query_one("#query", Input)
        where = "all chats" if self._everywhere else f"chats in {short_path(self._here)}"
        query.placeholder = f"Search {where}…"
        folder = None if self._everywhere else self._here
        self._shown = sessions.search(self._chats, query.value, folder)
        rows = self._list
        width = rows.scrollable_content_region.width
        rows.clear_options()
        rows.add_options([self._row(chat, width) for chat in self._shown] or [_none()])
        if self._shown:
            rows.highlighted = min(marked, len(self._shown) - 1)
        self._show_keys()

    def _row(self, chat: sessions.Summary, width: int) -> Option:
        # Keep the end of the path visible even in narrow terminals.
        path = short_path(chat.folder)
        facts = Content(path[::-1]).truncate(width // 3, ellipsis=True).plain[::-1]
        if width > 60:
            facts += f"  {short_size(chat.size):>7}"
        if width > 32:
            facts += f"  {short_age(time.time() - chat.changed):>4}"
        name = ("🔒 " if chat.locked else "") + without_icon(chat.title)
        title = Content.styled(name, "bold" if chat.path == self._current else "")
        return Option(_line(title, facts, width))

    def _show_keys(self) -> None:
        other = "this folder" if self._everywhere else "all folders"
        self.query_one("#chats").border_subtitle = (
            "Delete this chat for good? ⏎ delete · esc keep"
            if self._deleting
            else f"⏎ resume · ⇥ {other} · ^D delete · esc close"
        )
        self.query_one("#chats").set_class(self._deleting, "deleting")

    def _ask(self, deleting: bool) -> None:
        self._deleting = deleting
        self._show_keys()

    @on(Input.Changed)
    def _search(self) -> None:
        self._deleting = False
        self._show()

    @on(Input.Submitted)
    def _confirm(self) -> None:
        """Opens the marked one, or deletes it if that is the question."""
        chat = self._marked
        if chat is None:
            return
        if not self._deleting:
            self.dismiss(chat.path)
            return
        self._deleting = False
        try:
            sessions.delete(chat.path)
        except FerriteError as error:
            self.notify(str(error), severity="error")
        else:
            self._chats.remove(chat)
        self._show(self._list.highlighted or 0)

    @on(OptionList.OptionSelected)
    def _open(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(self._shown[event.option_index].path)

    async def action_move(self, how: str) -> None:
        self._ask(deleting=False)
        await self._list.run_action(how)

    def action_everywhere(self) -> None:
        self._everywhere = not self._everywhere
        self._deleting = False
        self._show()

    def action_ask_delete(self) -> None:
        chat = self._marked
        self._ask(deleting=chat is not None and chat.path != self._current)

    def action_close(self) -> None:
        # The first time only takes back the question.
        if self._deleting:
            self._ask(deleting=False)
        else:
            self.dismiss(None)


def _none() -> Option:
    return Option(Content.styled("No chats", "dim"), disabled=True)
