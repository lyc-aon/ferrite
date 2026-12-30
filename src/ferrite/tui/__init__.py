"""The chat window in any terminal, drawn as text."""

import asyncio
import re
import signal
import time
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import textual.app
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, HorizontalScroll, Vertical
from textual.content import Content
from textual.css.query import NoMatches
from textual.widget import Widget
from textual.widgets import Markdown, Static, TextArea

from ferrite.app import App, Start, open_browser, tokens
from ferrite.attachments import Attachment
from ferrite.backends.responses import USAGE_URL
from ferrite.errors import FerriteError
from ferrite.frames import Frames
from ferrite.keys import KeyService
from ferrite.login import Choice, Menu
from ferrite.models import Model
from ferrite.naming import without_icon
from ferrite.preferences import Panel, Row
from ferrite.rewind import Message
from ferrite.tui.ask import AskCard
from ferrite.tui.attachments import Tile
from ferrite.tui.composer import Composer
from ferrite.tui.dialogs import (
    SIGN_IN,
    ChatDialog,
    Dialog,
    KeyDialog,
    ModelDialog,
    PreferencesDialog,
    RewindDialog,
    UsageDialog,
)
from ferrite.tui.todo import brief
from ferrite.tui.transcript import Transcript, elapsed, spinner
from ferrite.usage import Usage

_FRAME = 1 / 30
"""The least time between two updates, in seconds."""
_TICK = 0.1
"""The most, while timers run."""


class Tui(textual.app.App[None]):
    CSS_PATH = "style.tcss"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS: ClassVar[list[BindingType]] = [
        # Also where a field would take it for copying.
        Binding("ctrl+c", "cancel", priority=True),
        Binding("ctrl+t", "attach", priority=True),
        # Textual normally quits on Ctrl+Q.
        Binding("ctrl+q,ctrl+enter", "follow_up", priority=True),
    ]

    more_help = (
        "**PgUp** **PgDn** or the wheel scroll · **^O** unfold everything, a click unfolds one "
        "part · **^Z** undo · drag to select, **^C** copies"
    )

    def __init__(self, app: App, start: Start) -> None:
        super().__init__()
        # The terminal's own colors, so that they suit its theme.
        self.theme = "ansi-dark"
        self._core = app
        self._start_with = start
        self._frames = Frames(app, _FRAME)
        self._terminal_title: str | None = None
        self._working: tuple[tuple[bool, int], float] | None = None
        """What is being worked on, by count, and since when."""
        self._notice: str | None = None
        self._files: tuple[Attachment, ...] = ()

    def compose(self) -> ComposeResult:
        with Vertical(id="page"):
            yield Transcript()
            yield Static(id="welcome")
            with Vertical(id="dock"):
                yield Static(id="queue")
                yield Static(id="todo")
                yield AskCard(self.changed)
                yield Static(id="status")
                yield Markdown(id="notice", open_links=False)
                yield Static(id="completions")
                yield ContextLine()
                with Vertical(id="field"):
                    yield HorizontalScroll(id="attachments", can_focus=False)
                    yield Composer(self._core)
                    with Horizontal(id="bar"):
                        yield Chip("attach", id="attach")
                        yield Chip("choose_model", id="model")
                        yield Chip("cycle_effort", id="effort")
                        yield Chip("open_usage", id="plan")
                        yield Chip("show_jobs", id="jobs")
                        yield Static(id="speed")
                        yield Chip("send_or_stop", id="submit")

    def on_mount(self) -> None:
        loop = asyncio.get_running_loop()
        for ending in (signal.SIGTERM, signal.SIGHUP):
            loop.add_signal_handler(ending, self.exit)
        welcome = Content.assemble(("ferrite\n", "bold"), ("Type a message, or /help", "dim"))
        self.query_one("#welcome", Static).update(welcome)
        self._composer.focus()
        self._core.start(self, self._start_with)
        self.changed()  # Show a cached model without waiting for the network.
        # Stop updates when the chat screen is removed, before the app unmounts.
        self.screen_stack[0].run_worker(self._keep_up(), exit_on_error=True)

    def on_unmount(self) -> None:
        self._core.close()
        self._set_title("")

    # What the app asks of its view

    @property
    def draft(self) -> str:
        return self._composer.text

    def put_draft(self, text: str) -> None:
        self._composer.clear()
        self._composer.insert(text)

    def changed(self, *, transcript_only: bool = False) -> None:
        self._frames.changed(transcript_only=transcript_only)

    def show_models(self, menu: Menu | None = None) -> None:
        if isinstance(self.screen, ModelDialog):
            return
        above = self.query_one(ContextLine).region

        def done(choice: Model | Choice | str | None) -> None:
            if isinstance(choice, Model):
                self._core.pick_model(choice)
            elif isinstance(choice, Choice):
                self._core.connect(choice)
            elif choice == SIGN_IN:
                self._core.accounts()
            elif choice:
                self._composer.insert(choice)

        self.push_screen(ModelDialog(self._core, above=above, menu=menu), done)

    def ask_key(self, choice: Choice) -> None:
        service = choice.auth.service
        assert isinstance(service, KeyService)

        def done(key: str | None) -> None:
            if key:
                self._core.connect(choice, key)

        self.push_screen(KeyDialog(service), done)

    def show_panel(self, panel: Panel) -> None:
        def done(row: Row | None) -> None:
            if row and row.open:
                row.open()

        self.push_screen(PreferencesDialog(panel), done)

    def show_usage(self, usage: Usage, refresh: Callable[[], object]) -> None:
        self.push_screen(UsageDialog(usage, refresh))

    def show_chats(self) -> None:
        try:
            dialog = ChatDialog(self._core.session.path)
        except (FerriteError, OSError) as error:
            self._core.notice = f"Could not list the chats: {error}"
            return

        def done(path: Path | None) -> None:
            if path:
                self._core.open_chat(path)

        self.push_screen(dialog, done)

    def show_rewind(self, messages: list[Message]) -> None:
        def done(message: Message | None) -> None:
            if message:
                self._core.rewind_to(message)

        self.push_screen(RewindDialog(messages), done)

    # Input

    @property
    def _composer(self) -> Composer:
        # Dialogs may cover it.
        return self.screen_stack[0].query_one(Composer)

    @on(Composer.Sent)
    def _send(self) -> None:
        if self._core.answer(self.draft):
            if self.draft:
                self._composer.take()
            return
        if not self.draft and not self._core.attachments:
            self._core.steer_now()
            return
        self._send_draft(follow_up=False)

    def action_follow_up(self) -> None:
        if self.screen is self.screen_stack[0]:
            self._send_draft(follow_up=True)

    def _send_draft(self, *, follow_up: bool) -> None:
        if self._core.can_send(self._composer.text) and not self._core.send(
            self._composer.take(), follow_up=follow_up
        ):
            self.exit()

    @on(Composer.Quit)
    def _quit(self) -> None:
        self.exit()

    @on(TextArea.Changed)
    @on(TextArea.SelectionChanged)
    def _drafted(self) -> None:
        self.changed()

    @on(events.Click, "#completions")
    def _choose_completion(self, event: events.Click) -> None:
        offset = event.get_content_offset(self.query_one("#completions"))
        menu = self._composer.completions
        if offset and offset.y < len(menu.rows):
            menu.choose(menu.rows[offset.y][0])
            self._composer.focus()

    @on(Markdown.LinkClicked)
    def _open_link(self, event: Markdown.LinkClicked) -> None:
        # Models write these, so nothing but pages opens.
        if event.href.startswith(("https://", "http://")):
            open_browser(event.href)

    def action_cancel(self) -> None:
        """Copies what is selected, else stops what is going on, else clears
        the draft, else quits."""
        if selected := self.screen.get_selected_text() or self._composer.selected_text:
            self.copy_to_clipboard(selected)
            self.screen.clear_selection()
        elif isinstance(self.screen, Dialog):
            self.screen.action_close()
        elif self._core.interrupt():
            pass
        elif self._composer.text or self._core.attachments:
            self._composer.clear()
            self._core.attachments = ()
            self.changed()
        else:
            self.exit()

    def action_interrupt(self) -> None:
        self._core.escape()

    def action_attach(self) -> None:
        if self.screen is self.screen_stack[0]:
            self._core.begin_attach()
            self._composer.focus()

    def action_choose_model(self) -> None:
        self._core.choose_model()
        self.changed()

    def action_cycle_effort(self) -> None:
        self._core.chat.cycle_effort()
        self.changed()

    def action_show_jobs(self) -> None:
        self._core.show_jobs()

    def action_open_usage(self) -> None:
        open_browser(USAGE_URL)

    def action_send_or_stop(self) -> None:
        if not self._core.interrupt():
            self._send()

    def action_unfold_all(self) -> None:
        self.query_one(Transcript).unfold_all()

    async def action_scroll_chat(self, pages: int) -> None:
        await self.query_one(Transcript).page(pages)

    # Drawing

    async def _keep_up(self) -> None:
        while True:
            await self._frames.wait(_TICK if self._core.is_busy else None)
            try:
                await self._show()
            except NoMatches:
                # The window is closing.
                return
            self._frames.drawn()

    async def _show(self) -> None:
        app, page = self._core, self.screen_stack[0]
        transcript = page.query_one(Transcript)
        await transcript.show(app)
        page.query_one("#welcome").display = transcript.is_empty
        transcript.display = not transcript.is_empty
        self._show_status(page.query_one("#status", Static))
        if not self._frames.full:
            return
        self._show_queue(page.query_one("#queue", Static))
        listed, stages = page.query_one("#todo", Static), app.chat.shown_todo
        listed.display = bool(stages)
        if stages:
            _update(listed, brief(stages))
        await page.query_one(AskCard).show(app.form)
        if app.notice != self._notice:
            self._notice = app.notice
            notice = page.query_one("#notice", Markdown)
            notice.display = app.notice is not None
            await notice.update(_with_addresses(app.notice or ""))
        page.query_one(ContextLine).show(app)
        self._composer.suggest(app.suggestion)
        self._composer.update_completions()
        menu = self._composer.completions
        popup = page.query_one("#completions", Static)
        popup.display = bool(menu.title)
        if menu.title:
            rows = [
                Content.assemble(
                    ("› " if i == menu.marked else "  ", "$secondary"),
                    (choice.label, "bold" if i == menu.marked else ""),
                    (f"  {choice.detail}", "dim"),
                )
                for i, choice in menu.rows
            ]
            popup.update(Content("\n").join(rows) if rows else Content.styled(menu.empty, "dim"))
        tray = page.query_one("#attachments", HorizontalScroll)
        if app.attachments is not self._files:
            self._files = app.attachments
            await tray.remove_children()
            await tray.mount_all(Tile(app, f, i) for i, f in enumerate(self._files, 1))
            tray.display = bool(self._files)
            if self._files:
                tray.query(Tile).last().scroll_visible(animate=False)
        attach = page.query_one("#attach", Chip)
        attach.display = not app.is_busy
        _update(attach, "Preparing…" if app.preparing else "+ Attach")

        _update(page.query_one("#model", Chip), Content(app.model_label))
        _update(page.query_one("#effort", Chip), Content(app.effort[0]))
        plan = page.query_one("#plan", Chip)
        _update(plan, app.plan[0] if app.plan else "")
        plan.tooltip = app.plan[1] if app.plan else None
        plan.display = app.plan is not None
        jobs = page.query_one("#jobs", Chip)
        _update(jobs, app.jobs_label)
        jobs.display = bool(app.jobs_label)
        speed = app.chat.turns[-1].speed if app.chat.turns else None
        shown = f"{speed:.0f} tok/s" if speed is not None and not app.is_busy else ""
        _update(page.query_one("#speed", Static), shown)
        submit = page.query_one("#submit", Chip)
        _update(submit, "Stop esc" if app.is_busy else "Send ⏎")
        submit.set_class(app.is_busy, "stop")
        submit.display = app.is_busy or app.can_send(self.draft)

        dialog = self.screen
        if isinstance(dialog, ModelDialog | PreferencesDialog | UsageDialog) and dialog.is_mounted:
            dialog.show()
        self._set_title(without_icon(app.title))

    def _show_queue(self, queue: Static) -> None:
        app = self._core
        messages = app.queue_rows
        queue.display = bool(messages or app.drafts_label)
        if not queue.display:
            return
        rows: list[Content] = []
        if app.drafts_label:
            rows.append(Content(app.drafts_label).stylize("dim"))
        if earlier := len(app.agent.queued) - len(messages):
            rows.append(Content(f"+{earlier} earlier").stylize("dim"))
        for entry in messages:
            label = "Follow-up" if entry.follow_up else "Steering"
            if entry.delivered:
                label = "Delivered"
            rows.append(Content.assemble((f"{label}  ", "$secondary"), entry.preview))
        if messages and not messages[-1].delivered:
            rows.append(Content("└ Alt+↑ to edit the last message").stylize("dim"))
        _update(queue, Content("\n").join(rows))

    def _show_status(self, line: Static) -> None:
        """What is going on, and for how long."""
        app = self._core
        if not app.is_busy or app.form:
            self._working = None
            _update(line, "", layout=False)
            return
        compacting = app.agent.compacting
        what = (compacting, len(app.chat.compactions if compacting else app.chat.turns))
        if self._working is None or self._working[0] != what:
            self._working = (what, time.monotonic())
        since = time.monotonic() - self._working[1]
        label = app.agent.working_label
        if not app.agent.retrying:
            label += f" {elapsed(since)}"
        _update(
            line,
            Content.assemble((spinner(since), "$secondary"), (f" {label}", "dim")),
            layout=False,
        )

    def _set_title(self, title: str) -> None:
        # Textual has no call for it.
        if title != self._terminal_title and self._driver:
            self._terminal_title = title
            self._driver.write(f"\x1b]0;{title}\x07")


def _update(widget: Static, content: str | Content, *, layout: bool = True) -> None:
    # Static.update requests a fresh layout even if the label hasn't changed.
    if widget.content != content:
        widget.update(content, layout=layout)


def _with_addresses(notice: str) -> str:
    """Spells out where links go, for when the browser is on another machine."""
    return re.sub(r"(\[[^]]+\]\(([^)]+)\))", r"\1 <\2>", notice)


class Chip(Static):
    """Text to click."""

    def __init__(self, action: str, *, id: str) -> None:
        super().__init__(id=id)
        self._action = f"app.{action}"

    async def on_click(self) -> None:
        await self.run_action(self._action)


class ContextLine(Widget):
    """The context used, as a line above the composer."""

    def __init__(self) -> None:
        super().__init__(id="context")
        self._state: tuple[int, int, int | None, int] | None = None

    def show(self, app: App) -> None:
        length = app.chat.model.context_len if app.chat.model else None
        state = (
            (app.chat.used, length, app.chat.compact_at, len(app.chat.compactions))
            if length is not None
            else None
        )
        if state != self._state:
            self._state = state
            self.refresh()

    def render(self) -> Content:
        if self._state is None:
            return Content("")
        used, length, compact_at, times = self._state
        share = min(used / length, 1.0)
        label = f" {share:.0%} of {tokens(length)}" + (f" ×{times}" if times else "")
        width = max(self.size.width - len(label), 0)
        filled = round(share * width)
        line = "━" * filled + "─" * (width - filled)
        # As in Tern.
        color = "$error" if share >= 0.9 else "$warning" if share >= 0.5 else "$secondary"
        content = Content(line).stylize(color, 0, filled).stylize("dim", filled)
        if compact_at is not None and (at := round(compact_at / length * width)) >= filled:
            # Where the chat gets compacted.
            content = Content.assemble(content[:at], ("┴", "dim"), content[at + 1 :])
        return Content.assemble(content, (label, "dim"))
