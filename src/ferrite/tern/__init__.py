"""The chat window in Tern: this describes the transcript and composer as a tree,
and Tern does layout, Markdown, folding and motion.

The `omp.*` roles name parts Tern's chat styles know, so the window looks like
omp's and follows the user's chat settings (style, width, folding).
"""

import asyncio
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Self

import tern_sdk
from tern_sdk import Key, Node, Session, Surface, span, ui

from ferrite import __version__
from ferrite.app import App, Start, tokens
from ferrite.attachments import Attachment
from ferrite.backends.responses import USAGE_URL
from ferrite.completion import Completions
from ferrite.errors import FerriteError
from ferrite.frames import Frames
from ferrite.keys import KeyService
from ferrite.login import Choice, Menu
from ferrite.preferences import Panel
from ferrite.rewind import Message
from ferrite.tern.ask import card
from ferrite.tern.chats import Chats
from ferrite.tern.composer import Composer, chord
from ferrite.tern.key import KeyWindow
from ferrite.tern.panel import Controls
from ferrite.tern.rewind import Rewind
from ferrite.tern.todo import checklist
from ferrite.tern.transcript import Transcript
from ferrite.tern.usage import UsageWindow
from ferrite.usage import Usage

_EDITOR = "dock.stack.composer.line.editor"
_PICKER_LIST = "layer.picker.list"
_MODEL_CHIP = "dock.stack.composer.bar.model"

_FRAME = 1 / 60
"""The least time between two frames, in seconds."""
_FLUSH_AFTER = 0.06
"""When the SDK has given up on the rest of an unfinished key."""

_DISPLAY = """\
Your replies are shown as Markdown in Tern, which can draw. Where a picture says more than \
words, put one in your reply:
- A ```mermaid block for how parts connect: flows, sequences, states, dependencies. Put labels \
with punctuation in quotes.
- A ```svg block for what Mermaid cannot draw, such as a layout, a sketch or geometry. Give it a \
viewBox at most 800 wide, where a unit is a pixel, and text of size 14. It takes its colors from \
the user's theme, light or dark: use only var(--fg) and var(--muted) for text, var(--border) for \
lines, and var(--surface), var(--accent), var(--success), var(--warning), var(--error) and \
var(--c1) to var(--c6) for shapes. Shapes with text on them get fill-opacity 0.2, or it cannot be \
read. Paint no background. No scripts, animation or links.
- $…$ and $$…$$ for math.
- A table for numbers to compare, with plain numbers and one unit in a column. Where it fits, a \
bar or line chart of it appears underneath by itself, so do not draw one, nor mention it.
Most replies need none of this. Do not draw what a sentence says as well, nor describe what a \
picture already shows."""
"""For the model."""


class Window:
    """The chat's surface in Tern."""

    more_help = ""

    @classmethod
    def open(cls, app: App) -> Self | None:
        """`None` if this is not Tern."""
        session = tern_sdk.connect(
            "ferrite", version=__version__, features=("edit", "undo", "send")
        )
        return cls(app, session) if session else None

    def __init__(self, app: App, session: Session) -> None:
        self._app = app
        app.chat.display = _DISPLAY
        self._session = session
        self._surface: Surface = session.open(
            mode="inline", title="ferrite", chat=True, font="sans"
        )
        self._transcript = Transcript(session)
        self._composer = Composer()
        self._completions = Completions(self.changed, self._composer.replace)
        self._picker: int | None = None
        """The marked row of the open list of models."""
        self._menu: Menu | None = None
        self._chats: Chats | Rewind | None = None
        self._controls: Controls | UsageWindow | KeyWindow | None = None
        self._start_folder = Path.cwd()
        self._title: str | None = None
        self._frames = Frames(app, _FRAME)
        self._deferred = False
        self._used = ""
        """What the user typed, and ferrite took for something else than text."""
        self._ended = asyncio.Event()
        self._tray: Node | None = None
        self._files: tuple[Attachment, ...] = ()

    async def run(self, start: Start) -> None:
        """Runs the chat until the user quits."""
        loop = asyncio.get_running_loop()
        with self._session:
            self._app.start(self, start)
            self._show_folder(self._start_folder)
            self._draw()
            self._surface.focus(_EDITOR)
            loop.add_reader(sys.stdin, self._read)
            drawing = asyncio.create_task(self._keep_drawing())
            try:
                ended = asyncio.create_task(self._ended.wait())
                # The drawing only ends by going wrong.
                await asyncio.wait([ended, drawing], return_when=asyncio.FIRST_COMPLETED)
                if drawing.done():
                    drawing.result()
            finally:
                loop.remove_reader(sys.stdin)
                drawing.cancel()
                self._completions.close()
                self._app.close()
                # Gives the tab back to the shell.
                self._show_folder(self._start_folder)
                self._session.write(b"\x1b]0;\x07")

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
        self._menu = menu
        self._picker = 0 if menu else self._row_in_use()

    def ask_key(self, choice: Choice) -> None:
        service = choice.auth.service
        assert isinstance(service, KeyService)
        self._controls = KeyWindow(
            service, lambda key: self._app.connect(choice, key), self._close_panel
        )
        # Tern itself draws what is typed into the composer, even behind a window.
        self._surface.focus(None)

    def show_panel(self, panel: Panel) -> None:
        self._controls = Controls(panel, self._close_panel)

    def show_usage(self, usage: Usage, refresh: Callable[[], object]) -> None:
        self._controls = UsageWindow(usage, refresh, self._close_panel)

    def _close_panel(self) -> None:
        self._controls = None
        self._surface.focus(_EDITOR)

    def show_chats(self) -> None:
        try:
            self._chats = Chats(
                self._app.session.path, on_open=self._open_chat, on_close=self._close_chats
            )
        except (FerriteError, OSError) as error:
            self._app.notice = f"Could not list the chats: {error}"

    def show_rewind(self, messages: list[Message]) -> None:
        self._chats = Rewind(messages, self._app.rewind_to, self._close_chats)

    # Input

    def _read(self) -> None:
        """Deals with all there is. Handlers of nodes run in here too."""
        self._poll()
        # At the end of input, the terminal is gone.
        if self._session._eof:  # pyright: ignore[reportPrivateUsage]
            self._ended.set()
        # The Escape key looks like the start of a sequence until nothing follows.
        asyncio.get_running_loop().call_later(_FLUSH_AFTER, self._poll)

    def _poll(self) -> None:
        if self._session.closed:
            return
        while item := self._session.poll(0):
            if isinstance(item, Key) and not self._key(item):
                self._ended.set()
            self.changed()
        if self._deferred and not self._surface.blocked:
            self._deferred = False
            self.changed()

    def _interactive(self, node: Node) -> Node:
        # poll consumes both routed events and frame acknowledgements. Invalidate
        # on the actual callbacks, not on every read of the terminal.
        def redraw(handler: ui.Handler) -> ui.Handler:
            def handle(event: tern_sdk.Event) -> None:
                handler(event)
                self.changed()

            return handle

        for name, handler in node.handlers.items():
            node.handlers[name] = redraw(handler)
        for child in node.children:
            if child is not self._tray:  # Cached; detach already calls changed.
                self._interactive(child)
        return node

    def _key(self, key: Key) -> bool:
        """Returns `False` to quit."""
        # Two ESC bytes before the SDK flushes the first arrive as Alt+Esc.
        double = chord(key) == "alt+escape"
        if double:
            key = Key("escape")
        if key.name != "escape":
            self._app.reset_escape()
        if self._controls:
            self._controls.key(key)
            return True
        if self._chats:
            try:
                self._chats.key(key)
            except FerriteError as error:
                self._chats = None
                self._app.notice = f"Could not do that: {error}"
            return True
        if self._picker is not None and self._picker_key(key, self._picker):
            return True
        app, composer = self._app, self._composer
        self._completions.update(composer.text, composer.caret)
        if self._completions.key(chord(key)):
            return True
        match chord(key):
            case name if app.form_key(name):
                self._used = key.text or ""
            case "tab" | "right" if app.suggestion:
                # Into the composer, to be sent or changed.
                composer.insert(app.suggestion)
            case "enter" if app.answer(composer.text):
                if composer.text:
                    composer.take()
            case "enter" if not composer.text and not app.attachments:
                app.steer_now()
            case "enter":
                return self._send_draft()
            case "ctrl+enter" | "ctrl+q":
                return self._send_draft(follow_up=True)
            case "alt+up" | "shift+up":
                app.dequeue()
            case "paste" if app.paste(key.text or ""):
                pass
            case "ctrl+v":
                app.paste_clipboard()
            case "ctrl+t":
                app.begin_attach()
            case "ctrl+l":
                app.choose_model()
            case "shift+tab":
                app.chat.cycle_effort()
            case "escape":
                app.escape(double=double)
            case "ctrl+c" if app.interrupt():
                pass
            case "ctrl+c" if composer.text or app.attachments:
                composer.clear()
                app.attachments = ()
            case "ctrl+c" | "ctrl+d" if not composer.text:
                return False
            case _:
                composer.key(key)
        return True

    def _picker_key(self, key: Key, row: int) -> bool:
        """Returns whether the key was for the list of models."""
        rows = (
            len(self._menu.options)
            if self._menu
            else max(len(self._app.catalog.models) + self._offers_sign_in(), 1)
        )
        match chord(key):
            case "up":
                self._picker = (row - 1) % rows
            case "down":
                self._picker = (row + 1) % rows
            case "enter":
                self._pick(row)
            case name:
                # Anything else goes on with the message.
                self._close_picker()
                return name in ("escape", "ctrl+c")
        return True

    def _send_draft(self, *, follow_up: bool = False) -> bool:
        """Returns `False` to quit."""
        if not self._app.can_send(self._composer.text):
            return True
        return self._app.send(self._composer.take(), follow_up=follow_up)

    def _send(self, text: str) -> None:
        # Native submit can arrive instead of a key event.
        self._completions.update(text, len(text))
        if self._completions.title:
            self._composer.text = text
            self._composer.caret = len(text)
            if self._completions.key("enter"):
                return
        if self._app.answer(text):
            return
        if not text and not self._app.attachments:
            self._app.steer_now()
            return
        if not self._app.can_send(text):
            self.put_draft(text)
            return
        self._composer.remember(text)
        if not self._app.send(text):
            self._ended.set()

    def _click_send(self) -> None:
        if not self._send_draft():
            self._ended.set()

    def _open_chat(self, path: Path) -> None:
        self._chats = None
        self._app.open_chat(path)
        self._show_folder(Path.cwd())

    def _show_folder(self, folder: Path) -> None:
        # Tern's composer gets its folder from the terminal's OSC 7, not os.chdir.
        self._session.write(f"\x1b]7;{folder.as_uri()}\x07".encode())

    def _close_chats(self) -> None:
        self._chats = None

    # The list of models

    def _offers_sign_in(self) -> bool:
        return not self._app.is_loading

    def _row_in_use(self) -> int:
        """The row of the chat's model."""
        models = self._app.catalog.models
        model = self._app.chat.model
        return models.index(model) if model in models else 0

    def _toggle_picker(self) -> None:
        if self._picker is None:
            self._app.choose_model()
        else:
            self._close_picker()

    def _close_picker(self) -> None:
        self._picker = None
        self._menu = None

    def _pick(self, row: int) -> None:
        menu = self._menu
        self._close_picker()
        if menu:
            self._app.connect(menu.options[row])
            return
        models = self._app.catalog.models
        if row < len(models):
            self._app.pick_model(models[row])
        elif self._offers_sign_in():
            self._app.accounts()

    # Drawing

    async def _keep_drawing(self) -> None:
        while True:
            await self._frames.wait()
            if self._surface.blocked:
                # Coalesce until an ack rather than queueing stale text operations.
                self._deferred = True
                continue
            self._draw()
            self._frames.drawn()

    def _draw(self) -> None:
        app = self._app
        if ops := self._transcript.changes(app, self._surface.id):
            self._surface.send(ops)
        if not self._frames.full:
            return
        layer = None
        self._completions.update(self._composer.text, self._composer.caret)
        if self._controls:
            layer = ui.col(self._controls.view())
        elif self._chats:
            layer = ui.col(self._chats.view())
        elif self._picker is not None:
            layer = ui.col(self._picker_view(self._picker))
        elif self._completions.title:
            layer = ui.col(self._completion_view())
        self._surface.render(
            dock=self._interactive(ui.col(ui.col(*self._dock(), key="stack"))),
            layer=self._interactive(layer) if layer else None,
        )
        if app.title != self._title:
            self._title = app.title
            self._session.write(f"\x1b]0;{app.title}\x07".encode())
        if self._used:
            # Tern draws typing at once, and only takes it back after a frame has it.
            self._used = ""
            self.changed()

    def _completion_view(self) -> Node:
        menu = self._completions
        rows = [
            ui.item(
                choice.label,
                key=str(index),
                icon=None if choice.detail else "folder" if choice.label.endswith("/") else "file",
                detail=choice.detail or None,
                on_click=lambda _, i=index: menu.choose(i),
            )
            for index, choice in menu.rows
        ]
        return ui.overlay(
            ui.list(
                *rows, key="list", selected=f"layer.complete.list.{menu.marked}", empty=menu.empty
            ),
            key="complete",
            head=f"{menu.title}  ·  {menu.marked + 1}/{len(menu.choices)}"
            if len(menu.choices) > len(rows)
            else menu.title,
            anchor={"node": _EDITOR, "side": "above"},
            size="md",
            actions={"outside": "close"},
            on_action={"close": lambda _: menu.close()},
        )

    def _picker_view(self, marked: int) -> Node:
        """The models to choose from, over the composer's model chip."""
        app = self._app
        rows = [
            ui.item(
                model.name,
                key=str(row),
                detail=model.provider.source,
                value=tokens(model.context_len) if model.context_len is not None else None,
                on_click=lambda _, row=row: self._pick(row),
            )
            for row, model in enumerate(app.catalog.models)
        ]
        if self._offers_sign_in():
            row = len(rows)
            rows.append(
                ui.item(
                    "Accounts",
                    key=str(row),
                    detail="Sign in or add an API key",
                    on_click=lambda _: self._pick(row),
                )
            )
        if self._menu:
            rows = [
                ui.item(
                    choice.label,
                    key=str(i),
                    detail=choice.detail,
                    on_click=lambda _, i=i: self._pick(i),
                )
                for i, choice in enumerate(self._menu.options)
            ]
        problems = (
            ui.text([span(problem, "muted")], key=f"problem{index}")
            for index, problem in enumerate([] if self._menu else app.catalog.problems)
        )
        return ui.overlay(
            ui.list(
                *rows,
                key="list",
                selected=f"{_PICKER_LIST}.{marked}",
                empty="Looking for models…" if app.is_loading else "No models",
            ),
            *problems,
            key="picker",
            head=self._menu.title if self._menu else "Model",
            anchor={"node": _MODEL_CHIP, "side": "above"},
            size="md",
            actions={"outside": "close"},
            on_action={"close": lambda _: self._close_picker()},
        )

    def _dock(self) -> list[Node]:
        """The working line, a notice if there is one, and the composer."""
        app = self._app
        above: list[Node] = []
        if app.drafts_label:
            above.append(
                ui.text(
                    app.drafts_label,
                    key="drafts",
                    tone="muted",
                    on_click=None if app.agent.queued else lambda _: app.dequeue(),
                )
            )
        if app.agent.queued:
            above.append(_queue(app))
        stages, form = app.chat.shown_todo, app.form
        busy = app.is_busy and not form
        if busy or stages:
            key = (
                f"compacting{len(app.chat.compactions)}"
                if app.agent.compacting
                else f"working{len(app.chat.turns)}"
            )
            above.append(
                ui.row(
                    _working(key, app.agent.working_label) if busy else None,
                    checklist(stages, hud=True) if stages else None,
                    key="activity",
                    role="omp.hud.activity",
                    align="center",
                    gap="sm",
                )
            )
        if form:
            above.append(card(form, "dock.stack", app.interrupt))
        if app.notice:
            above.append(ui.md(app.notice, key="notice"))
        if app.preparing:
            above.append(ui.text("Preparing attachments…", key="preparing"))
        if self._files is not app.attachments:
            self._files = app.attachments
            self._tray = self._transcript.tray(app) if self._files else None
        if above:
            # Keeps clear of the labels on the composer's context line.
            above.append(ui.spacer("lg", key="gap"))

        editor = ui.editor(
            self._composer.text or self._used,
            key="editor",
            cursor=self._composer.cursor,
            placeholder=app.hint,
            ghost=f"{app.suggestion}  ⇥" if app.suggestion else "",
            max_lines=12,
            sendable=not app.preparing,
            typeahead=bool(self._completions.title),
            grow=1,
            on_edit=self._composer.edit,
            on_undo=lambda _: self._composer.undo(),
            on_send=lambda event: self._send(event.text or ""),
            on_focus=lambda _: self._surface.focus(_EDITOR),
        )
        composer = ui.col(
            self._context(),
            self._tray,
            ui.row(editor, key="line", role="omp.composer.line"),
            self._bar(),
            key="composer",
            role="omp.editor",
        )
        return [*above, composer]

    def _bar(self) -> Node:
        app = self._app
        model = ui.row(
            ui.icon("model", key="icon"),  # pyright: ignore[reportArgumentType]
            ui.text(app.model_label, key="name"),
            key="model",
            title="Choose a model  ^L",
            role="omp.composer.model",
            align="center",
            gap="xs",
            on_click=lambda _: self._toggle_picker(),
        )
        label, level = app.effort
        effort = ui.row(
            ui.effort(level.value, key="glyph"),
            ui.text(label, key="level"),
            key="effort",
            role="omp.composer.effort",
            align="center",
            gap="xs",
            title="How hard to think  ⇧⇥",
            on_click=lambda _: app.chat.cycle_effort(),
        )
        if app.is_busy:
            submit = ui.text(
                "Stop",
                key="stop",
                role="omp.composer.stop",
                tone="error",
                title="Stop  esc",
                on_click=lambda _: app.interrupt(),
            )
        else:
            submit = ui.kbd(
                "enter",
                key="send",
                role="omp.composer.send",
                title="Send  ⏎",
                on_click=lambda _: self._click_send(),
            )
        return ui.row(
            ui.text(
                "+ Attach",
                key="attach",
                title="Attach files  ^T",
                on_click=lambda _: app.begin_attach(),
            )
            if not (app.is_busy or app.preparing)
            else None,
            model,
            effort,
            ui.text([span(plan[0], "muted")], key="plan", title=plan[1], href=USAGE_URL)
            if (plan := app.plan)
            else None,
            ui.text(
                [span(app.jobs_label, "muted")],
                key="jobs",
                title="What runs in the background",
                on_click=lambda _: app.show_jobs(),
            )
            if app.jobs_label
            else None,
            self._facts(),
            submit,
            key="bar",
            role="omp.composer.bar",
            align="center",
            gap="sm",
        )

    def _context(self) -> Node | None:
        """The context used, as a line along the composer's top edge."""
        chat = self._app.chat
        if chat.model is None or chat.model.context_len is None:
            return None
        length = chat.model.context_len
        share = min(chat.used / length, 1.0)
        title = f"{chat.used} of {length} tokens used"
        total = [span(tokens(length))]
        if times := len(chat.compactions):
            total.append(span(f" ×{times}", "dim"))
            title += f"\nCompacted {times}×"
        marks: list[ui.MeterMark] = []
        if chat.compact_at is not None:
            marks.append(
                {
                    "at": chat.compact_at / length,
                    "icon": "wand",
                    "title": f"Compacts at {tokens(chat.compact_at)} tokens",
                }
            )
        return ui.meter(
            share,
            f"{share:.0%}",
            key="context",
            role="omp.composer.context",
            style="bar",
            marks=marks,
            thresholds={"warn": 0.5, "bad": 0.9},
            total=total,
            title=title,
        )

    def _facts(self) -> Node:
        """Speed of the last reply. Always there, as it also fills the bar."""
        turns = self._app.chat.turns
        speed = turns[-1].speed if turns else None
        return ui.status(
            ui.seg(f"{speed:.0f} tok/s", key="speed", side="right") if speed is not None else None,
            key="facts",
            role="omp.composer.extras",
            transparent=True,
            grow=1,
        )


def _queue(app: App) -> Node:
    """Pending messages, not part of the transcript until the model takes them."""
    rows: list[Node] = []
    messages = app.queue_rows
    if earlier := len(app.agent.queued) - len(messages):
        rows.append(ui.text(f"+{earlier} earlier", key="earlier", tone="muted"))
    edit = ui.row(
        ui.kbd("alt", "up"),
        ui.text("Edit"),
        key="edit",
        role="omp.queue.edit",
        gap="xs",
        align="center",
        title="Edit last queued message  ⌥↑",
        on_click=lambda _: app.dequeue(),
    )
    for index, entry in enumerate(messages):
        kind = "follow-up" if entry.follow_up else "steering"
        rows.append(
            ui.row(
                ui.icon(
                    "check" if entry.delivered else "clock" if entry.follow_up else "send",
                    key="icon",
                    role=f"omp.queue.icon.{kind}",
                ),
                ui.text(entry.preview, key="text", wrap="none", truncate="end", grow=1),
                edit if index == len(messages) - 1 and not entry.delivered else None,
                key=f"item{index}",
                role="omp.queue.item",
                gap="sm",
                align="center",
                title="The model has it and answers next"
                if entry.delivered
                else "Follow up after this task"
                if entry.follow_up
                else "Steer at the next step",
            )
        )
    return ui.col(*rows, key="queue", role="omp.queue", gap="xs")


def _working(key: str, label: str) -> Node:
    """The line over the composer while something is on its way. A new key starts
    the timer over."""
    return ui.row(
        ui.spinner(key="spinner", style="starburst", tone="accent"),
        ui.elapsed(0, key="time"),
        ui.text("·", key="sep", role="omp.working.sep"),
        ui.shimmer(label, key="label", role="omp.working.label"),
        key=key,
        role="omp.working",
        align="center",
        gap="sm",
    )
