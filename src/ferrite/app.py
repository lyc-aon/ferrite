"""The chat as the user works with it: its state, and what commands do to it.

`tern` and `tui` each show it in their own way.
"""

import asyncio
import os
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import suppress
from enum import Enum, auto
from pathlib import Path
from typing import Any, Protocol

from ferrite import clipboard, guidance, naming, rewind, sessions, store, suggest
from ferrite.agent import Agent, Queued
from ferrite.attachments import Attachment, dropped, paths, prepare
from ferrite.backends import Backends, Catalog, Settings
from ferrite.backends.responses import USAGE_URL
from ferrite.chat import CONTINUE, Chat, Phase, Prompt
from ferrite.completion import COMMANDS
from ferrite.errors import FerriteError
from ferrite.login import Choice, Menu, Operation, choices
from ferrite.models import Answer, Effort, Event, Json, Model, Provider, Thinking
from ferrite.preferences import Panel, Row
from ferrite.questions import Form
from ferrite.usage import Usage, resets

SETTINGS = "settings.json"

HELP = """\
**/settings** preferences · **/mcp** tool servers · **/model** or **^L** model · \
**/login** accounts · **/logout** sign out · **/usage** what is left of your plans

**/** find a command · **@** find a file · **Tab** complete a path · **↑/↓** select · \
**Tab** or **Enter** insert · **Esc** dismiss

Drop or paste files to attach them · **^V** attach a copied file or picture · **^T** or \
**/attach PATH** type a path · **/detach N** remove one · **/detach** clear files

**/new** new conversation · **/resume** go on with an earlier one · **/rename** name this one · \
**/compact** shorten a long one · **/jobs** what runs in the background · **.** continue this task

**/rewind** or **Esc Esc** on empty · edit an earlier message in a separate chat, not files

**/agents** AGENTS.md instructions · **/effort** how hard to think · **/suggest** suggestions \
on or off · **/quit** exit

While working: **Enter** queue a steer · **Enter on empty** send a pending steer now · \
**Ctrl+Enter** or **Ctrl+Q** follow up afterwards · \
**Alt+↑** or **Shift+↑** edit the last queued message

**⇧⇥** next effort level · **⇧⏎** new line · **↑** earlier messages · **esc** stop a reply"""


class Start(Enum):
    """Which chat to start with."""

    NEW = auto()
    CONTINUE = auto()
    """The last one in this folder."""
    RESUME = auto()
    """One the user picks."""


class View(Protocol):
    """What shows the app."""

    more_help: str
    """Added to `/help`: what is special to this view."""

    @property
    def draft(self) -> str:
        """The message being written."""
        ...

    def put_draft(self, text: str) -> None: ...

    def changed(self, *, transcript_only: bool = False) -> None:
        """A streamed chunk needn't invalidate the composer and controls."""
        ...

    def show_panel(self, panel: Panel) -> None: ...

    def show_usage(self, usage: Usage, refresh: Callable[[], object]) -> None: ...

    def show_models(self, menu: Menu | None = None) -> None: ...

    def ask_key(self, choice: Choice) -> None:
        """Lets the user paste an API key, without showing it, and connects with it."""
        ...

    def show_chats(self) -> None:
        """Lets the user choose an earlier chat."""
        ...

    def show_rewind(self, messages: list[rewind.Message]) -> None: ...


_REPLACE_THE_CHAT = ("/new", "/resume", "/compact")


def _is_command(text: str) -> bool:
    """Not a message that begins with a path. The model must never get one by accident."""
    name, *more = text.split() or [""]
    return name in COMMANDS or (name.startswith("/") and "/" not in name[1:] and not more)


class App:
    """Everything here runs on one event loop, so nothing needs locks: work in
    the background changes the state itself, then tells the view."""

    def __init__(
        self,
        backends: Backends,
        chat: Chat,
        settings: Settings,
        wanted: str | None = None,
        *,
        explicit_server: bool = False,
    ) -> None:
        self.chat = chat
        self.chat.settings = settings
        self.chats = 0
        """Counts the chats there were, so that views notice when one is left."""
        self.catalog = Catalog()
        self.notice: str | None = None
        """Shown above the composer until the next message, as Markdown."""
        self.session = sessions.Session()
        self.attachments: tuple[Attachment, ...] = ()
        self._drafts: list[Prompt] = []
        """Unsent messages recovered on stop. Never delivered automatically."""
        self._escape_at: float | None = None
        self._rewound_steer = False
        self._before_attach: str | None = None
        self._incoming: list[tuple[list[str] | None, Callable[[], bool]]] = []
        """Files to add, or `None` for what is on the clipboard, with what to
        do if that has none. It returns whether it did anything."""
        self._preparing: asyncio.Task[None] | None = None
        self.agent = Agent(
            backends,
            chat,
            on_event=self._on_event,
            on_problem=self._tell,
            on_job_end=self._job_ended,
            on_mcp_change=lambda: self.view.changed(),
            attended=True,
        )
        self.view: View
        self._backends = backends
        self._settings = settings
        self._explicit_server = explicit_server
        self._wanted = wanted
        """The model named on the command line, until it has been looked up."""
        self._unsaved = False
        """Saving failed, and the user knows."""
        self._suggestion: str | None = None
        """A guess at the next message, offered while the composer is empty."""
        # What goes on in the background.
        self._work: asyncio.Task[None] | None = None
        self._loading: asyncio.Task[None] | None = None
        self._naming: asyncio.Task[None] | None = None
        self._suggesting: asyncio.Task[None] | None = None
        self._login: asyncio.Task[None] | None = None
        self._others: set[asyncio.Task[None]] = set()

    def start(self, view: View, start: Start) -> None:
        self.view = view
        self._load_guidance()
        match start:
            case Start.NEW:
                pass
            case Start.CONTINUE:
                files = self.attachments
                self._continue_last()
                self.attachments = files
            case Start.RESUME:
                view.show_chats()
        self.catalog = self._backends.cached()
        if self.chat.model is None:
            self.chat.model = self.catalog.startup(
                self._wanted, self._settings, explicit_server=self._explicit_server
            )
        self._load_catalog()

    def close(self) -> None:
        """Leaves everything in good order."""
        if self._loading:
            self._loading.cancel()
        self._stop_preparing()
        if self._login:
            self._login.cancel()
        self.stop()
        self.agent.end()
        self.save()
        self.session.close()

    # What the views show

    @property
    def is_busy(self) -> bool:
        """Whether a reply or a compaction is on its way."""
        return self._work is not None

    @property
    def is_loading(self) -> bool:
        """Whether the catalog is on its way."""
        return self._loading is not None

    @property
    def title(self) -> str:
        return self.session.name or "ferrite"

    @property
    def model_label(self) -> str:
        if self.chat.model:
            return self.chat.model.name
        return "Looking for models…" if self.is_loading else "No model"

    @property
    def effort(self) -> tuple[str, Effort]:
        """The effort level to show, and the one it comes down to: they differ
        once auto has picked one."""
        effort = self.chat.effort
        picked = self.chat.turns[-1].picked if self.chat.turns else None
        if effort == Effort.AUTO and picked:
            return f"auto · {picked}", picked
        return effort, effort

    @property
    def plan(self) -> tuple[str, str] | None:
        """What is left of the ChatGPT plan, in short and in full, if it is in use."""
        if self.chat.model is None or self.chat.model.provider != Provider.CHATGPT:
            return None
        limits = self._backends.chatgpt.limits
        if not limits:
            return "ChatGPT plan", "Manage usage in ChatGPT"
        # The one to run out first.
        left = min(limit.left for limit in limits)
        return f"ChatGPT plan · {left}% left", "\n".join(
            ", ".join(filter(None, (f"{x.name}: {x.left}% left", resets(x)))) for x in limits
        )

    @property
    def hint(self) -> str:
        """What the empty message field says."""
        if self.form:
            return "Type an answer of your own, or pick one with ↑↓ and Enter"
        if self.can_interrupt:
            return "Enter again to interrupt and send it now"
        return "Enter to steer · Ctrl+Enter to follow up" if self.is_busy else "Message"

    @property
    def jobs_label(self) -> str:
        """How many commands run in the background."""
        count = len(self.agent.jobs.running)
        return f"{count} job{'s' if count > 1 else ''}" if count else ""

    @property
    def suggestion(self) -> str | None:
        """The guess to show now."""
        return None if self.is_busy or self.view.draft or self.attachments else self._suggestion

    @property
    def waiting_prompt(self) -> Prompt | None:
        """A prompt that will be sent once the chat is compacted."""
        waiting = self.agent.waiting
        if self.agent.compacting and isinstance(waiting, Prompt):
            return waiting
        return None

    # Questions from the model

    @property
    def form(self) -> Form | None:
        return self.agent.form

    def answer(self, text: str) -> bool:
        """What the user wrote answers the open question; nothing takes the marked
        option. Returns whether there was a question."""
        form = self.form
        if form is None or self.preparing or _is_command(text):
            return False
        if self.attachments:
            # Files only go with a message, which is sent right after the answers.
            form.current.own = "See my next message."
            form.submit()
            return False
        if text.strip():
            form.write(text)
        else:
            form.enter()
        self.view.changed()
        return True

    def form_key(self, key: str) -> bool:
        """Moves around the form while the message field is empty. Returns whether
        the key was for that."""
        form = self.form
        if form is None or self.view.draft:
            return False
        match key:
            case "up" | "down":
                form.move(1 if key == "down" else -1)
            case "tab" | "right":
                form.switch(1)
            case "shift+tab" | "left":
                form.switch(-1)
            case "space":
                form.choose(form.current.marked)
            case _:
                return False
        self.view.changed()
        return True

    # Messages and commands

    @property
    def preparing(self) -> bool:
        return self._preparing is not None

    def begin_attach(self) -> None:
        """Let the user enter paths without replacing a half-written message."""
        if self._before_attach is None and not (self._login or self.preparing or self.is_busy):
            self._before_attach = self.view.draft
            self.view.put_draft("/attach ")
            self.notice = "Type a path, or drop or paste files · **Enter** add · **Esc** cancel"
            self.view.changed()

    def _restore_draft(self) -> None:
        if self._before_attach is not None:
            self.view.put_draft(self._before_attach)
            self._before_attach = None
            self.notice = None

    def paste(self, text: str) -> bool:
        """Attaches pasted or dropped files. Returns `False` for text, which
        belongs in the message."""
        names = dropped(text)
        if text and not names:
            return False
        if self.view.draft.startswith("/attach"):
            if self._before_attach is None or self.view.draft.strip() != "/attach":
                # Among names typed by hand.
                return False
            self._restore_draft()
        # Terminals that cannot pass on a picture paste nothing.
        self._attach(names or None)
        return True

    def paste_clipboard(self, otherwise: Callable[[], bool] = lambda: False) -> None:
        """Attaches the files or picture on the clipboard."""
        self._attach(None, otherwise)

    def _attach(
        self, names: list[str] | None, otherwise: Callable[[], bool] = lambda: False
    ) -> None:
        self._incoming.append((names, otherwise))
        if self._preparing is None:
            self.notice = None
            self._preparing = self._spawn(self._prepare())
        self.view.changed()

    async def _prepare(self) -> None:
        try:
            while self._incoming:
                names, otherwise = self._incoming.pop(0)
                try:
                    if names is None:
                        names = await asyncio.to_thread(clipboard.files)
                    if names:
                        found = await asyncio.to_thread(prepare, names, self.attachments)
                        # A message that could not be sent may have come back meanwhile.
                        files = {file.path: file for file in (*self.attachments, *found)}
                        self.attachments = tuple(files.values())
                    elif not otherwise():
                        self.notice = "There is no file or picture on the clipboard."
                except FerriteError as error:
                    self.notice = str(error)
                self.view.changed()
        finally:
            if self._preparing is asyncio.current_task():
                self._preparing = None

    def _stop_preparing(self) -> None:
        self._incoming.clear()
        if self._preparing:
            self._preparing.cancel()
            self._preparing = None

    def detach(self, file: Attachment) -> None:
        if not self.preparing:
            self.attachments = tuple(f for f in self.attachments if f is not file)
            self.view.changed()

    def _prompt(self, text: str) -> Prompt:
        files, self.attachments = self.attachments, ()
        return Prompt(prompt=text, attachments=files)

    def submit(self, text: str) -> bool:
        """Runs a command or sends a message. Returns `False` to quit."""
        text = text.strip()
        if self._login and text not in ("/quit", "/exit"):
            self.view.put_draft(text)
            return True
        if self.preparing:
            self.view.put_draft(text)
            return True
        if self._before_attach is not None:
            self._restore_draft()
            text = "/attach " + text.removeprefix("/attach").strip()
        self.notice = None
        self._drop_suggestion()
        command, _, argument = text.partition(" ")
        if self.is_busy and command in _REPLACE_THE_CHAT:
            self.notice = f"**{command}** has to wait until Ferrite is done. **esc** stops it."
            self.view.changed()
            return True
        match command, argument.strip():
            case ".", "" if not self.attachments:
                self._continue_task()
            case "/attach", names:
                try:
                    self._attach(paths(names))
                except FerriteError as error:
                    self.notice = str(error)
            case "/detach", "":
                self.attachments = ()
            case "/detach", number:
                if number in map(str, range(1, len(self.attachments) + 1)):
                    self.detach(self.attachments[int(number) - 1])
                else:
                    self.notice = "Use **/detach N** with a file number, or **/detach** for all."
            case "/quit" | "/exit", "":
                return False
            case "/help", "":
                self.notice = f"{HELP}\n\n{self.view.more_help}".strip()
            case "/settings", "":
                self.view.show_panel(Panel("Settings", self._preferences))
            case "/mcp", action:
                self._mcp(action)
            case "/agents", action:
                self._agents(action)
            case "/new", "":
                self._leave_chat()
                self._load_guidance()
            case "/rename", name:
                self._rename(name)
            case "/resume", "":
                self.view.show_chats()
            case "/rewind", "":
                self._pick_message()
            case "/rewind", _:
                self.notice = "Use **/rewind** on its own, then type to search."
            case "/compact", focus:
                self._compact(focus)
            case "/jobs", what:
                self.show_jobs(what)
            case "/usage", "":
                usage = Usage(self._backends, lambda: self.view.changed())
                self.view.show_usage(usage, lambda: self._spawn(usage.check()))
                self._spawn(usage.check())
            case "/suggest", "":
                self._toggle_suggestions()
            case "/model", "":
                self.choose_model()
            case "/login" | "/logout", _:
                self.accounts(command[1:], argument.split())
            case "/effort", "":
                self.chat.cycle_effort()
            case "/effort", level:
                try:
                    self.chat.set_effort(level)
                except FerriteError as error:
                    self.notice = str(error)
            case _ if _is_command(text):
                self.notice = f"Unknown command `{text}`. Try **/help**."
            case "", "" if not self.attachments:
                pass
            case _:
                self._ask(text)
        self.view.changed()
        return True

    def can_send(self, text: str) -> bool:
        if self._login:
            return text.strip() in ("/quit", "/exit")
        return not self.preparing and bool(text.strip() or self.attachments)

    def send(self, text: str, *, follow_up: bool = False) -> bool:
        """Submits what the user wrote, if `can_send`. Returns `False` to quit."""
        if not self.is_busy or _is_command(text):
            return self.submit(text)
        if text.strip() == "." and not self.attachments:
            self._continue_task()
        else:
            self.agent.queue(Queued(self._prompt(text.strip()), follow_up))
        self.view.changed()
        return True

    def _continue_task(self) -> None:
        """Resume without queuing a prompt or interrupting tools, retries or compaction."""
        if self._work:
            live = self.chat.live
            if not live or live.phase == Phase.CALLING or self.agent.retrying:
                return
            if self.agent.next_steer is not None:
                self.steer_now()
                return
            self._work.cancel()
            self.chat.stop()
        elif not self.chat.turns and not self.chat.compactions:
            self.notice = "Nothing to continue yet."
            return
        elif self.chat.model is None:
            self.notice = "No model chosen. **/model** choose one · **/login** accounts"
            return
        self.agent.waiting = CONTINUE
        self._start_work(lambda: self.agent.run(CONTINUE))

    def steer_now(self) -> None:
        """Empty Enter delivers a pending steer without waiting for the reply or for
        tools. Never cancels a compaction."""
        index = self.agent.next_steer
        live = self.chat.live
        if not self.can_interrupt or index is None or not live or not self._work:
            return
        if live.phase == Phase.CALLING:
            # It goes with the results there are.
            self.agent.cut_tools()
            return
        # Esc would also recover the whole queue. Leave the other messages alone.
        self._work.cancel()
        self.agent.retrying = None
        self.chat.stop(steered=True)
        prompt = self.agent.queued.pop(index).prompt
        waiting = self.agent.waiting = prompt.model_copy(update={"steering": True})
        self._start_work(lambda: self.agent.run(waiting))
        self.view.changed()

    @property
    def can_interrupt(self) -> bool:
        """Whether a message waits that could go out at once."""
        waits = self.agent.next_steer is not None
        return waits and self.chat.live is not None and not self.preparing

    @property
    def queue_rows(self) -> list[Queued]:
        """Keep the newest few visible without pushing the chat off screen."""
        return self.agent.queued[-3:]

    @property
    def drafts_label(self) -> str:
        count = len(self._drafts)
        if not count:
            return ""
        return f"{count} unsent" + ("" if self.agent.queued else " · Alt+↑ to edit")

    def dequeue(self) -> None:
        """Edit the last queued message, keeping any draft and its files separate."""
        if self.preparing or self._before_attach is not None or self._login:
            return
        if self.agent.queued and self.agent.queued[-1].delivered:
            return
        if self.agent.queued:
            prompt = self.agent.queued.pop().prompt
        elif self._drafts:
            prompt = self._drafts.pop()
        else:
            return
        if self.view.draft or self.attachments:
            self._drafts.insert(0, self._prompt(self.view.draft))
        self.attachments = prompt.attachments
        self.view.put_draft(prompt.prompt)
        self.view.changed()

    def reset_escape(self) -> None:
        self._escape_at = None

    def escape(self, *, double: bool = False) -> None:
        """Only two idle presses count. Stopping a reply never arms rewind."""
        previous = self._escape_at
        self.reset_escape()
        if self.interrupt() or self.view.draft or self.attachments:
            return
        now = time.monotonic()
        if double or (previous is not None and now - previous <= 0.5):
            self._pick_message()
            self.view.changed()
        else:
            self._escape_at = now

    def interrupt(self) -> bool:
        """Stops what is going on. Returns whether anything was."""
        if self._before_attach is not None:
            self._restore_draft()
        elif self._preparing:
            self._stop_preparing()
        elif self.is_busy:
            self.stop()
        elif self._login:
            self._login.cancel()
            self._login = None
            self.notice = None
        else:
            return False
        self.view.changed()
        return True

    def stop(self) -> None:
        if self._work:
            self._work.cancel()
            self._work = None
        self._settle()

    def _settle(self) -> None:
        """Keep unsent messages for editing, without overwriting a newer draft."""
        if unsent := self.agent.stop():
            self._drafts.extend(reversed(unsent))
            if not self.view.draft and not self.attachments:
                self.dequeue()

    def _on_event(self, event: Event | None) -> None:
        if event is None and not self.agent.retrying:
            # A turn may be complete.
            self.save()
        self.view.changed(transcript_only=isinstance(event, Answer | Thinking))

    def _ask(self, prompt: str) -> None:
        if self.chat.model is None:
            self.notice = (
                "Still looking for models; send again in a moment."
                if self.is_loading
                else "No model chosen. **/model** choose one · **/login** accounts"
            )
            self.view.put_draft(prompt)
            return
        # Already here, so that it comes back if this is stopped before it starts.
        waiting = self._prompt(prompt)
        if self._rewound_steer:
            waiting = waiting.model_copy(update={"steering": True})
        self.agent.waiting = waiting
        self._start_work(lambda: self.agent.run(waiting))

    def _compact(self, focus: str) -> None:
        try:
            plan = self.chat.plan_compaction(extra=self.agent.mcp.available, focus=focus)
        except FerriteError as error:
            self.notice = f"Nothing done: {error}."
        else:
            self._start_work(lambda: self.agent.compact(plan))

    def _start_work(self, work: Callable[[], Awaitable[None]]) -> None:
        async def then_follow_up() -> None:
            # Textual starts tasks eagerly. Set _work before a fast reply can
            # finish and clear it, and let an interrupted stream unwind first.
            await asyncio.sleep(0)
            await work()
            self._work = None
            self._settle()
            self.save()
            if self._pass_on_news():
                return
            # Uses the pause after a reply.
            self._suggest()
            self._name()

        self.reset_escape()
        self._rewound_steer = False
        self._work = self._spawn(then_follow_up())

    # Jobs

    def _job_ended(self) -> None:
        self._pass_on_news()
        self.view.changed()

    def _pass_on_news(self) -> bool:
        """Has the model go on once a job has ended. Not after the user stopped
        it, or if it cannot be reached: it hears of it later then."""
        turns = self.chat.turns
        ready = not self._work and not self._login and turns and turns[-1].phase == Phase.DONE
        if not ready or not (news := self.agent.jobs.news()):
            return False
        self._drop_suggestion()
        waiting = self.agent.waiting = Prompt(prompt=news.text, label=news.label)
        self._start_work(lambda: self.agent.run(waiting))
        return True

    def show_jobs(self, argument: str = "") -> None:
        jobs = self.agent.jobs
        match argument.split():
            case []:
                lines = [f"**{job.number}** `{job.command}` · {job.state}" for job in jobs.running]
                lines.append("**/jobs stop N** stop one · **/jobs stop** stop all")
                self.notice = "\n\n".join(lines) if jobs.running else "Nothing in the background."
            case ["stop"]:
                self.notice = None if jobs.stop() else "Nothing in the background."
            case ["stop", number] if number.isdecimal() and jobs.stop(int(number)):
                pass
            case _:
                self.notice = "Use **/jobs**, **/jobs stop** or **/jobs stop N**."
        self.view.changed()

    # Models

    def choose_model(self) -> None:
        """Opens the list of models, and looks for new ones meanwhile."""
        self.notice = None
        if not self.is_loading:
            self._load_catalog()
        self.view.show_models()

    def pick_model(self, model: Model) -> None:
        self.chat.model = model
        self._settings.model = (model.provider, model.id)
        self._remember(model=self._settings.model)
        self.view.changed()

    def _load_catalog(self) -> None:
        if self._loading:
            self._loading.cancel()
        self._loading = self._spawn(self._find_models())

    async def _find_models(self) -> None:
        # Textual may run a task as soon as it is created, even during mount.
        await asyncio.sleep(0)
        refreshed: set[Provider] = set()

        def ready(provider: Provider, models: list[Model]) -> None:
            refreshed.add(provider)
            # A saved preference or the first-priority server can be used now.
            if self.chat.model is not None:
                return
            if provider == Provider.SERVER or (self._settings.model and self._wanted is None):
                match = Catalog(models).preferred(self._wanted, self._settings)
                if match:
                    self.chat.model = match
                    self.view.changed()

        catalog = await self._backends.catalog(ready)
        self.catalog = catalog
        self._loading = None
        wanted, self._wanted = self._wanted, None
        current = self.chat.model
        if current is None:
            try:
                self.chat.model = catalog.choose(wanted, self._settings)
            except FerriteError as error:
                # While signing in, the notice says how to go on.
                if not self._login:
                    self.notice = (
                        f"No model yet: {error}\n\n**/model** try again · **/login** accounts"
                    )
        elif current.provider in refreshed:
            updated = catalog.find(current.provider, current.id)
            if updated == current:
                return
            # Never switch models behind a draft or change limits mid-turn.
            while self._work and self.chat.model is current and self.catalog is catalog:
                await asyncio.wait([self._work])
            if self.chat.model is current and self.catalog is catalog:
                self.chat.model = updated
                if not updated and not self._login:
                    self.notice = "That model is no longer listed. Choose another with **/model**."

    # Accounts

    def accounts(self, command: str = "login", args: list[str] | None = None) -> None:
        if self._login:
            self.notice = "A sign-in is in progress. Press Esc to cancel it."
            return
        try:
            selected = choices(self._backends.accounts, command, args or [])
        except FerriteError as error:
            self._tell(str(error))
            return
        if isinstance(selected, Menu):
            self.view.show_models(selected)
        else:
            self.connect(selected)

    def connect(self, choice: Choice, key: str | None = None) -> None:
        if self._login or self.is_busy:
            self._tell("Stop the current operation before changing accounts.")
            return
        if choice.operation == Operation.KEY and key is None:
            self.view.ask_key(choice)
            return
        self._drop_suggestion()
        if self._naming:
            self._naming.cancel()
            self._naming = None
        self._login = self._spawn(self._connect(choice, key or ""))

    async def _connect(self, choice: Choice, key: str) -> None:
        def launch(url: str) -> None:
            self._tell(f"Continue in the browser: <{url}> · **esc** cancel")
            open_browser(url)

        # As in `_find_models`. It could end before `_login` is set.
        await asyncio.sleep(0)
        try:
            notice = await choice.run(launch, key)
        except (FerriteError, OSError) as error:
            self._tell(f"Could not change accounts: {error}")
            return
        finally:
            if self._login is asyncio.current_task():
                self._login = None
        provider = choice.auth.service.provider
        if self.chat.model and self.chat.model.provider == provider:
            self.chat.model = None
        self.catalog = Catalog()
        self._load_catalog()
        if choice.operation != Operation.LOGOUT:
            self.choose_model()
            if provider == Provider.CHATGPT:
                notice += f" Usage counts toward your plan. [Manage usage]({USAGE_URL})"
        self._tell(notice)

    # Suggestions

    def _suggest(self) -> None:
        """Asks the model what the user might say next."""
        if self._settings.suggests and not self.view.draft and not self.attachments:
            aside = self.chat.aside(suggest.PROMPT)
            if aside:
                self._suggesting = self._spawn(self._guess(*aside))

    async def _guess(self, provider: Provider, body: Json) -> None:
        if (reply := await self._ask_aside(provider, body)) is not None:
            self._suggestion = suggest.parse(reply)
        self._suggesting = None

    def _drop_suggestion(self) -> None:
        self._suggestion = None
        if self._suggesting:
            self._suggesting.cancel()
            self._suggesting = None

    def _toggle_suggestions(self) -> None:
        on = not self._settings.suggests
        self.notice = (
            "Suggestions are on: a guess at your next message after each reply. **⇥** takes it."
            if on
            else "Suggestions are off."
        )
        self._settings.suggest = on
        self._remember(suggest=on)
        if on:
            self._suggest()

    # Names

    def _name(self) -> None:
        """Asks for a name for the chat, or whether the one it has still fits."""
        turns = self.chat.turns
        done = bool(turns) and turns[-1].phase == Phase.DONE
        if done and not self._naming and self.session.wants_name(sessions.prompts(turns)):
            self._ask_name()

    def _ask_name(self) -> None:
        if self.chat.model is None:
            return
        model = naming.choose_model(self.chat.model, self.catalog.models)
        name, own = self.session.name, self.session.own_name
        body = naming.request(model, self.chat.digest(), name, own=own)
        self._naming = self._spawn(self._label(model.provider, body))

    async def _label(self, provider: Provider, body: Json) -> None:
        reply = await self._ask_aside(provider, body)
        self._naming = None
        if reply is None or (label := naming.parse(reply)) is None:
            return
        own = self.session.own_name
        if name := label.name(self.session.name, own=own):
            self._set_name(name, own=own)

    def _rename(self, name: str) -> None:
        """Gives the chat the user's own name for it."""
        cleaned = naming.clean(name)
        if cleaned is None:
            self.notice = "Write the name after it, as in **/rename Porto trip**"
            return
        if self._naming:
            self._naming.cancel()
        self._set_name(cleaned, own=True)
        # For the icon.
        self._ask_name()

    def _set_name(self, name: str, *, own: bool) -> None:
        try:
            self.session.set_name(name, own=own)
        except FerriteError as error:
            self._not_saved(error)

    # Instructions

    def _load_guidance(self) -> None:
        if self.chat.system is None:
            self.chat.guidance = guidance.discover()
            if report := self.chat.guidance.report(brief=True):
                self.notice = "\n\n".join(filter(None, (self.notice, report)))

    def _agents(self, action: str) -> None:
        if self.chat.system is not None:
            self.notice = "**--system** replaces the default instructions, including AGENTS.md."
            return
        if action == "reload":
            self._load_guidance()
        elif action:
            self.notice = "Use **/agents** or **/agents reload**."
            return
        self.notice = self.chat.guidance.report()

    # Saved chats

    def save(self) -> None:
        if self._unsaved:
            return
        try:
            self.session.save(self.chat)
        except (FerriteError, OSError) as error:
            self._not_saved(error)

    def _not_saved(self, error: Exception) -> None:
        self._unsaved = True
        self.notice = f"This chat is not being saved: {error}"

    def _can_rewind(self) -> bool:
        if self.is_busy or self.preparing or self._login or self.agent.jobs.running:
            self.notice = "Wait until Ferrite and any background jobs have finished."
        elif self.view.draft or self.attachments:
            self.notice = "Clear the draft and attachments before rewinding."
        elif self._unsaved:
            self.notice = "Can't rewind because the original chat isn't being saved."
        else:
            return True
        return False

    def _pick_message(self) -> None:
        if self._can_rewind():
            if messages := rewind.messages(self.chat.turns):
                self.view.show_rewind(messages)
            else:
                self.notice = "No messages to rewind to yet."

    def rewind_to(self, message: rewind.Message) -> None:
        """Keep the original, and put just the selected message back in the editor."""
        index = message.index
        if not self._can_rewind():
            self.view.changed()
            return
        if index >= len(self.chat.turns) or self.chat.turns[index].input is not message.prompt:
            return
        self.save()  # Esc may have just ended a turn.
        if self._unsaved:
            self.view.changed()
            return
        title = f"Rewind #{message.number}"
        if index and (first := self.chat.turns[0].prompt):
            title = naming.clean(f"{title} · {first}") or title
        try:
            prefix = self.session.before(self.chat, index, title)
        except (FerriteError, OSError) as error:
            self.notice = f"Could not rewind: {error}"
        else:
            rules = self.chat.guidance
            self._leave_chat(keep_drafts=True)
            self.chat.guidance = rules
            self.session = prefix.session
            self.chat.turns = prefix.turns
            self.chat.compactions = prefix.compactions
            self.chat.used = prefix.used
            self._rewound_steer = message.prompt.steering
            self.attachments = message.prompt.attachments
            self.view.put_draft(message.prompt.prompt)
            self.notice = "New chat · original in **/resume** · files unchanged"
        self.view.changed()

    def _leave_chat(self, *, keep_drafts: bool = False) -> None:
        """Leaves the chat, which stays on disk, for an empty one."""
        self._restore_draft()
        self._stop_preparing()
        self.stop()
        self.agent.end()
        if not keep_drafts:
            self._drafts.clear()
        self.reset_escape()
        self._rewound_steer = False
        self.attachments = ()
        self.save()
        self._drop_suggestion()
        if self._naming:
            self._naming.cancel()
            self._naming = None
        self.session.close()
        self.session = sessions.Session()
        self._unsaved = False
        self.chat.clear()
        self.chats += 1

    def _continue_last(self) -> None:
        here = Path.cwd()
        last = next((chat for chat in sessions.summaries() if chat.folder == here), None)
        if last:
            self.open_chat(last.path)
        else:
            self.notice = "There is no earlier chat in this folder."

    def open_chat(self, path: Path) -> None:
        """Goes on with a saved chat, in its folder and with its model."""
        if self.session.path == path:
            return
        try:
            loaded = sessions.load(path)
        except FerriteError as error:
            self.notice = f"Could not open the chat: {error}"
            self.view.changed()
            return
        self._leave_chat()
        self.notice = None
        if loaded.folder != Path.cwd():
            folder = short_path(loaded.folder)
            try:
                os.chdir(loaded.folder)
                self.notice = f"Now working in {folder}, where this chat was."
            except OSError:
                self.notice = f"This chat was in {folder}, which is gone."
        if model := self.catalog.find(*loaded.model):
            self.chat.model = model
        elif self.chat.model is None and self._wanted is None:
            # The models are still loading. Only for this run.
            self._settings.model = loaded.model
        self.session = loaded.session
        self.chat.turns = loaded.turns
        self.chat.compactions = loaded.compactions
        self.chat.used = loaded.used
        self._load_guidance()
        self._suggest()
        self.view.changed()

    # MCP servers

    def _mcp(self, action: str = "") -> None:
        hub = self.agent.mcp
        if action == "help":
            self._mcp_help()
            return
        try:
            if action == "reload":
                hub.reload()
            elif action:
                hub.configure(action)
        except (FerriteError, OSError) as error:
            self._tell(str(error))
            return
        if hub.problem:
            self._tell(hub.problem)
            return
        if not hub.servers:
            self._mcp_help()
            return
        if self._settings.access == "Full":
            hub.start()
        self.view.show_panel(Panel("MCP servers & tools", self._mcp_rows))
        self.view.changed()

    def _mcp_help(self) -> None:
        self._tell(
            "**/mcp add NAME COMMAND [ARGS…]** local · **/mcp add NAME HTTPS_URL** remote\n\n"
            "**/mcp auth NAME ENV_VAR** bearer token from environment · **/mcp remove NAME** · "
            "**/mcp reload** reconnect\n\n"
            "Only enable servers you trust. Local commands run as you. "
            "Select a server to turn it on, then allow individual tools. Requires Full access."
        )

    def _mcp_rows(self) -> list[Row]:
        hub = self.agent.mcp
        full = self._settings.access == "Full"

        def toggle(name: str, tool: str | None = None) -> Callable[[int], None]:
            def change(step: int) -> None:
                try:
                    hub.change(name, tool)
                except (FerriteError, OSError) as error:
                    self._tell(str(error))
                    return
                if full:
                    hub.start()
                self.view.changed()

            return change

        rows: list[Row] = []
        for name, server in hub.servers.items():
            link = hub.connections.get(name)
            status = link.status if link else "Paused" if server.enabled else "Off"
            kind = "HTTP" if server.url else "Local"
            rows.append(Row(f"{name} · {kind}", status, toggle(name)))
            if link:
                for tool in link.tools:
                    state = "Allowed" if tool in server.tools else "Blocked"
                    rows.append(Row(f"  ↳ {tool}", state, toggle(name, tool)))
        rows.append(Row("Setup & permissions", "Help", open=self._mcp_help))
        return rows

    # Settings

    def _preferences(self) -> list[Row]:
        settings = self._settings

        def option(label: str, key: str, values: tuple[object, ...], suffix: str = "") -> Row:
            current = settings.suggests if key == "suggest" else getattr(settings, key)
            display = ("On" if current else "Off") if isinstance(current, bool) else str(current)

            def change(step: int) -> None:
                value = values[(values.index(current) + step) % len(values)]
                self._remember(**{key: value})
                setattr(settings, key, value)
                if key == "effort":
                    self.chat.wanted = settings.effort
                elif key == "suggest":
                    self._drop_suggestion()
                    if settings.suggests:
                        self._suggest()
                elif key == "access" and settings.access != "Full":
                    self.agent.mcp.close()
                elif key in ("reasoning", "expand"):
                    self.chats += 1  # Redraw turns with their new display defaults.
                self.view.changed()

            return Row(label, display + suffix, change)

        toggle = (False, True)
        return [
            Row("Model", self.model_label, open=self.choose_model),
            option("Default effort", "effort", tuple(Effort)),
            option("Suggested messages", "suggest", toggle),
            option("Auto-compact at", "compact", (60, 70, 80, 90), "%"),
            option("Show reasoning", "reasoning", toggle),
            option("Expand tool results", "expand", toggle),
            option("Tool access", "access", ("Full", "Read only", "Off")),
            option("Parallel reads", "parallel", (1, 2, 4, 8)),
            option("Web search & pages", "web", toggle),
            Row("AGENTS.md", "Review", open=lambda: self.submit("/agents")),
            Row("MCP servers", "Manage", open=self._mcp),
        ]

    def _remember(self, **changes: object) -> None:
        """Saves changed settings for the next time. This run may have started
        with others than those saved, so only the changes go in."""
        path = store.path(SETTINGS)
        try:
            with store.locked(path):
                store.write(path, store.read(path, Settings).model_copy(update=changes))
        except (FerriteError, OSError) as error:
            self.notice = f"Could not save the settings: {error}"

    def _tell(self, notice: str) -> None:
        self.notice = notice
        self.view.changed()

    async def _ask_aside(self, provider: Provider, body: Json) -> str | None:
        """Asks for something the user did not ask for, so nobody needs to hear
        that it failed."""
        try:
            reply, _ = await self._backends.text(provider, body)
        except FerriteError:
            return None
        return reply

    def _spawn(self, work: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        """Runs `work` in the background, and tells the view when it is done."""

        def done(task: asyncio.Task[None]) -> None:
            self._others.discard(task)
            if not task.cancelled() and (error := task.exception()):
                # A mistake in ferrite. The chat should survive it.
                if task is self._work:
                    self._work = None
                    self.chat.fail(f"ferrite failed: {error!r}")
                    self._settle()
                self.notice = f"ferrite failed: {error!r}"
            self.view.changed()

        task = asyncio.create_task(work)
        # The loop itself only keeps a weak reference.
        self._others.add(task)
        task.add_done_callback(done)
        return task


def open_browser(url: str) -> None:
    """Failing is fine: the address is on screen too."""
    opener = "open" if sys.platform == "darwin" else "xdg-open"
    with suppress(OSError):
        subprocess.Popen(
            [opener, url],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def tokens(count: int) -> str:
    if count < 1000:
        return str(count)
    return f"{count / 1000:.1f}k" if count < 10_000 else f"{count // 1000}k"


def short_age(seconds: float) -> str:
    minutes = int(seconds) // 60
    if minutes < 1:
        return "now"
    if minutes < 60:
        return f"{minutes}m"
    return f"{minutes // 60}h" if minutes < 1440 else f"{minutes // 1440}d"


def short_size(size: int) -> str:
    return f"{size / 1e3:.1f}KB" if size < 1_000_000 else f"{size / 1e6:.1f}MB"


def short_path(path: Path) -> str:
    """The path with `~` for the home folder."""
    try:
        rest = path.relative_to(Path.home())
    except ValueError:
        return str(path)
    return "~" if rest == Path() else f"~/{rest}"
