"""The chat without a window, for another program: a line of JSON for everything, both ways.

It reads orders on stdin, such as `{"do": "send", "text": "hello"}`, and writes what a
window would show on stdout, whole things rather than changes. So the other program only
has to keep the last `state`, and the last version of each `turn` by its number:

    state    whether it is busy, the model, what waits, the to-do list, open questions
    turn     a reply so far, with what led to it and the tools it used
    note     the older turns were compacted into this
    models   those there are to choose from
    chats    the saved ones of this folder, newest first
    new      another chat began, so forget the turns
    unsent   a message comes back, as nobody got it
    problem  an order made no sense

The end of stdin ends it.
"""

import asyncio
import json
import signal
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from ferrite import rewind, sessions, store, tools
from ferrite.app import App, Start
from ferrite.attachments import prepare
from ferrite.chat import Failed, Prompt, Seen, Turn
from ferrite.errors import FerriteError
from ferrite.frames import Frames
from ferrite.login import Choice, Menu
from ferrite.models import Call, Json, Model, Provider
from ferrite.preferences import Panel
from ferrite.questions import Form
from ferrite.usage import Usage

_FRAME = 0.1
"""The least time between two reports, in seconds."""
_LONGEST_LINE = 1 << 24
_MOST_OUTPUT = 8_000
"""Characters of a tool's output. The model may have seen more."""


class Send(BaseModel, extra="forbid"):
    """A message or a command. While ferrite works, a message steers it."""

    do: Literal["send"]
    text: str
    files: list[str] = []
    follow_up: bool = False
    """Wait until the work is done instead."""


class Reply(BaseModel, extra="forbid"):
    chosen: list[int] = []
    """Which options, counted from 0."""
    own: str = ""


class Answers(BaseModel, extra="forbid"):
    """Answers the open questions, in their order."""

    do: Literal["answer"]
    answers: list[Reply]


class Pick(BaseModel, extra="forbid"):
    do: Literal["model"]
    provider: Provider
    id: str


class Open(BaseModel, extra="forbid"):
    """Goes on with an earlier chat."""

    do: Literal["open"]
    chat: str = Field(pattern=r"^\d+$")
    """Its `id` among the `chats`."""


class Stop(BaseModel, extra="forbid"):
    do: Literal["stop"]


type Order = Send | Answers | Pick | Open | Stop
_orders: TypeAdapter[Order] = TypeAdapter(Annotated[Order, Field(discriminator="do")])


class Pipe:
    """The view for a program."""

    more_help = ""
    draft = ""
    """Nobody types here. What comes back is passed on at once."""

    def __init__(self, app: App) -> None:
        self._app = app
        self._frames = Frames(app, _FRAME)
        self._ended = asyncio.Event()
        self._lines: list[Json] = []
        """To be written with the next report."""
        self._seen = Seen()
        self._chat = 0
        """The chat this is, as `App.chats` counts."""
        self._last: dict[str, Json] = {}
        """What was reported last, by kind."""
        self._listed: object = None
        """What the list of chats depends on, when it was last made."""

    async def run(self, start: Start) -> None:
        """Runs the chat until the other program is done with it."""
        loop = asyncio.get_running_loop()
        self._app.start(self, start)
        orders = asyncio.StreamReader(limit=_LONGEST_LINE)
        transport, _ = await loop.connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(orders), sys.stdin
        )
        for number in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(number, self.quit)
        work = [asyncio.create_task(each) for each in (self._listen(orders), self._keep_telling())]
        ended = asyncio.create_task(self._ended.wait())
        try:
            done, _ = await asyncio.wait([ended, *work], return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in (ended, *work):
                task.cancel()
            transport.close()
            self._app.close()

    # Orders

    async def _listen(self, orders: asyncio.StreamReader) -> None:
        while line := await orders.readline():
            try:
                await self._follow(_orders.validate_json(line))
            except ValidationError as error:
                self._problem("; ".join(problem["msg"] for problem in error.errors()))
            except FerriteError as error:
                self._problem(str(error))
            self.changed()

    async def _follow(self, order: Order) -> None:
        app = self._app
        match order:
            case Send():
                files = await asyncio.to_thread(prepare, order.files) if order.files else ()
                app.attachments = tuple(files)
                if not app.send(order.text, follow_up=order.follow_up):
                    raise FerriteError("nothing to send, or a sign-in is not done yet")
            case Answers():
                if app.form is None:
                    raise FerriteError("there is no open question")
                for entry, reply in zip(app.form.entries, order.answers, strict=False):
                    rows = range(len(entry.question.options))
                    entry.chosen = {row for row in reply.chosen if row in rows}
                    entry.own = reply.own.strip()
                app.form.submit()
            case Pick():
                if not (model := app.catalog.find(order.provider, order.id)):
                    raise FerriteError(f"there is no model {order.id}")
                app.pick_model(model)
            case Open():
                path = store.own("sessions") / f"{order.chat}.jsonl"
                if app.is_busy:
                    raise FerriteError("this one is still working; stop it or wait")
                if not path.exists():
                    raise FerriteError("that chat is gone")
                app.open_chat(path)
            case Stop():
                app.interrupt()

    def _problem(self, text: str) -> None:
        self._lines.append({"is": "problem", "text": text})

    # Reports

    async def _keep_telling(self) -> None:
        while True:
            await self._frames.wait()
            self._look()
            await self._look_at_chats()
            if self._lines:
                lines, self._lines = self._lines, []
                text = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
                # The other program may be slow to read.
                await asyncio.to_thread(_write, text)
            self._frames.drawn()

    def _look(self) -> None:
        """Collects what is different from the last report."""
        app = self._app
        while not app.agent.queued and (left := app.drafts_label):
            app.dequeue()  # Through `put_draft`.
            if app.drafts_label == left:
                break  # Not now.
        if self._chat != app.chats:
            self._chat, self._seen = app.chats, Seen()
            self._last.pop("turn", None)
            self._lines.append({"is": "new"})
        for number, what in app.chat.news(self._seen):
            if isinstance(what, Turn):
                self._tell(turn_as_json(number, what))
            else:
                facts = {"number": number, "at": what.at, "note": what.note}
                sizes = {"before": what.before, "after": what.after}
                self._lines.append({"is": "note", **facts, **sizes})
        if app.chat.live:
            self._tell(turn_as_json(self._seen.turns, app.chat.live))
        if not self._frames.full:
            return
        self._tell(
            {
                "is": "models",
                "models": [_model(model) for model in app.catalog.models],
            }
        )
        self._tell(self._state())

    async def _look_at_chats(self) -> None:
        app = self._app
        listed = app.chats, app.session.path, app.session.name, app.is_busy
        if listed == self._listed:
            return
        self._listed = listed
        chats = await asyncio.to_thread(sessions.summaries, current=app.session.path)
        self._tell(
            {
                "is": "chats",
                "chats": [
                    {"id": chat.path.stem, "title": chat.title, "changed": round(chat.changed)}
                    for chat in chats
                    if chat.folder == Path.cwd()
                ],
            }
        )

    def _tell(self, what: Json) -> None:
        if self._last.get(what["is"]) != what:
            self._last[what["is"]] = what
            self._lines.append(what)

    def _state(self) -> Json:
        app = self._app
        model = app.chat.model
        return {
            "is": "state",
            "busy": app.is_busy,
            "doing": app.agent.working_label if app.is_busy else "",
            "title": app.session.name,
            "chat": app.session.path.stem if app.session.path else None,
            "notice": app.notice,
            "model": _model(model) if model else None,
            "effort": app.effort[0],
            "used": app.chat.used,
            "context": model.context_len if model else None,
            "queued": [entry.preview for entry in app.agent.queued if not entry.delivered],
            "jobs": len(app.agent.jobs.running),
            "todo": [stage.model_dump(mode="json") for stage in app.chat.shown_todo],
            "questions": _questions(app.form) if app.form else [],
        }

    # What the app asks of its view

    def put_draft(self, text: str) -> None:
        app = self._app
        files = [str(file.path) for file in app.attachments]
        app.attachments = ()
        if text or files:
            self._lines.append({"is": "unsent", "text": text, "files": files})

    def quit(self) -> None:
        self._ended.set()

    def changed(self, *, transcript_only: bool = False) -> None:
        self._frames.changed(transcript_only=transcript_only)

    def _needs_a_window(self, *_: object) -> None:
        self._app.notice = "That needs a window. Open ferrite in a terminal for it."

    def show_panel(self, panel: Panel) -> None:
        self._needs_a_window()

    def show_usage(self, usage: Usage, refresh: Callable[[], object]) -> None:
        self._needs_a_window()

    def show_models(self, menu: Menu | None = None) -> None:
        self._needs_a_window()

    def ask_key(self, choice: Choice) -> None:
        self._needs_a_window()

    def show_chats(self) -> None:
        self._needs_a_window()

    def show_rewind(self, messages: list[rewind.Message]) -> None:
        self._needs_a_window()


def _write(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def _model(model: Model) -> Json:
    source = model.provider.source
    return {"provider": model.provider, "source": source, "id": model.id, "name": model.name}


def _questions(form: Form) -> list[Json]:
    return [entry.question.model_dump(mode="json") for entry in form.entries]


def turn_as_json(number: int, turn: Turn) -> Json:
    prompt = turn.input if isinstance(turn.input, Prompt) else None
    phase = turn.phase
    return {
        "is": "turn",
        "number": number,
        # What ferrite itself wrote only has a label, such as for a job that ended.
        "prompt": prompt.prompt if prompt and not prompt.label else None,
        "label": prompt.label if prompt else "",
        "files": [file.name for file in prompt.attachments] if prompt else [],
        "phase": "failed" if isinstance(phase, Failed) else phase,
        "error": phase.failed if isinstance(phase, Failed) else "",
        "thoughts": turn.thoughts,
        "answer": turn.answer,
        "calls": [_call(call, turn) for call in turn.calls],
    }


def _call(call: Call, turn: Turn) -> Json:
    title, target = tools.describe(call)
    output = call.output
    text = output.text if output else call.live
    return {
        "name": call.name,
        "title": title,
        "target": target,
        "status": tools.status(call, stopped=turn.was_stopped),
        "summary": output.summary if output else "",
        "took": output.took if output else None,
        "output": text if len(text) <= _MOST_OUTPUT else "…" + text[-_MOST_OUTPUT:],
        "diff": output.diff if output else "",
    }
