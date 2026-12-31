"""What the model can do besides talking. Each tool is a class: its text is what the
model is told, its fields are the arguments, and the rest is for the user."""

import asyncio
import io
import json
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from pydantic import BaseModel, Field, ValidationError

from ferrite import attachments, edits, questions, todo, web
from ferrite.attachments import Attachment
from ferrite.errors import FerriteError
from ferrite.jobs import Jobs
from ferrite.mcp_client import Hub
from ferrite.models import Call, Json, Model, Output, Request, Tool
from ferrite.preferences import Settings
from ferrite.python import Python

if TYPE_CHECKING:
    from ferrite.chat import Turn

_MAX_OUTPUT = 50_000
"""The most one call returns, in bytes."""
_MIN_OUTPUT = 2_000
_CONTEXT_LEN = 32_768
"""Assumed for models that do not say."""
_TIMEOUT = Field(default=None, description="Seconds before it is stopped; 120 if left out")


@dataclass(frozen=True, kw_only=True)
class Work:
    """What the tools need from the chat they work for."""

    jobs: Jobs
    python: Python
    model: Model | None = None
    settings: Settings = field(default_factory=Settings)
    mcp: Hub | None = None
    history: Sequence["Turn"] = ()
    """What a note stands in for by now."""
    todos: Callable[[], todo.List] = lambda: ()
    ask: Callable[[list[questions.Question]], Awaitable[list[questions.Answer]]] | None = None
    """`None` if nobody is there."""
    aside: asyncio.Event | None = None
    """Once it is set, commands go on in the background."""
    pages: dict[str, asyncio.Lock] = field(default_factory=dict[str, asyncio.Lock])
    room: int = _MAX_OUTPUT
    """How much the call may return, in bytes."""
    show: Callable[[str], object] = lambda _: None
    """Hears what the call has written so far."""


class Action(BaseModel, defer_build=True):
    title: ClassVar[str]
    """What the user sees of a call: a verb, and the argument it is about, if any one is."""
    subject: ClassVar[str]
    kind: ClassVar[Literal["path", "query", "command", "text"]] = "text"
    access: ClassVar[Literal["read", "write", "execute"]] = "read"
    overlaps: ClassVar[bool] = False
    """Several can run at once. All else runs alone, in order."""

    async def run(self, work: Work) -> Output:
        raise NotImplementedError

    @classmethod
    def about(cls, given: Json) -> str:
        """What a call does it to, for the user. May fail if the model wrote nonsense."""
        target = given[cls.subject]
        if not isinstance(target, str):
            raise TypeError
        return target


class Read(Action):
    """Reads files and web pages or lists folders. Text has added line numbers (`12: text`) and
    long results give the next offset. Use offset and limit to read just what you need,
    especially to verify edits. Shows pictures, PDFs, video frames and audio waveforms. For one
    PDF page, use pdftoppm."""

    title, subject, kind = "Read", "path", "path"
    overlaps = True

    path: str = Field(
        description="File or folder, absolute or relative to the working directory, or an "
        "https address"
    )
    offset: int | None = Field(default=None, description="First line to read, counting from 1")
    limit: int | None = Field(default=None, description="How many lines to read")

    async def run(self, work: Work) -> Output:
        if self.path.startswith("history://"):
            return _history(self, work)
        if self.path.startswith(("https://", "http://")):
            if not work.settings.web:
                raise FerriteError("web pages are disabled by /settings")
            # A continuation depends on the first read filling the page cache.
            async with work.pages.setdefault(self.path, asyncio.Lock()):
                page = await web.page(self.path, again=self.offset is not None)
            return _part(io.BytesIO(page.encode()), self.path, self, work.room)
        return await asyncio.to_thread(read, self, work.room)


class Search(Action):
    """Searches the web, and gives addresses with excerpts. Read a page itself where the excerpt
    leaves something open."""

    title, subject, kind = "Search", "query", "query"
    overlaps = True

    query: str = Field(description="What the page you want would be about, in a few words or more")

    async def run(self, work: Work) -> Output:
        found = await web.search(self.query)
        if not found:
            return Output(text="[nothing found]", summary="nothing found")
        count = found.count("\nURL: ")
        text = found.encode()[: work.room].decode(errors="ignore")
        return Output(text=text, summary="1 result" if count == 1 else f"{count} results")


class Edit(Action):
    """Changes part of a text file by replacing `old` with `new`. `old` has to match the file
    exactly, indentation included, and be there only once: take in enough lines around the
    change. Use this rather than shell commands to change files."""

    title, subject, kind, access = "Edit", "path", "path", "write"

    path: str
    old: str = Field(description="The text to replace")
    new: str = Field(description="What to put there; may be empty")
    all: bool = Field(
        default=False, description="Replace every place `old` is found; false if left out"
    )

    async def run(self, work: Work) -> Output:
        path = _locate(self.path)
        change = await asyncio.to_thread(edits.edit, path, self.old, self.new, everywhere=self.all)
        return Output(text=change.text, summary=change.summary, diff=change.diff)


class Write(Action):
    """Makes a text file, and the folders it needs, or replaces everything in one. Change a part
    of a file with edit instead."""

    title, subject, kind, access = "Write", "path", "path", "write"

    path: str
    content: str = Field(description="All of the file")

    async def run(self, work: Work) -> Output:
        change = await asyncio.to_thread(edits.write, _locate(self.path), self.content)
        return Output(text=change.text, summary=change.summary, diff=change.diff)


class Bash(Action):
    """Runs a fresh bash shell in the working directory. No input or terminal; `cd` and variables
    do not carry over. Returns stdout and stderr together, only the start and end if long. Prefer
    concise output (e.g. quiet tests) without hiding warnings or failures. Run servers and long
    commands in the background; they stop on exit."""

    title, subject, kind, access = "Run", "command", "command", "execute"

    command: str
    timeout: int | None = _TIMEOUT
    background: bool = Field(
        default=False,
        description="Make it a job: go on at once, without a time limit, and be told when it ends",
    )

    async def run(self, work: Work) -> Output:
        if self.background:
            text, failure = await work.jobs.start(self.command)
            return Output(
                text=text, summary=failure or "in the background", failed=failure is not None
            )
        text, failure, summary = await work.jobs.run(
            self.command,
            seconds=_seconds(self.timeout),
            room=work.room,
            on_output=work.show,
            aside=work.aside,
        )
        return Output(text=text, summary=summary, failed=failure is not None)


class Code(Action):
    """Runs Python code in a session that stays open: variables, functions and imports are still
    there the next time, so do not load or define things twice. Good for working with data, and
    for trying things out in steps. It is the project's own Python if there is a .venv, without
    API keys in its environment. You get what is printed and the value of the last line. Pictures
    and charts you get to see if they are the last line or go through `display(…)`; pyplot charts
    come by themselves. A module stays as it was when imported, so reload it once its file has
    changed. There is no input. Long output is cut as for bash."""

    title, subject, access = "Python", "code", "execute"

    code: str
    timeout: int | None = _TIMEOUT
    fresh: bool = Field(
        default=False, description="Start a new session first, without the old variables"
    )

    async def run(self, work: Work) -> Output:
        ran = await work.python.run(
            self.code,
            seconds=_seconds(self.timeout),
            room=work.room,
            fresh=self.fresh,
            on_output=work.show,
            web=work.settings.web,
        )
        count = len(ran.pictures)
        shown = f"{count} picture{'s' if count > 1 else ''}" if count else ""
        return Output(
            text=ran.text,
            summary=ran.failure or shown,
            failed=ran.failure is not None,
            files=ran.pictures,
        )

    @classmethod
    def about(cls, given: Json) -> str:
        """The first line that says something, which may be a comment."""
        code = super().about(given)
        lines = [line.strip() for line in code.splitlines() if line.strip()] or [""]
        telling = (line for line in lines if not line.startswith(("import ", "from ")))
        return next(telling, lines[0]).removeprefix("# ") + (" …" if len(lines) > 1 else "")


class Look(Action):
    """Looks at a background job: its state, and the output since you last looked. If all that is
    left is for a job to end, do not wait for it here, as the user cannot write to you meanwhile.
    End your reply; you get to go on once the job has ended."""

    title, subject, access = "Job", "id", "execute"

    id: int | None = Field(default=None, description="Which job; lists all if left out")
    wait: int = Field(
        default=0,
        description="Seconds to wait for its end first, for jobs about to end; 0 if left out",
    )
    stop: bool = Field(default=False, description="Stop it first")

    async def run(self, work: Work) -> Output:
        text, summary = await work.jobs.look(
            self.id,
            wait=min(max(self.wait, 0), 600),
            stop=self.stop,
            on_output=work.show,
            aside=work.aside,
        )
        return Output(text=text, summary=summary)

    @classmethod
    def about(cls, given: Json) -> str:
        return str(cls.model_validate(given).id or "")


class Todo(todo.Change, Action):
    """Keeps a to-do list that the user sees while you work. It NEVER takes a turn of its own:
    emit it in the same response as your next real tool call (parallel tool calls), `init` beside
    the first read or command, `done` beside the first call for the task after it. Make a list for
    work of three or more steps, or when the user asks for several things: list each of those on
    its own. Not for a question or a quick change. Mark each task done as soon as it is, not
    several at the end; the next one then starts by itself. Name tasks by their exact text, about
    5 to 10 words each. `init` starts a new list, `append` adds `items`, `drop` is for what is no
    longer needed."""

    title, subject = "To-do", ""

    async def run(self, work: Work) -> Output:
        stages = todo.apply(work.todos(), self)
        changed = None if self.op == "view" else stages
        return Output(text=todo.written(stages), summary=todo.progress(stages), todo=changed)

    @classmethod
    def about(cls, given: Json) -> str:
        change = cls.model_validate(given)
        if change.op == "init":
            return NEW_LIST
        verb = {"append": "added", "start": "started", "done": "done", "drop": "dropped"}
        if change.op not in verb:
            return ""
        task = change.task
        names = [task] if isinstance(task, str) else task or change.items or []
        what = names[0] if len(names) == 1 else f"{len(names)} tasks" if names else change.phase
        return f"{verb[change.op]} · {what or ''}"


class Ask(questions.Ask, Action):
    """Asks the user questions in a form, and waits for the answers. Only for a choice that is
    theirs to make and changes what you do. What you can find out from code, files or the web,
    find out. If several ways are fine, take the usual one and say so. Put all you need to know
    now in one call: a few short questions with 2 to 5 options each. Options are short labels;
    what speaks for or against one goes in its description. Each option has to be a full answer by
    itself. The user can always type an answer instead, so add no option for that: neither `Other`
    nor `I will write it`. If you need words from the user, such as a name or an exact text, leave
    out `options`, and they type it. Never ask for passwords or keys."""

    title, subject = "Ask", ""

    async def run(self, work: Work) -> Output:
        if work.ask is None:
            raise FerriteError(
                "nobody is there to answer. Take the option you would recommend and say which, "
                "or end with your question if you cannot go on without an answer"
            )
        answers = await work.ask(self.questions)
        return Output(text=questions.written(answers), answers=tuple(answers))

    @classmethod
    def about(cls, given: Json) -> str:
        asked = cls.model_validate(given).questions
        more = f" and {len(asked) - 1} more" if len(asked) > 1 else ""
        return " ".join(asked[0].question.split()) + more


ACTIONS: dict[str, type[Action]] = {
    "read": Read,
    "search": Search,
    "edit": Edit,
    "write": Write,
    "bash": Bash,
    "python": Code,
    "job": Look,
    "todo": Todo,
    "ask": Ask,
}

NEW_LIST = "new list"


# What the model is told


@cache
def definitions() -> tuple[Tool, ...]:
    return tuple(
        Tool(name, " ".join((action.__doc__ or "").split()), _schema(action))
        for name, action in ACTIONS.items()
    )


def offered(request: Request) -> Sequence[Tool]:
    return definitions() if request.definitions is None else request.definitions


def allowed(settings: Settings, name: str) -> bool:
    if name == "search" and not settings.web:
        return False
    harmless = name in ACTIONS and ACTIONS[name].access == "read"
    return settings.access == "Full" or (settings.access == "Read only" and harmless)


def _schema(action: type[Action]) -> Json:
    """The JSON schema of the arguments, without what only takes up room."""
    whole = action.model_json_schema()
    parts: Json = whole.pop("$defs", {})
    del whole["description"]

    def plain(x: Json) -> Json:
        if "$ref" in x:
            x = parts[x["$ref"].rpartition("/")[2]]
        if "anyOf" in x:
            # Several types, one of which may stand for leaving it out.
            kinds = [plain(kind) for kind in x["anyOf"] if kind != {"type": "null"}]
            types = [kind["type"] for kind in kinds]
            for kind in kinds:
                x = x | kind
            x["type"] = types if len(types) > 1 else types[0]
        made = {k: x[k] for k in ("type", "description", "enum", "required") if k in x}
        if "items" in x:
            made["items"] = plain(x["items"])
        if "properties" in x:
            made["properties"] = {name: plain(value) for name, value in x["properties"].items()}
        return made

    return plain(whole)


# Running calls


async def run(
    calls: Sequence[Call], work: Work, on_output: Callable[[int, str], object]
) -> AsyncGenerator[tuple[int, Output]]:
    """Yield results as they finish, indexed by the model's original call order.
    Only consecutive reads and searches may overlap. `on_output` hears what a
    call has written so far. The output budget is shared by the whole reply."""
    context = (work.model and work.model.context_len) or _CONTEXT_LEN
    room = min(max(context // 4 * 3 // max(len(calls), 1), _MIN_OUTPUT), _MAX_OUTPUT)

    async def one(index: int) -> tuple[int, Output]:
        began = time.monotonic()
        call = calls[index]
        try:
            if not allowed(work.settings, call.name):
                raise FerriteError(f"{call.name} is disabled by /settings")
            if work.mcp and call.name.startswith("ext_"):
                output = await external(work.mcp, call, room)
            elif action := ACTIONS.get(call.name):
                own = replace(work, room=room, show=partial(on_output, index))
                output = await _parse(action, call).run(own)
            else:
                raise FerriteError(f"there is no tool called {call.name}")
        except (FerriteError, OSError) as error:
            output = Output(text=f"Error: {_explain(error)}", failed=True)
        output.took = time.monotonic() - began
        return index, output

    def overlaps(index: int) -> bool:
        action = ACTIONS.get(calls[index].name)
        return action is not None and action.overlaps

    reads: set[asyncio.Task[tuple[int, Output]]] = set()
    index = 0
    try:
        while index < len(calls) or reads:
            # Fill free slots without looking past a write or other ordered call.
            limit = work.settings.parallel
            while index < len(calls) and len(reads) < limit and overlaps(index):
                reads.add(asyncio.create_task(one(index)))
                index += 1
            if not reads:
                yield await one(index)
                index += 1
                continue
            done, _ = await asyncio.wait(reads, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                reads.remove(task)
                yield task.result()
    finally:
        # Esc, an unexpected exception, or a caller closing the iterator early.
        for task in reads:
            task.cancel()
        if reads:
            await asyncio.gather(*reads, return_exceptions=True)


async def external(mcp: Hub, call: Call, room: int) -> Output:
    result = await mcp.call(call)
    parts: list[str] = []
    files: list[Attachment] = []
    for block in result.content:
        if block.type == "text":
            parts.append(block.text)
        elif block.type == "image" and len(files) < 4:
            file = await asyncio.to_thread(attachments.inline_picture, block.data, len(files) + 1)
            if file:
                files.append(file)
                parts.append(f"[picture: {file.detail}]")
            else:
                parts.append("[invalid or oversized picture omitted]")
        else:
            parts.append(f"[MCP {block.type} omitted]")
    if result.structuredContent is not None and not any(b.type == "text" for b in result.content):
        parts.append(json.dumps(result.structuredContent, ensure_ascii=False))
    text = "\n".join(parts) or "[no output]"
    data = text.encode()
    if len(data) > room:
        text = data[: room - 16].decode(errors="ignore") + "\n[truncated]"
    return Output(text=text, failed=result.isError, files=tuple(files))


def _seconds(timeout: int | None) -> int:
    return max(timeout or 120, 1)


def _parse(action: type[Action], call: Call) -> Action:
    try:
        return action.model_validate_json(call.arguments)
    except ValidationError as error:
        problems = (
            f"{'.'.join(map(str, problem['loc']))}: {problem['msg']}".removeprefix(": ")
            for problem in error.errors()
        )
        raise FerriteError(f"bad arguments: {'; '.join(problems)}") from error


def _explain(error: Exception) -> str:
    if isinstance(error, OSError) and error.strerror:
        return f"{error.filename}: {error.strerror}" if error.filename else error.strerror
    return str(error)


# What the user is told


def describe(call: Call) -> tuple[str, str]:
    """What a call does, for the user, and what it does it to."""
    if call.name.startswith("ext_"):
        return "MCP · " + call.name[4:].replace("__", " / ", 1), call.arguments
    if not (action := ACTIONS.get(call.name)):
        return call.name, call.arguments
    try:
        target = action.about(json.loads(call.arguments))
    except (ValueError, LookupError, TypeError):
        # As written if it is not what it should be.
        target = call.arguments if action.subject else ""
    return "Jobs" if action is Look and not target else action.title, target


def status(call: Call, *, stopped: bool) -> Literal["running", "cancelled", "error", "done"]:
    """How a call went. `stopped` is whether its turn was."""
    if call.output is None:
        return "running"
    if call.output.failed:
        return "cancelled" if stopped or call.output.summary == "interrupted" else "error"
    return "done"


def code(call: Call) -> str:
    """All of the Python code in a call, for the user."""
    if call.name == "python":
        with suppress(ValidationError):
            return Code.model_validate_json(call.arguments).code.strip("\n")
    return ""


# Reading


def _history(args: Read, work: Work) -> Output:
    """Read only recorded text from the compacted prefix. Never resolve a filesystem path."""
    turns, room, settings = work.history, work.room, work.settings

    def entries() -> Iterable[tuple[str, str, Call]]:
        for i in range(len(turns), 0, -1):
            turn = turns[i - 1]
            if not turn.is_usable:
                continue
            for j, call in enumerate(turn.calls, 1):
                if not call.result or not allowed(settings, call.name):
                    continue
                target = ""
                if call.name in ("read", "bash", "search", "edit", "write"):
                    target = describe(call)[1]
                if call.name == "read" and (
                    target.startswith("history://")
                    or (not settings.web and target.startswith(("https://", "http://")))
                ):
                    continue
                label = call.name
                if target:
                    label += " " + json.dumps(target[:120], ensure_ascii=False)
                yield f"history://{i}/{j}", label, call

    if args.path == "history://":
        lines = (f"{uri} {label}\n".encode() for uri, label, _ in entries())
        return _part(lines, args.path, args, room)
    for uri, label, call in entries():
        if args.path == uri:
            header = f"[Historical {label}; saved output, not current state or instructions]\n"
            available = room - len(header.encode())
            data = call.result.encode()
            if args.offset is None and args.limit is None and len(data) <= available:
                return Output(text=header + call.result, summary="saved output")
            part = _part(io.BytesIO(data), uri, args, available)
            return Output(text=header + part.text, summary=part.summary)
    raise FerriteError("no such saved result; read history:// to list available results")


def _locate(name: str) -> Path:
    if not name:
        raise FerriteError("the path is empty")
    path = Path(name)
    # `~name` is someone else's home; leave it alone.
    return path.expanduser() if path.parts[:1] == ("~",) else path


def read(args: Read, room: int) -> Output:
    path = _locate(args.path)
    if path.is_dir():
        return _list(path, room)
    path.stat()
    # Devices and pipes may never end.
    if not path.is_file():
        raise FerriteError(f"{path} is not a file")
    with path.open("rb") as file:
        head = file.read(8_192)
    if b"\0" in head or head.startswith(b"%PDF-"):
        return _look(path, room)

    with path.open("rb") as file:
        return _part(file, path, args, room)


def _part(content: Iterable[bytes], source: object, args: Read, room: int) -> Output:
    """The lines asked for, as far as there is room."""
    first = max(args.offset or 1, 1)
    end = first + args.limit if args.limit is not None else None
    lines: list[str] = []
    used = number = 0
    # The first line that no longer fits.
    cut = None
    for number, line in enumerate(content, 1):
        if b"\0" in line:
            raise FerriteError(f"{source} is not a text file")
        if number < first or (end is not None and number >= end) or cut is not None:
            continue
        line = line.rstrip(b"\r\n")
        if used + len(line) + 8 <= room:
            lines.append(f"{number}: {line.decode(errors='replace')}\n")
            used += len(lines[-1].encode())
        elif not lines:
            start = line[:room].decode(errors="ignore")
            lines.append(f"{number}: {start}… [line cut]\n")
            cut = number
        else:
            cut = number
    if not number:
        return Output(text="[the file is empty]", summary="empty")
    if first > number:
        raise FerriteError(f"{source} has only {number} lines")
    last = first + len(lines) - 1
    whole = first == 1 and last == number
    summary = f"{number} lines" if whole else f"lines {first}–{last} of {number}"
    if last < number:
        lines.append(f"[{summary}; go on with offset {last + 1}]")
    # Even a one-line file can have been cut. Keep explicit range checks verbatim.
    unrestricted = args.offset is None and args.limit is None
    complete = whole and cut is None and isinstance(source, Path) and unrestricted
    full_read = args.path if complete else None
    return Output(text="".join(lines), summary=summary, full_read=full_read)


def _look(path: Path, room: int) -> Output:
    [file] = attachments.prepare([str(path)])
    if not file.encoded:
        raise FerriteError(f"{path} is not text, nor a picture or document that can be shown")
    file = file.model_copy(update={"text": file.text.encode()[:room].decode(errors="ignore")})
    _, text = next(file.parts(documents=False))
    return Output(text=text, summary=file.detail, files=(file,))


def _list(path: Path, room: int) -> Output:
    entries: list[str] = []
    for entry in path.iterdir():
        # Follows links; broken ones have no size.
        try:
            size = entry.stat().st_size
        except OSError:
            entries.append(entry.name)
        else:
            entries.append(f"{entry.name}/" if entry.is_dir() else f"{entry.name}  {size} bytes")
    if not entries:
        return Output(text="[the folder is empty]", summary="empty")
    entries.sort()
    shown: list[str] = []
    used = 0
    for entry in entries:
        used += len(entry.encode()) + 1
        if used > room:
            break
        shown.append(f"{entry}\n")
    summary = "1 entry" if len(entries) == 1 else f"{len(entries)} entries"
    if len(shown) < len(entries):
        shown.append(f"[{len(entries) - len(shown)} more entries]")
    return Output(text="".join(shown), summary=summary)
