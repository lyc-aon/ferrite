"""What the model can do besides talking."""

import asyncio
import io
import json
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ValidationError

from ferrite import attachments, edits, questions, todo, web
from ferrite.attachments import Attachment
from ferrite.errors import FerriteError
from ferrite.jobs import Jobs
from ferrite.mcp_client import Hub
from ferrite.models import Call, Model, Output, Tool
from ferrite.preferences import Settings
from ferrite.python import Python

if TYPE_CHECKING:
    from ferrite.chat import Turn

_READ_ONLY = {"read", "search"}
"""Everything else, including job inspection (which consumes output), runs alone."""
_MAX_OUTPUT = 50_000
"""The most one call returns, in bytes."""
_MIN_OUTPUT = 2_000
_CONTEXT_LEN = 32_768
"""Assumed for models that do not say."""


ALL = (
    Tool(
        name="read",
        description=(
            "Reads files and web pages or lists folders. Text has added line numbers (`12: text`) "
            "and long results give the next offset. Use offset and limit to read just what you "
            "need, especially to verify edits. Shows pictures, PDFs, video frames and audio "
            "waveforms. For one PDF page, use pdftoppm."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "File or folder, absolute or relative to the working directory, or an "
                        "https address"
                    ),
                },
                "offset": {
                    "type": "integer",
                    "description": "First line to read, counting from 1",
                },
                "limit": {"type": "integer", "description": "How many lines to read"},
            },
            "required": ["path"],
        },
    ),
    Tool(
        name="search",
        description=(
            "Searches the web, and gives addresses with excerpts. Read a page itself where the "
            "excerpt leaves something open."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What the page you want would be about, in a few words or more",
                }
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="edit",
        description=(
            "Changes part of a text file by replacing `old` with `new`. `old` has to match the "
            "file exactly, indentation included, and be there only once: take in enough lines "
            "around the change. Use this rather than shell commands to change files."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old": {"type": "string", "description": "The text to replace"},
                "new": {"type": "string", "description": "What to put there; may be empty"},
                "all": {
                    "type": "boolean",
                    "description": "Replace every place `old` is found; false if left out",
                },
            },
            "required": ["path", "old", "new"],
        },
    ),
    Tool(
        name="write",
        description=(
            "Makes a text file, and the folders it needs, or replaces everything in one. Change "
            "a part of a file with edit instead."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string", "description": "All of the file"},
            },
            "required": ["path", "content"],
        },
    ),
    Tool(
        name="bash",
        description=(
            "Runs a fresh bash shell in the working directory. No input or terminal; `cd` and "
            "variables do not carry over. Returns stdout and stderr together, only the start and "
            "end if long. Prefer concise output (e.g. quiet tests) without hiding warnings or "
            "failures. Run servers and long commands in the background; they stop on exit."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {
                    "type": "integer",
                    "description": "Seconds before it is stopped; 120 if left out",
                },
                "background": {
                    "type": "boolean",
                    "description": (
                        "Make it a job: go on at once, without a time limit, and be told when it "
                        "ends"
                    ),
                },
            },
            "required": ["command"],
        },
    ),
    Tool(
        name="python",
        description=(
            "Runs Python code in a session that stays open: variables, functions and imports are "
            "still there the next time, so do not load or define things twice. Good for working "
            "with data, and for trying things out in steps. It is the project's own Python if "
            "there is a .venv, without API keys in its environment. You get what is printed and "
            "the value of the last line. Pictures and charts you get to see if they are the last "
            "line or go through `display(…)`; pyplot charts come by themselves. A module stays as "
            "it was when imported, so reload it once its file has changed. There is no input. "
            "Long output is cut as for bash."
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "timeout": {
                    "type": "integer",
                    "description": "Seconds before it is stopped; 120 if left out",
                },
                "fresh": {
                    "type": "boolean",
                    "description": "Start a new session first, without the old variables",
                },
            },
            "required": ["code"],
        },
    ),
    Tool(
        name="job",
        description=(
            "Looks at a background job: its state, and the output since you last looked. If all "
            "that is left is for a job to end, do not wait for it here, as the user cannot write "
            "to you meanwhile. End your reply; you get to go on once the job has ended."
        ),
        parameters={
            "type": "object",
            "properties": {
                "id": {"type": "integer", "description": "Which job; lists all if left out"},
                "wait": {
                    "type": "integer",
                    "description": (
                        "Seconds to wait for its end first, for jobs about to end; 0 if left out"
                    ),
                },
                "stop": {"type": "boolean", "description": "Stop it first"},
            },
        },
    ),
    Tool(
        name="todo",
        description=(
            "Keeps a to-do list that the user sees while you work. It NEVER takes a turn of its "
            "own: emit it in the same response as your next real tool call (parallel tool calls), "
            "`init` beside the first read or command, `done` beside the first call for the task "
            "after it. Make a list for work of three or more steps, or when the user asks for "
            "several things: list each of those on its own. Not for a question or a quick change. "
            "Mark each task done as soon as it is, not several at the end; the next one then "
            "starts by itself. Name tasks by their exact text, about 5 to 10 words each. `init` "
            "starts a new list, `append` adds `items`, `drop` is for what is no longer needed."
        ),
        parameters={
            "type": "object",
            "properties": {
                "op": {
                    "type": "string",
                    "enum": ["init", "append", "start", "done", "drop", "view"],
                },
                "list": {
                    "type": "array",
                    "description": "For init: the tasks, in phases",
                    "items": {
                        "type": "object",
                        "properties": {
                            "phase": {"type": "string"},
                            "items": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["phase", "items"],
                    },
                },
                "items": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "For append, or an init without phases: the tasks",
                },
                "task": {
                    "type": ["string", "array"],
                    "items": {"type": "string"},
                    "description": "For start, done and drop: the task, or several",
                },
                "phase": {
                    "type": "string",
                    "description": "Where to append; or done and drop for all that is open in it",
                },
            },
            "required": ["op"],
        },
    ),
    Tool(
        name="ask",
        description=(
            "Asks the user questions in a form, and waits for the answers. Only for a choice "
            "that is theirs to make and changes what you do. What you can find out from code, "
            "files or the web, find out. If several ways are fine, take the usual one and say "
            "so. Put all you need to know now in one call: a few short questions with 2 to 5 "
            "options each. Options are short labels; what speaks for or against one goes in its "
            "description. Each option has to be a full answer by itself. The user can always type "
            "an answer instead, so add no option for that: neither `Other` nor `I will write it`. "
            "If you need words from the user, such as a name or an exact text, leave out "
            "`options`, and they type it. Never ask for passwords or keys."
        ),
        parameters={
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "options": {
                                "type": "array",
                                "description": "2 to 5 full answers; left out, the user types one",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "label": {"type": "string"},
                                        "description": {"type": "string"},
                                        "preview": {
                                            "type": "string",
                                            "description": (
                                                "Markdown to show with it, such as some code; "
                                                "rarely needed"
                                            ),
                                        },
                                        "recommended": {
                                            "type": "boolean",
                                            "description": "The one you would take, if any",
                                        },
                                    },
                                    "required": ["label"],
                                },
                            },
                            "multi": {
                                "type": "boolean",
                                "description": "Several options can be taken; false if left out",
                            },
                        },
                        "required": ["question"],
                    },
                }
            },
            "required": ["questions"],
        },
    ),
)


class Read(BaseModel, defer_build=True):
    path: str
    offset: int | None = None
    limit: int | None = None


class Search(BaseModel, defer_build=True):
    query: str


class Edit(BaseModel, defer_build=True):
    path: str
    old: str
    new: str
    all: bool = False


class Write(BaseModel, defer_build=True):
    path: str
    content: str


class Bash(BaseModel, defer_build=True):
    command: str
    timeout: int | None = None
    background: bool = False


class Code(BaseModel, defer_build=True):
    code: str
    timeout: int | None = None
    fresh: bool = False


class Look(BaseModel, defer_build=True):
    id: int | None = None
    wait: int = 0
    stop: bool = False


@dataclass(frozen=True)
class Result:
    text: str
    """For the model."""
    summary: str = ""
    """A few words for the user."""
    failed: bool = False
    diff: str = ""
    files: tuple[Attachment, ...] = ()
    full_read: str | None = None
    todo: todo.List | None = None
    answers: tuple[questions.Answer, ...] = ()


type Asker = Callable[[list[questions.Question]], Awaitable[list[questions.Answer]]]


async def run(
    calls: Sequence[Call],
    model: Model,
    jobs: Jobs,
    python: Python,
    on_output: Callable[[int, str], object],
    *,
    settings: Settings | None = None,
    mcp: Hub | None = None,
    history: Sequence["Turn"] = (),
    todos: Callable[[], todo.List] = lambda: (),
    ask: Asker | None = None,
    aside: asyncio.Event | None = None,
) -> AsyncGenerator[tuple[int, Output]]:
    """Yield results as they finish, indexed by the model's original call order.
    Only consecutive reads and searches may overlap. `on_output` hears what a
    call has written so far. The output budget is shared by the whole reply. Once
    `aside` is set, commands go on in the background."""
    room = (model.context_len or _CONTEXT_LEN) // 4 * 3 // max(len(calls), 1)
    room = min(max(room, _MIN_OUTPUT), _MAX_OUTPUT)
    page_locks: dict[str, asyncio.Lock] = {}
    policy = settings or Settings()

    async def one(index: int) -> tuple[int, Output]:
        began = time.monotonic()
        call = calls[index]
        try:
            if not policy.allows(call.name):
                raise FerriteError(f"{call.name} is disabled by /settings")
            if mcp and call.name.startswith("ext_"):
                result = await external(mcp, call, room)
            else:
                result = await _run(
                    call,
                    room,
                    jobs,
                    python,
                    page_locks,
                    policy,
                    history,
                    todos,
                    ask,
                    aside,
                    lambda text: on_output(index, text),
                )
        except (FerriteError, OSError) as error:
            result = Result(f"Error: {_explain(error)}", failed=True)
        return index, Output(
            text=result.text,
            summary=result.summary,
            failed=result.failed,
            took=time.monotonic() - began,
            diff=result.diff,
            files=result.files,
            full_read=result.full_read,
            todo=result.todo,
            answers=result.answers,
        )

    reads: set[asyncio.Task[tuple[int, Output]]] = set()
    index = 0
    try:
        while index < len(calls) or reads:
            # Fill free slots without looking past a write or other ordered call.
            while (
                index < len(calls)
                and calls[index].name in _READ_ONLY
                and len(reads) < policy.parallel
            ):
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


async def external(mcp: Hub, call: Call, room: int) -> Result:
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
    return Result(text, failed=result.isError, files=tuple(files))


async def _run(
    call: Call,
    room: int,
    jobs: Jobs,
    python: Python,
    page_locks: dict[str, asyncio.Lock],
    policy: Settings,
    history: Sequence["Turn"],
    todos: Callable[[], todo.List],
    ask: Asker | None,
    aside: asyncio.Event | None,
    on_output: Callable[[str], object],
) -> Result:
    match call.name:
        case "read":
            args = _arguments(call, Read)
            if args.path.startswith("history://"):
                return _history(args, room, history, policy)
            if args.path.startswith(("https://", "http://")):
                if not policy.web:
                    raise FerriteError("web pages are disabled by /settings")
                # A continuation depends on the first read filling the page cache.
                async with page_locks.setdefault(args.path, asyncio.Lock()):
                    page = await web.page(args.path, again=args.offset is not None)
                return _part(io.BytesIO(page.encode()), args.path, args, room)
            return await asyncio.to_thread(read, args, room)
        case "search":
            found = await web.search(_arguments(call, Search).query)
            if not found:
                return Result("[nothing found]", "nothing found")
            count = found.count("\nURL: ")
            text = found.encode()[:room].decode(errors="ignore")
            return Result(text, "1 result" if count == 1 else f"{count} results")
        case "edit":
            args = _arguments(call, Edit)
            change = await asyncio.to_thread(
                edits.edit, _locate(args.path), args.old, args.new, everywhere=args.all
            )
            return Result(change.text, change.summary, diff=change.diff)
        case "write":
            args = _arguments(call, Write)
            change = await asyncio.to_thread(edits.write, _locate(args.path), args.content)
            return Result(change.text, change.summary, diff=change.diff)
        case "bash":
            args = _arguments(call, Bash)
            if args.background:
                text, failure = await jobs.start(args.command)
                return Result(text, summary=failure or "in the background", failed=bool(failure))
            text, failure, summary = await jobs.run(
                args.command,
                seconds=_seconds(args.timeout),
                room=room,
                on_output=on_output,
                aside=aside,
            )
            return Result(text, summary=summary, failed=failure is not None)
        case "python":
            args = _arguments(call, Code)
            ran = await python.run(
                args.code,
                seconds=_seconds(args.timeout),
                room=room,
                fresh=args.fresh,
                on_output=on_output,
                web=policy.web,
            )
            count = len(ran.pictures)
            shown = f"{count} picture{'s' if count > 1 else ''}" if count else ""
            return Result(
                ran.text,
                summary=ran.failure or shown,
                failed=ran.failure is not None,
                files=ran.pictures,
            )
        case "job":
            args = _arguments(call, Look)
            text, summary = await jobs.look(
                args.id,
                wait=min(max(args.wait, 0), 600),
                stop=args.stop,
                on_output=on_output,
                aside=aside,
            )
            return Result(text, summary)
        case "todo":
            change = _arguments(call, todo.Change)
            stages = todo.apply(todos(), change)
            changed = None if change.op == "view" else stages
            return Result(todo.written(stages), todo.progress(stages), todo=changed)
        case "ask":
            asked = _arguments(call, questions.Ask).questions
            if ask is None:
                raise FerriteError(
                    "nobody is there to answer. Take the option you would recommend and say which, "
                    "or end with your question if you cannot go on without an answer"
                )
            answers = await ask(asked)
            return Result(questions.written(answers), answers=tuple(answers))
        case name:
            raise FerriteError(f"there is no tool called {name}")


def _seconds(timeout: int | None) -> int:
    return max(timeout or 120, 1)


def _arguments[T: BaseModel](call: Call, kind: type[T]) -> T:
    try:
        return kind.model_validate_json(call.arguments)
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


_TITLES = {
    "read": ("Read", "path"),
    "search": ("Search", "query"),
    "edit": ("Edit", "path"),
    "write": ("Write", "path"),
    "bash": ("Run", "command"),
    "python": ("Python", "code"),
    "job": ("Job", "id"),
    "todo": ("To-do", "op"),
    "ask": ("Ask", "questions"),
}
"""What the user sees of a call: a verb, and the argument it is about."""


def describe(call: Call) -> tuple[str, str]:
    """What a call does, for the user, and what it does it to."""
    if call.name.startswith("ext_"):
        return "MCP · " + call.name[4:].replace("__", " / ", 1), call.arguments
    title, argument = _TITLES.get(call.name, (call.name, ""))
    try:
        target = json.loads(call.arguments)[argument]
    except (ValueError, LookupError, TypeError):
        target = None
    if call.name == "job":
        if target is None and call.arguments.strip() in ("", "{}"):
            return "Jobs", ""
        if isinstance(target, int):
            target = str(target)
    if call.name == "python" and isinstance(target, str):
        target = _gist(target)
    if call.name == "todo":
        return title, _todo_gist(call)
    if call.name == "ask":
        return title, _first_question(call)
    # Shown as written if it is not what it should be.
    return title, target if isinstance(target, str) else call.arguments


def _first_question(call: Call) -> str:
    try:
        asked = questions.Ask.model_validate_json(call.arguments).questions
    except ValidationError:
        return ""
    more = f" and {len(asked) - 1} more" if len(asked) > 1 else ""
    return " ".join(asked[0].question.split()) + more


NEW_LIST = "new list"


def _todo_gist(call: Call) -> str:
    try:
        change = todo.Change.model_validate_json(call.arguments)
    except ValidationError:
        return ""
    names = [change.task] if isinstance(change.task, str) else change.task or change.items or []
    if change.op == "init":
        return NEW_LIST
    verb = {"append": "added", "start": "started", "done": "done", "drop": "dropped"}
    if change.op not in verb:
        return ""
    what = names[0] if len(names) == 1 else f"{len(names)} tasks" if names else change.phase or ""
    return f"{verb[change.op]} · {what}"


def _gist(code: str) -> str:
    """The first line that says something, which may be a comment."""
    lines = [line.strip() for line in code.splitlines() if line.strip()] or [""]
    telling = (line for line in lines if not line.startswith(("import ", "from ")))
    return next(telling, lines[0]).removeprefix("# ") + (" …" if len(lines) > 1 else "")


def code(call: Call) -> str:
    """All of the Python code in a call, for the user."""
    if call.name == "python":
        with suppress(ValidationError):
            return Code.model_validate_json(call.arguments).code.strip("\n")
    return ""


def _history(args: Read, room: int, turns: Sequence["Turn"], policy: Settings) -> Result:
    """Read only recorded text from the compacted prefix. Never resolve a filesystem path."""

    def entries() -> Iterable[tuple[str, str, Call]]:
        for i in range(len(turns), 0, -1):
            turn = turns[i - 1]
            if not turn.is_usable:
                continue
            for j, call in enumerate(turn.calls, 1):
                if not call.result or not policy.allows(call.name):
                    continue
                target = ""
                if call.name in ("read", "bash", "search", "edit", "write"):
                    target = describe(call)[1]
                if call.name == "read" and (
                    target.startswith("history://")
                    or (not policy.web and target.startswith(("https://", "http://")))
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
                return Result(header + call.result, "saved output")
            part = _part(io.BytesIO(data), uri, args, available)
            return Result(header + part.text, part.summary)
    raise FerriteError("no such saved result; read history:// to list available results")


def _locate(name: str) -> Path:
    if not name:
        raise FerriteError("the path is empty")
    path = Path(name)
    # `~name` is someone else's home; leave it alone.
    return path.expanduser() if path.parts[:1] == ("~",) else path


def read(args: Read, room: int) -> Result:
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


def _part(content: Iterable[bytes], source: object, args: Read, room: int) -> Result:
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
        return Result("[the file is empty]", "empty")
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
    return Result("".join(lines), summary, full_read=full_read)


def _look(path: Path, room: int) -> Result:
    [file] = attachments.prepare([str(path)])
    if not file.encoded:
        raise FerriteError(f"{path} is not text, nor a picture or document that can be shown")
    file = file.model_copy(update={"text": file.text.encode()[:room].decode(errors="ignore")})
    _, text = next(file.parts(documents=False))
    return Result(text, file.detail, files=(file,))


def _list(path: Path, room: int) -> Result:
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
        return Result("[the folder is empty]", "empty")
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
    return Result("".join(shown), summary)
