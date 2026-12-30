"""The conversation as Tern nodes."""

import base64
from collections.abc import Callable
from typing import Literal

from tern_sdk import Node, Session, View, span, ui
from tern_sdk.wire import Op

from ferrite import tools
from ferrite.app import App, tokens
from ferrite.attachments import Attachment
from ferrite.chat import Compaction, Failed, Phase, Prompt, Seen, Turn
from ferrite.models import Call
from ferrite.preferences import Settings
from ferrite.tern import charts
from ferrite.tern.ask import replies
from ferrite.tern.todo import checklist


class Transcript:
    def __init__(self, session: Session) -> None:
        self._session = session
        self._last: tuple[int, Prompt, Node] | None = None
        self._blobs: dict[str, str] = {}
        """What Tern calls the pictures it has been sent."""
        self._chat = 0
        """The chat this is, as `App.chats` counts."""
        self._tail = View()
        """The changing end of main. Completed steps stay in Tern, not in the diff."""
        self._seen = Seen()

    def tray(self, app: App) -> Node:
        def chip(file: Attachment, index: int) -> Node:
            blob = (
                self._session.blob(base64.b64decode(file.images[0]), "image/jpeg")
                if file.images
                else None
            )
            return ui.attachment(
                file.name,
                key=f"file{index}",
                blob=blob,
                path=str(file.path),
                size=file.size,
                mime=file.mime,
                meta=file.detail,
                removable=True,
                on_action={"remove": lambda _: app.detach(file)},
            )

        return ui.row(
            *(chip(f, i) for i, f in enumerate(app.attachments)), key="files", wrap=True, gap="xs"
        )

    def _prompt(self, index: int, prompt: Prompt) -> Node:
        # Keep the native player and file lookups stable as the reply streams in.
        if self._last and self._last[0] == index and self._last[1] is prompt:
            return self._last[2]
        if prompt.label:
            return ui.text([span(prompt.label, "muted")], key=f"prompt{index}")
        parts = [self._file(file, i) for i, file in enumerate(prompt.attachments)]
        if prompt.prompt:
            parts.append(ui.md(prompt.prompt, key="text"))
        card = ui.card(*parts, key=f"prompt{index}", role="omp.user", tone="user")
        self._last = index, prompt, card
        return card

    def _file(self, file: Attachment, index: int) -> Node:
        key = f"file{index}"
        path = str(file.path)
        video = file.mime.startswith("video/")
        native = file.mime.startswith(("image/", "audio/", "model/")) or video
        player = None
        if (
            native or (file.mime == "application/pdf" and not file.images)
        ) and self._session.caps.draws("media"):
            try:
                info = file.path.stat()
            except OSError:
                pass
            else:
                if info.st_size == file.size and info.st_mtime_ns == file.modified:
                    if not (video and file.images):
                        return ui.media(path, key=key, title=file.label, min={"w": "34ch"})
                    player = ui.section(
                        ui.media(path, key="player"),
                        key="play",
                        head="Play video",
                        collapsible=True,
                        collapsed=True,
                    )
        parts = [
            ui.attachment(
                file.name, key="info", path=path, size=file.size, mime=file.mime, meta=file.detail
            )
        ]
        if file.images:
            parts.append(self._pictures(file))
        if player:
            parts.append(player)
        if file.text and not file.images:
            parts.append(ui.text("\n".join(file.text[:400].splitlines()[:4]), key="excerpt"))
        return ui.col(*parts, key=key, gap="xs")

    def _pictures(self, file: Attachment) -> Node:
        pictures: list[Node] = []
        for i, image in enumerate(file.images):
            if image not in self._blobs:
                blob = self._session.blob(base64.b64decode(image), "image/jpeg")
                self._blobs[image] = blob
            pictures.append(ui.image(self._blobs[image], key=f"image{i}", alt=file.name, grow=1))
        return ui.row(*pictures, key="preview", gap="xs", min={"w": "34ch"})

    def changes(self, app: App, surface: str) -> list[Op]:
        """Own main via Surface.send. Its nodes have stable keys and no Python handlers;
        Tern itself handles folding, scrolling, selection and media. The SDK still
        reconciles dock and layer (including their handlers) via Surface.render.
        """
        ops: list[Op] = []
        if self._chat != app.chats:
            ops.extend(self._tail.ops(View(), surface))
            self._chat, self._tail, self._seen = app.chats, View(), Seen()
            self._last = None
            self._blobs.clear()
        nodes: list[Node] = []
        for index, what in app.chat.news(self._seen):
            match what:
                case Turn():
                    if isinstance(what.input, Prompt):
                        nodes.append(self._prompt(index, what.input))
                    nodes += _turn(index, what, self._pictures, app.chat.settings)
                case Compaction():
                    nodes.append(_compaction(index, what))
        finished = len(nodes)
        index = self._seen.turns
        if live := app.chat.live:
            if isinstance(live.input, Prompt):
                nodes.append(self._prompt(index, live.input))
            nodes += _turn(index, live, self._pictures, app.chat.settings)
        elif app.waiting_prompt is not None:
            nodes.append(self._prompt(index, app.waiting_prompt))
        if not nodes and not index and not self._seen.compactions:
            nodes.append(_welcome())

        tail = View.build({"main": nodes})
        ops.extend(self._tail.ops(tail, surface))
        # Diff the final state once (including stream=False), then forget that
        # prefix on both sides of all future diffs. New children append after it.
        assert tail.main is not None
        del tail.main.children[:finished]
        self._tail = tail
        return ops


def _welcome() -> Node:
    return ui.card(
        ui.text([span("ferrite", "strong")], key="name"),
        ui.text([span("Type a message, or /help", "muted")], key="hint"),
        key="welcome",
        role="omp.welcome",
    )


def _turn(
    index: int, turn: Turn, pictures: Callable[[Attachment], Node], settings: Settings
) -> list[Node]:
    """The reasoning and the answer. The reasoning is a reply of its
    own because Tern folds replies that hold only thoughts, and lines them up
    with tool calls."""
    nodes: list[Node] = []
    if settings.reasoning and (turn.phase == Phase.THINKING or turn.thought_for is not None):
        nodes.append(ui.col(_thoughts(turn), key=f"thoughts{index}", role="omp.assistant"))

    match turn.phase:
        case Phase.STEERED:
            ending = ui.text([span("Steered", "muted")], key="ending")
        case Phase.STOPPED:
            ending = ui.text([span("Stopped", "muted")], key="ending")
        case Phase.CUT_OFF:
            ending = ui.text([span("Cut off at the length limit", "warning")], key="ending")
        case Failed(failed=error):
            ending = ui.text([span(error, "error")], key="ending")
        case _:
            ending = None
    stopped = turn.phase in (Phase.STOPPED, Phase.STEERED)

    def reply(key: str, *parts: Node | None) -> Node:
        return ui.col(
            *parts, key=key, role="omp.assistant", gap="md", props={"interrupted": stopped}
        )

    writing = turn.phase == Phase.ANSWERING
    answer: list[Node] = []
    for number, (text, chart) in enumerate(charts.split(turn.answer, complete=not writing)):
        answer.append(ui.md(text, key=f"answer{number}", stream=writing and not chart))
        if chart:
            answer.append(chart.node(f"chart{number}"))
    # The ending goes last, which is after the calls if there are any.
    first = None if turn.calls else ending
    if answer or first:
        nodes.append(reply(f"reply{index}", *answer, first))
    nodes += [
        _call(f"call{index}-{number}", call, pictures, stopped=stopped, expand=settings.expand)
        for number, call in enumerate(turn.calls)
    ]
    # Not in the call, as Tern folds those away with the rest of the work.
    nodes += [
        replies(call.output.answers, f"answers{index}-{number}")
        for number, call in enumerate(turn.calls)
        if call.output and call.output.answers
    ]
    if ending and turn.calls:
        nodes.append(reply(f"ended{index}", ending))
    return nodes


def _thoughts(turn: Turn) -> Node:
    """The reasoning. `collapsed` never changes, so updates leave alone what the
    user opened or closed."""
    live = turn.thought_for is None
    text = ui.md(turn.thoughts, key="text", stream=live)
    if turn.thought_for is not None:
        return ui.section(
            text,
            key="thought",
            role="omp.thinking",
            collapsible=True,
            collapsed=True,
            head=ui.text([span(f"Thought for {turn.thought_for:.1f}s", "muted")]),
            props={"took": round(turn.thought_for * 1000)},
        )
    return ui.section(
        text,
        key="thought",
        role="omp.thinking.live",
        collapsible=True,
        collapsed=True,
        head=ui.row(
            ui.spinner(key="spinner", style="starburst", role="omp.thinking.spin"),
            ui.text([span("Thinking…", "muted")], key="label"),
            # Tern counts from when this first arrives.
            ui.elapsed(0, key="time"),
            gap="sm",
        ),
    )


def _call(
    key: str, call: Call, pictures: Callable[[Attachment], Node], *, stopped: bool, expand: bool
) -> Node:
    """A tool call, unfolding to its output."""
    title, target = tools.describe(call)
    kinds: dict[str, tuple[ui.TargetKind, str]] = {
        "read": ("path", "read"),
        "search": ("query", "read"),
        "edit": ("path", "write"),
        "write": ("path", "write"),
        "bash": ("command", "execute"),
        "python": ("text", "execute"),
        "job": ("text", "execute"),
        "todo": ("text", "read"),
        "ask": ("text", "read"),
    }
    kind, access = kinds.get(call.name, ("text", "execute"))
    done = call.output
    status: Literal["running", "cancelled", "error", "done"]
    if done is None:
        status = "running"
    elif done.failed:
        status = "cancelled" if stopped or done.summary == "interrupted" else "error"
    else:
        status = "done"
    output = done.text if done else call.live
    body = ui.ansi(output, key="output") if output or done else None
    files = done.files if done else ()
    shown = [
        ui.col(pictures(file), key=f"file{index}")
        for index, file in enumerate(files)
        if file.images
    ]
    preview: ui.LinesPreview | ui.TailPreview | None = {"tail": 8}
    if done and done.diff:
        # In the file's own colors.
        body = ui.diff(done.diff, key="diff", path=target)
        preview = {"lines": 12}
    elif shown:
        if body and call.name.startswith("ext_"):
            shown.insert(0, body)
        body = ui.col(*shown, key="pictures", gap="xs")
        preview = None
    if code := tools.code(call):
        ran = ui.code(code, "python", key="code", numbers=True)
        text = ui.ansi(output, key="output") if output or done else None
        body = ui.col(ran, text, *shown, key="ran", gap="sm")
    if done and done.todo is not None:
        body, preview = checklist(done.todo), None
    # After that, the one over the composer shows how it goes.
    expand |= call.name == "todo" and target == tools.NEW_LIST
    return ui.tool(
        body,
        key=key,
        name=call.name,
        title=title,
        target=target,
        target_kind=kind,
        status=status,
        age=None if done else 0,
        meta=[done.summary] if done else None,
        took=round(done.took * 1000) if done else None,
        collapsible=True,
        collapsed=not expand,
        preview=preview,
        props={"access": access},
    )


def _compaction(index: int, compaction: Compaction) -> Node:
    """The line where the chat was compacted; it unfolds to the note."""
    sizes = f"Compacted · {tokens(compaction.before)} → {tokens(compaction.after)} tokens"
    return ui.section(
        ui.md(compaction.note, key="note"),
        key=f"compaction{index}",
        role="omp.compaction",
        collapsible=True,
        collapsed=True,
        head=ui.text([span(sizes, "muted")]),
    )
