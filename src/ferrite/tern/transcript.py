"""The conversation as Tern nodes."""

from typing import Literal

from tern_sdk import Node, span, ui

from ferrite import tools
from ferrite.app import App, tokens
from ferrite.chat import Compaction, Failed, Phase, Seen, Turn
from ferrite.models import Call


class Transcript:
    def __init__(self) -> None:
        self._chat = 0
        """The chat this is, as `App.chats` counts."""
        self._finished: list[Node] = []
        self._seen = Seen()
        """What `_finished` holds."""

    def nodes(self, app: App) -> list[Node]:
        if self._chat != app.chats:
            self._chat, self._finished, self._seen = app.chats, [], Seen()
        for index, what in app.chat.news(self._seen):
            match what:
                case Turn():
                    self._finished += _turn(index, what)
                case Compaction():
                    self._finished.append(_compaction(index, what))
        nodes = list(self._finished)
        index = self._seen.turns
        if app.chat.live:
            nodes += _turn(index, app.chat.live)
        elif app.waiting_prompt is not None:
            nodes.append(_prompt(index, app.waiting_prompt))
        return nodes or [_welcome()]


def _welcome() -> Node:
    return ui.card(
        ui.text([span("ferrite", "strong")], key="name"),
        ui.text([span("Type a message, or /help", "muted")], key="hint"),
        key="welcome",
        role="omp.welcome",
    )


def _turn(index: int, turn: Turn) -> list[Node]:
    """The prompt, the reasoning and the answer. The reasoning is a reply of its
    own because Tern folds replies that hold only thoughts, and lines them up
    with tool calls."""
    nodes: list[Node] = []
    if turn.prompt is not None:
        nodes.append(_prompt(index, turn.prompt))
    if turn.phase == Phase.THINKING or turn.thought_for is not None:
        nodes.append(ui.col(_thoughts(turn), key=f"thoughts{index}", role="omp.assistant"))

    match turn.phase:
        case Phase.STOPPED:
            ending = ui.text([span("Stopped", "muted")], key="ending")
        case Phase.CUT_OFF:
            ending = ui.text([span("Cut off at the length limit", "warning")], key="ending")
        case Failed(failed=error):
            ending = ui.text([span(error, "error")], key="ending")
        case _:
            ending = None
    stopped = turn.phase == Phase.STOPPED

    def reply(key: str, *parts: Node | None) -> Node:
        return ui.col(
            *parts, key=key, role="omp.assistant", gap="md", props={"interrupted": stopped}
        )

    answer = (
        ui.md(turn.answer, key="answer", stream=turn.phase == Phase.ANSWERING)
        if turn.answer
        else None
    )
    # The ending goes last, which is after the calls if there are any.
    first = None if turn.calls else ending
    if answer or first:
        nodes.append(reply(f"reply{index}", answer, first))
    nodes += [
        _call(f"call{index}-{number}", call, stopped=stopped)
        for number, call in enumerate(turn.calls)
    ]
    if ending and turn.calls:
        nodes.append(reply(f"ended{index}", ending))
    return nodes


def _prompt(index: int, prompt: str) -> Node:
    return ui.card(ui.md(prompt, key="text"), key=f"prompt{index}", role="omp.user", tone="user")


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


def _call(key: str, call: Call, *, stopped: bool) -> Node:
    """A tool call, unfolding to its output."""
    title, target = tools.describe(call)
    kinds: dict[str, tuple[ui.TargetKind, str]] = {
        "read": ("path", "read"),
        "bash": ("command", "execute"),
    }
    kind, access = kinds.get(call.name, ("text", "read"))
    done = call.output
    status: Literal["running", "cancelled", "error", "done"]
    if done is None:
        status = "running"
    elif done.failed:
        status = "cancelled" if stopped else "error"
    else:
        status = "done"
    output = done.text if done else call.live
    return ui.tool(
        ui.ansi(output, key="output") if output or done else None,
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
        collapsed=True,
        preview={"tail": 8},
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
