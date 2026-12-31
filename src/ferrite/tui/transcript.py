"""The conversation as widgets."""

import re
import time
from itertools import takewhile

from markdown_it import MarkdownIt
from markdown_it.rules_core import StateCore
from rich.console import Group
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.content import Content
from textual.widget import Widget
from textual.widgets import Markdown, Static

from ferrite import tools
from ferrite.app import App
from ferrite.chat import Compaction, Failed, Phase, Prompt, Seen, Turn
from ferrite.formats import tokens
from ferrite.models import Call
from ferrite.tui.ask import replies
from ferrite.tui.attachments import preview
from ferrite.tui.todo import full

_PREVIEW = 8
"""How many lines of a running command's output show while it is folded."""
_REASON = 3
"""And of what a failed one said last."""
_DIFF = 12
_SHOWN = 25
"""How many steps show at first. There can be twice as many before old ones go."""
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


type Step = Turn | Compaction


class Transcript(VerticalScroll, can_focus=False):
    """Shows the latest steps of the chat, and earlier ones when asked: every
    paragraph is a widget, and thousands of those are slow."""

    def __init__(self) -> None:
        super().__init__(id="transcript")
        self._chat = 0
        """The chat this is, as `App.chats` counts."""
        self._steps: list[Step] = []
        """What is over."""
        self._seen = Seen()
        """What `_steps` holds."""
        self._first = 0
        """The first of them that shows."""
        self._shown: list[tuple[Step, Widget]] = []
        """From there on, and the live turn."""
        self._live: TurnView | None = None
        """The last one that may not have been complete when it was drawn."""
        self._waiting: Static | None = None
        self._unfolded = False
        self._expand = False
        self._reasoning = True
        self._earlier = Static(id="earlier")
        # As high as the window at least: Textual would move anything shorter to
        # the bottom while it follows the end.
        self._turns = Vertical(self._earlier, id="turns")

    def compose(self) -> ComposeResult:
        yield self._turns

    @property
    def is_empty(self) -> bool:
        return not self._shown and self._waiting is None

    async def show(self, app: App) -> None:
        """Brings the widgets up to date with the chat."""
        switched = self._chat != app.chats
        if switched:
            await self._start_over(app.chats)
        self._reasoning = app.chat.settings.reasoning
        self._expand = app.chat.settings.expand
        self._steps += (step for _, step in app.chat.news(self._seen))
        live = app.chat.live
        if self._live:
            await self._live.show()
        if len(self._steps) - self._first > 2 * _SHOWN and self.is_vertical_scroll_end:
            await self._start_at(len(self._steps) - _SHOWN)

        wanted = [*self._steps[self._first :], *([live] if live else [])]
        pairs = zip(wanted, self._shown, strict=False)
        same = sum(1 for _ in takewhile(lambda pair: pair[0] is pair[1][0], pairs))
        # A turn is gone if it did not fit, and gets sent again.
        for _, gone in self._shown[same:]:
            await gone.remove()
        self._shown[same:] = [(step, self._view(step)) for step in wanted[same:]]
        if same < len(wanted):
            await self._turns.mount_all(
                [new for _, new in self._shown[same:]], before=self._waiting
            )

        last = self._shown[-1][1] if self._shown else None
        self._live = last if live and isinstance(last, TurnView) else None
        if switched or (live and live.prompt is not None and same < len(wanted)):
            # Start at the point being resumed, or follow a new reply.
            self.anchor()
        await self._show_waiting(app.waiting_prompt)

    async def show_earlier(self) -> None:
        """Shows more of what came before."""
        height = self._turns.size.height
        await self._start_at(max(self._first - _SHOWN, 0))
        # What was in view stays there.
        self.call_after_refresh(
            lambda: self.scroll_relative(y=self._turns.size.height - height, animate=False)
        )

    async def page(self, pages: int) -> None:
        if pages > 0:
            self.scroll_page_down(animate=False)
        elif self.scroll_y > 0:
            self.scroll_page_up(animate=False)
        elif self._first:
            await self.show_earlier()

    async def on_click(self, event: events.Click) -> None:
        if event.widget is self._earlier:
            await self.show_earlier()

    def unfold_all(self) -> None:
        """Unfolds everything, or folds it again."""
        self._unfolded = not self._unfolded
        for fold in self.query(Fold):
            fold.set_open(self._unfolded)
        for turn in self.query(TurnView):
            turn.unfolded = self._unfolded

    async def _start_over(self, chat: int) -> None:
        await self._turns.remove_children([view for _, view in self._shown])
        self._chat, self._steps, self._seen, self._shown = chat, [], Seen(), []
        self._first, self._live = 0, None
        self._earlier.display = False

    async def _start_at(self, first: int) -> None:
        """Makes `first` the first step that shows."""
        if first < self._first:
            more = [(step, self._view(step)) for step in self._steps[first : self._first]]
            await self._turns.mount_all([view for _, view in more], after=self._earlier)
            self._shown[:0] = more
        else:
            count = first - self._first
            await self._turns.remove_children([view for _, view in self._shown[:count]])
            del self._shown[:count]
        self._first = first
        self._earlier.display = first > 0
        self._earlier.update(f"▴ {first} earlier steps")

    def _view(self, step: Step) -> Widget:
        if isinstance(step, Turn):
            return TurnView(
                step, unfolded=self._unfolded, reasoning=self._reasoning, expand=self._expand
            )
        return NoteView(step, unfolded=self._unfolded)

    async def _show_waiting(self, prompt: Prompt | None) -> None:
        """Shows a prompt that goes out once the chat is compacted."""
        if self._waiting and prompt is None:
            await self._waiting.remove()
            self._waiting = None
        elif self._waiting is None and prompt is not None:
            self._waiting = _prompt(prompt)
            await self._turns.mount(self._waiting)


class Fold(Vertical):
    """A line that unfolds to more when clicked. The rest is only made then, as
    there can be a lot of it."""

    def __init__(self, *, unfolded: bool) -> None:
        super().__init__()
        self._head = Static(classes="head")
        self._body: Widget | None = None
        self._open = unfolded

    def on_mount(self) -> None:
        self.mount(self._head)
        self._head.can_focus = False
        self.refold()

    def on_click(self) -> None:
        # Not when text was selected.
        if not self.screen.get_selected_text():
            self.set_open(not self._open)

    def set_open(self, on: bool) -> None:
        self._open = on
        if self.is_mounted:
            self.refold()

    def refold(self) -> None:
        """Shows the line and what belongs under it."""
        self._head.update(self.head())
        wanted = self.body()
        if wanted is None:
            if self._body:
                self._body.remove()
                self._body = None
        elif self._body is None:
            self._body = wanted
            self.mount(wanted)
        else:
            self.update_body(self._body)

    @property
    def mark(self) -> str:
        return "▾ " if self._open else "▸ "

    def head(self) -> Content:
        raise NotImplementedError

    def body(self) -> Widget | None:
        """What to show under the line now, if anything."""
        raise NotImplementedError

    def update_body(self, body: Widget) -> None:
        """Brings the widget that `body` once made up to date."""


class ThoughtsView(Fold):
    def __init__(self, turn: Turn, *, unfolded: bool) -> None:
        super().__init__(unfolded=unfolded)
        self._turn = turn
        self._began = time.monotonic()
        self._shown = turn.thoughts

    def head(self) -> Content:
        if self._turn.thought_for is not None:
            text = f"{self.mark}Thought for {took(self._turn.thought_for)}"
        else:
            since = time.monotonic() - self._began
            text = f"{spinner(since)} Thinking… {elapsed(since)}"
        return Content.styled(text, "dim")

    def body(self) -> Widget | None:
        if not self._open or not self._turn.thoughts:
            return None
        self._shown = self._turn.thoughts
        return Markdown(self._shown, classes="thoughts", open_links=False)

    def update_body(self, body: Widget) -> None:
        if self._turn.thoughts != self._shown and isinstance(body, Markdown):
            body.append(self._turn.thoughts[len(self._shown) :])
            self._shown = self._turn.thoughts


class CallView(Fold):
    def __init__(self, call: Call, *, stopped: bool, unfolded: bool) -> None:
        super().__init__(unfolded=unfolded)
        self.call = call
        self.stopped = stopped
        self._began = time.monotonic()

    def head(self) -> Content:
        title, target = tools.describe(self.call)
        first, _, more = target.strip().partition("\n")
        done = self.call.output
        if done is None:
            since = time.monotonic() - self._began
            mark, facts, style = f"{spinner(since)} ", elapsed(since), "dim"
        else:
            parts = [done.summary] if done.summary else []
            if done.took >= 0.1:
                parts.append(took(done.took))
            if done.failed and not done.summary:
                parts.insert(0, "stopped" if self.stopped else "failed")
            mark, facts = self.mark, " · ".join(parts)
            style = "$error" if done.failed and not self.stopped else "dim"
        # The command makes room for the facts.
        room = self.content_size.width - len(mark) - len(title) - len(facts) - 3
        command = Content(first + (" …" if more else ""))
        if room > 0:
            command = command.truncate(room, ellipsis=True)
        return Content.assemble(
            (mark, "dim"), (title, "bold"), " " if first else "", command, "  ", (facts, style)
        )

    def on_resize(self) -> None:
        self.refold()

    def body(self) -> Widget | None:
        text = self._text()
        return Static(text, classes="output") if text is not None else None

    def update_body(self, body: Widget) -> None:
        text = self._text()
        if text is not None and isinstance(body, Static):
            body.update(text)

    def _text(self) -> Text | Group | Content | None:
        done = self.call.output
        if done and done.todo is not None:
            return full(done.todo) if self._open else None
        if done and done.answers:
            return replies(done.answers)
        if done and done.diff:
            return _diff(done.diff, None if self._open else self.content_size.width - 4)
        code = tools.code(self.call)
        pictures = [preview(file) for file in done.files if file.images] if done else []
        if pictures and not (self._open and code):
            more = f"\n… {len(pictures) - 1} more" if len(pictures) > 1 else ""
            return pictures[0] + Text(more, "dim")
        output = (done.text if done else self.call.live).rstrip()
        if self._open and code:
            text = _numbered(code) + Text("\n\n") + Text.from_ansi(output)
            return Group(text, *pictures) if pictures else text
        if self._open:
            _, target = tools.describe(self.call)
            target = target.strip()
            # Only if the line above cannot show all of it.
            whole = "\n" not in target and len(target) < self.content_size.width - 30
            return Text("" if whole else f"{target}\n\n") + Text.from_ansi(output)
        if done is None:
            lines = output.splitlines()[-_PREVIEW:]
        elif done.failed and not self.stopped:
            # Why it failed tends to be at the end. The line above has the rest.
            lines = output.removesuffix(f"[{done.summary}]").rstrip().splitlines()[-_REASON:]
            if code:
                # Not where in a library it went wrong.
                lines = [line for line in lines if not line.startswith(" ")]
        else:
            return None
        return Text.from_ansi("\n".join(lines)) if any(lines) else None


def _is_plan(call: Call) -> bool:
    """A new to-do list. After that, the one over the composer shows how it goes."""
    return call.name == "todo" and tools.describe(call)[1] == tools.NEW_LIST


def _numbered(code: str) -> Text:
    lines = code.expandtabs(4).split("\n")
    digits = len(str(len(lines)))
    return Text("\n").join(
        Text.assemble((f"{number:>{digits}} ", "dim"), line) for number, line in enumerate(lines, 1)
    )


def _diff(diff: str, width: int | None) -> Text:
    """The changed lines with their numbers, in color. If there is only so much
    `width`, just the first of them and what is right beside them."""
    rows: list[tuple[str, str, str]] = []
    old = new = 0
    # The two before name the file, which the line above does too.
    for line in diff.split("\n")[2:]:
        if found := re.match(r"@@ -(\d+)\S* \+(\d+)", line):
            old, new = int(found[1]), int(found[2])
            if rows:
                rows.append(("", "", "⋯"))
            continue
        sign, text = line[:1], line[1:].expandtabs(4)
        if text.startswith("[… "):
            rows.append(("", "", text))
            continue
        rows.append((str(old if sign == "-" else new), sign, text))
        old += sign != "+"
        new += sign != "-"
    if width is not None:
        changed = [sign in ("+", "-") for _, sign, _ in rows]
        rows = [
            row for i, row in enumerate(rows) if not row[0] or any(changed[max(i - 1, 0) : i + 2])
        ]
    shown = rows if width is None or len(rows) <= _DIFF + 2 else rows[:_DIFF]
    digits = max((len(number) for number, _, _ in shown), default=0)
    room = None if width is None else max(width - digits - 3, 1)
    out = Text()
    for number, sign, text in shown:
        style = {"+": "green", "-": "red"}.get(sign, "" if number else "dim")
        if room is not None and len(text) > room:
            text = f"{text[: room - 1]}…"
        out.append(f"{number:>{digits}} ", "dim").append(f"{sign or ' '} {text}\n", style)
    if len(shown) < len(rows):
        out.append(f"{'':{digits}}   … {len(rows) - len(shown)} more lines", "dim")
    out.rstrip()
    return out


class NoteView(Fold):
    """The line where the chat was compacted; it unfolds to the note."""

    def __init__(self, compaction: Compaction, *, unfolded: bool) -> None:
        super().__init__(unfolded=unfolded)
        self._compaction = compaction

    def head(self) -> Content:
        before, after = tokens(self._compaction.before), tokens(self._compaction.after)
        return Content.styled(f"{self.mark}Compacted · {before} → {after} tokens", "dim")

    def body(self) -> Widget | None:
        if not self._open:
            return None
        return Markdown(self._compaction.note, classes="output", open_links=False)


class _AnswerParser:
    """Reuse the Markdown parser for appends. Textual reparses the last block;
    don't guess its language or re-highlight a large program on every frame.
    """

    def __init__(self) -> None:
        self.parser = MarkdownIt("gfm-like")
        self.parser.core.ruler.push("streaming_code", self._code)
        self.deferred = False
        self.writing = True

    def __call__(self) -> MarkdownIt:
        return self.parser

    def _code(self, state: StateCore) -> None:
        self.deferred = False
        if not self.writing or not state.tokens:
            return
        token = state.tokens[-1]
        if token.type != "fence" or not token.map:
            return
        # The opening line plus the code, but no closing line yet.
        lines = token.content.count("\n") + int(not token.content.endswith("\n"))
        if token.map[1] - token.map[0] == lines + 1 and (
            not token.info or len(token.content) > 2048
        ):
            token.info = "text"
            self.deferred = True


class TurnView(Vertical):
    """The prompt, the reasoning, the answer and the tool calls."""

    def __init__(self, turn: Turn, *, unfolded: bool, reasoning: bool, expand: bool) -> None:
        super().__init__()
        self._reasoning = reasoning
        self._expand = expand
        self.unfolded = unfolded
        self.turn = turn
        self._thoughts: ThoughtsView | None = None
        self._answer: Markdown | None = None
        self._parser: _AnswerParser | None = None
        self._shown = ""
        """The part of the answer that shows."""
        self._calls: list[CallView] = []
        self._ended = False

    async def on_mount(self) -> None:
        if isinstance(self.turn.input, Prompt):
            await self.mount(_prompt(self.turn.input))
        await self.show()

    async def show(self) -> None:
        """Brings the widgets up to date. Parts are only ever added to."""
        turn = self.turn
        if self._reasoning:
            await self._show_thoughts(turn)
        await self._show_answer(turn)
        for call in turn.calls[len(self._calls) :]:
            unfolded = self.unfolded or self._expand
            self._calls.append(CallView(call, stopped=False, unfolded=unfolded or _is_plan(call)))
            await self.mount(self._calls[-1])
        for view in self._calls:
            view.stopped = turn.phase in (Phase.STOPPED, Phase.STEERED)
            view.refold()
        if (ending := _ending(turn)) and not self._ended:
            self._ended = True
            await self.mount(ending)

    async def _show_thoughts(self, turn: Turn) -> None:
        if turn.phase != Phase.THINKING and turn.thought_for is None:
            return
        if self._thoughts is None:
            self._thoughts = ThoughtsView(turn, unfolded=self.unfolded)
            await self.mount(self._thoughts, before=self._answer)
        else:
            self._thoughts.refold()

    async def _show_answer(self, turn: Turn) -> None:
        # More may arrive while this is being drawn.
        answer, shown = turn.answer, self._shown
        writing = turn.phase == Phase.ANSWERING
        if answer == shown and not (self._parser and self._parser.deferred and not writing):
            return
        self._shown = answer
        if self._answer is None:
            if not writing:
                self._answer = Markdown(answer, classes="answer", open_links=False)
                await self.mount(self._answer)
                return
            # Start with append even for the first chunk: it may already span
            # several lines of a block that the next chunk continues.
            self._parser = _AnswerParser()
            self._answer = Markdown(classes="answer", open_links=False, parser_factory=self._parser)
            await self.mount(self._answer)
        assert self._parser is not None
        self._parser.writing = writing
        # An empty append on stop finishes highlighting an unclosed fence.
        await self._answer.append(answer[len(shown) :])


def _prompt(prompt: Prompt) -> Static:
    if prompt.label:
        return Static(Content.styled(prompt.label, "dim"), classes="prompt")
    # As typed: what the user pasted is not always Markdown.
    if not prompt.attachments:
        return Static(Content(prompt.prompt), classes="prompt")
    shown = Text()
    for file in prompt.attachments:
        if shown:
            shown.append("\n")
        shown.append(file.label, "bold")
        if picture := preview(file):
            shown.append("\n")
            shown.append(picture)
    if prompt.prompt:
        shown.append("\n" + prompt.prompt)
    return Static(shown, classes="prompt")


def _ending(turn: Turn) -> Static | None:
    match turn.phase:
        case Phase.STEERED:
            return Static(Content.styled("Steered", "dim"), classes="ending")
        case Phase.STOPPED:
            return Static(Content.styled("Stopped", "dim"), classes="ending")
        case Phase.CUT_OFF:
            text = Content.styled("Cut off at the length limit", "$warning")
            return Static(text, classes="ending")
        case Failed(failed=error):
            return Static(Content.styled(error, "$error"), classes="ending")
        case _:
            return None


def spinner(since: float) -> str:
    return _SPINNER[int(since * 10) % len(_SPINNER)]


def elapsed(seconds: float) -> str:
    """How long something has been going on."""
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}m {rest:02}s" if minutes else f"{rest}s"


def took(seconds: float) -> str:
    """How long something took."""
    return f"{seconds:.1f}s" if seconds < 60 else elapsed(seconds)
