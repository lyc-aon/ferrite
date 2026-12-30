"""The model's questions, over the message field."""

from collections.abc import Callable

from textual import events
from textual.containers import VerticalScroll
from textual.content import Content
from textual.widgets import Static

from ferrite.questions import UNANSWERED, Answer, Form


class _Row(Static):
    def __init__(self, content: Content, act: Callable[[], object], *, marked: bool) -> None:
        super().__init__(content, classes="marked" if marked else "")
        self._act = act

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self._act()


class AskCard(VerticalScroll, can_focus=False):
    def __init__(self, changed: Callable[[], object]) -> None:
        super().__init__(id="ask")
        self._changed = changed
        self._shown: tuple[Form | None, list[Content]] = (None, [])

    async def show(self, form: Form | None) -> None:
        self.display = form is not None
        rows = _rows(form) if form else []
        shown = form, [content for content, _, _ in rows]
        if shown == self._shown:
            return
        self._shown = shown
        self.border_title = "Ask"
        if form and len(form.entries) > 1:
            self.border_title = f"Ask · {form.answered} of {len(form.entries)} answered"
        self.border_subtitle = "↑↓ ⏎ pick · space tick · ⇥ next question · esc stop"
        await self.remove_children()

        def then(act: Callable[[], object]) -> Callable[[], None]:
            def run() -> None:
                act()
                self._changed()

            return run

        await self.mount_all(_Row(what, then(act), marked=marked) for what, act, marked in rows)
        for row in self.query(".marked"):
            self.call_after_refresh(row.scroll_visible, animate=False)


type _Line = tuple[Content, Callable[[], object], bool]


def _rows(form: Form) -> list[_Line]:
    rows: list[_Line] = []
    for index, entry in enumerate(form.entries):

        def look(index: int = index) -> None:
            form.open = index

        question = entry.question
        if index != form.open:
            said = entry.answer.text or " · ".join(option.label for option in question.options)
            mark = ("✓ ", "$success") if entry.is_answered else ("○ ", "dim")
            folded = Content.assemble(mark, question.question)
            if said:
                folded = Content.assemble(folded, "\n    ", (said, "dim"))
            rows.append((folded, look, False))
            continue
        rows.append((Content.styled(question.question, "bold"), look, False))
        for row, option in enumerate(question.options):
            on = row in entry.chosen
            box = ("☑" if on else "☐") if question.multi else ("●" if on else "○")
            line = _option(f"{box} {option.label}", option.description, marked=row == entry.marked)
            if option.recommended:
                line = Content.assemble(line, ("  recommended", "$secondary"))
            rows.append((line, lambda row=row: form.click(row), row == entry.marked))
            if row == entry.marked and option.preview:
                lines = option.preview.strip().splitlines()
                shown = "\n".join(f"      {x}" for x in lines if not x.startswith("```"))
                rows.append((Content.styled(shown, "dim"), look, False))
        last = entry.marked == len(question.options)
        own = f"“{entry.own}”" if entry.own else "type it below"
        name = "Other…" if question.options else "Your answer"
        rows.append((_option(f"  {name}", own, marked=last), form.mark_own, last))
    return rows


def _option(label: str, detail: str, *, marked: bool) -> Content:
    return Content.assemble(
        ("› " if marked else "  ", "$secondary"),
        (label, "bold" if marked else ""),
        (f"  {detail}" if detail else "", "dim"),
    )


def replies(answers: tuple[Answer, ...]) -> Content:
    """For the transcript."""
    return Content("\n").join(
        Content.assemble(
            answer.question,
            "\n",
            ("✓ " if answer.text else "", "$success"),
            (answer.text or UNANSWERED, "" if answer.text else "dim"),
        )
        for answer in answers
    )
