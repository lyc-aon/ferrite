"""Questions the model has for the user: a form that both interfaces show.

As in Oh My Pi, all questions stand in one card and one is open at a time. An
answer opens the next one, and the last answer sends them all.
"""

import asyncio
from collections.abc import Sequence

from pydantic import BaseModel, Field

UNANSWERED = "(no answer)"


class Option(BaseModel):
    label: str
    description: str = ""
    preview: str = Field(
        default="", description="Markdown to show with it, such as some code; rarely needed"
    )
    recommended: bool = Field(default=False, description="The one you would take, if any")


class Question(BaseModel):
    question: str = Field(min_length=1)
    options: list[Option] = Field(
        default=[], description="2 to 5 full answers; left out, the user types one"
    )
    multi: bool = Field(
        default=False, description="Several options can be taken; false if left out"
    )


class Ask(BaseModel, defer_build=True):
    """The arguments of a call."""

    questions: list[Question] = Field(min_length=1)


class Answer(BaseModel, frozen=True):
    question: str
    chosen: tuple[str, ...] = ()
    own: str = ""
    """What the user wrote instead, or besides."""

    @property
    def text(self) -> str:
        return ", ".join([*self.chosen, *([self.own] if self.own else [])])


class _Entry:
    """One question on the form."""

    def __init__(self, question: Question) -> None:
        self.question = question
        self.chosen: set[int] = set()
        self.own = ""
        options = question.options
        self.marked = next((i for i, option in enumerate(options) if option.recommended), 0)
        """The row that Enter takes. The one after the options is for an answer of
        the user's own."""

    @property
    def is_answered(self) -> bool:
        return bool(self.chosen or self.own)

    @property
    def answer(self) -> Answer:
        options = self.question.options
        chosen = tuple(options[i].label for i in sorted(self.chosen))
        return Answer(question=self.question.question, chosen=chosen, own=self.own)


class Form:
    def __init__(self, questions: Sequence[Question]) -> None:
        self.entries = [_Entry(question) for question in questions]
        self.open = 0
        """The question being answered."""
        self._answers: asyncio.Future[list[Answer]] = asyncio.get_running_loop().create_future()

    async def answers(self) -> list[Answer]:
        """Waits for the user."""
        return await self._answers

    @property
    def current(self) -> _Entry:
        return self.entries[self.open]

    @property
    def answered(self) -> int:
        return sum(entry.is_answered for entry in self.entries)

    # What the user does

    def move(self, step: int) -> None:
        """To another row, and past the last one into the next question."""
        row = self.current.marked + step
        if 0 <= row <= len(self.current.question.options):
            self.current.marked = row
        elif 0 <= self.open + step < len(self.entries):
            self.open += step
            self.current.marked = 0 if step > 0 else len(self.current.question.options)

    def switch(self, step: int) -> None:
        self.open = min(max(self.open + step, 0), len(self.entries) - 1)

    def choose(self, row: int, *, question: int | None = None) -> None:
        """Takes an option, or takes it back if there can be several. A `question`
        that is not open stays that way."""
        entry = self.current if question is None else self.entries[question]
        if not 0 <= row < len(entry.question.options):
            return
        entry.marked = row
        if entry.question.multi:
            entry.chosen ^= {row}
        else:
            entry.chosen, entry.own = {row}, ""

    def click(self, row: int) -> None:
        """Takes an option of the open question, and goes on if that settles it."""
        self.choose(row)
        if not self.current.question.multi and row < len(self.current.question.options):
            self._go_on()

    def mark_own(self) -> None:
        """To the row for an answer of the user's own."""
        self.current.marked = len(self.current.question.options)

    def enter(self) -> None:
        """Takes the marked option and goes on. If there can be several and some are
        taken, it just goes on."""
        entry = self.current
        if not (entry.question.multi and entry.is_answered):
            if entry.marked >= len(entry.question.options):
                return  # This one has to be written.
            self.choose(entry.marked)
        self._go_on()

    def write(self, text: str) -> None:
        """Answers in the user's own words."""
        entry = self.current
        entry.own = text.strip()
        if not entry.question.multi:
            entry.chosen = set()
        self._go_on()

    def submit(self) -> None:
        """Sends the answers there are."""
        if not self._answers.done():
            self._answers.set_result([entry.answer for entry in self.entries])

    def _go_on(self) -> None:
        count = len(self.entries)
        order = ((self.open + step) % count for step in range(1, count + 1))
        following = next((i for i in order if not self.entries[i].is_answered), None)
        if following is None:
            self.submit()
        else:
            self.open = following


def written(answers: Sequence[Answer]) -> str:
    """The answers for the model."""
    if not any(answer.text for answer in answers):
        return "The user sent the form without an answer. Go on as you think best."
    lines: list[str] = []
    for answer in answers:
        lines.append(f"Q: {answer.question}")
        lines += [f"A: {label}" for label in answer.chosen]
        if answer.own:
            lines.append(f"A, in the user's own words: {answer.own}")
        if not answer.text:
            lines.append(f"A: {UNANSWERED}")
    return "\n".join(lines)
