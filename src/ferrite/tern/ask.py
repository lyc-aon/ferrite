"""The model's questions as a card over the composer, in the look Tern has for it."""

from collections.abc import Callable
from shutil import get_terminal_size

from tern_sdk import Node, ui
from tern_sdk.ui import span

from ferrite.questions import UNANSWERED, Answer, Form

_AROUND = 16
"""Lines that the message field, the buttons and a bit of the chat take."""
_WIDTH = 90
"""About how many characters fit into one."""
_PILLS = 4
"""How many options of a folded question show."""
_PILL = 24
"""And how much of each, in characters."""


def card(form: Form, path: str, stop: Callable[[], object]) -> Node:
    """`path` is the node it goes into."""
    count = len(form.entries)
    # The message field has to stay in view, however much there is to choose from.
    room = max(get_terminal_size().lines - _AROUND, 8)
    tall = _height(form) > room
    where = f"{path}.ask.{'fit.' if tall else ''}body"
    questions = [
        _open(form, index, f"{where}.q{index}.options")
        if index == form.open
        else _folded(form, index)
        for index in range(count)
    ]
    body = ui.col(*questions, key="body", role="omp.ask.card.body", gap="lg")
    if tall:
        body = ui.scroll(body, key="fit", max={"h": f"{room}lines"})
    progress = ui.text(
        [span(f"{form.answered} of {count} answered", "muted")],
        key="progress",
        role="omp.ask.card.progress",
    )
    return ui.col(
        body,
        ui.row(
            progress if count > 1 else None,
            ui.col(key="space", grow=1),
            _button("Cancel", "cancel", "Stop here  esc", stop),
            _button("Submit", "submit", "Send the answers as they are", form.submit),
            key="actions",
            role="omp.actions",
            align="center",
            gap="sm",
        ),
        key="ask",
        role="omp.ask.card",
        gap="md",
    )


def _height(form: Form) -> float:
    """About how many lines the questions take, as Tern draws them."""
    question = form.current.question
    # The question itself and the last row, for an answer in the user's own words.
    lines = 7.4 + len(question.question) // _WIDTH
    for option in question.options:
        lines += 2.2 + (1.2 + len(option.description) // _WIDTH if option.description else 0)
    lines += max(
        (6 + option.preview.count("\n") for option in question.options if option.preview),
        default=0,
    )
    folded = (entry for entry in form.entries if entry is not form.current)
    return lines + sum(4.6 if entry.question.options else 2.6 for entry in folded)


def _button(label: str, key: str, title: str, act: Callable[[], object]) -> Node:
    return ui.button(
        label,
        key=key,
        role="omp.btn",
        title=title,
        variant="primary" if key == "submit" else None,
        on_click=lambda _: act(),
    )


def _open(form: Form, index: int, path: str) -> Node:
    entry = form.entries[index]
    question = entry.question
    kind = "check" if question.multi else "option"
    rows = [
        ui.item(
            option.label,
            key=str(row),
            role=f"omp.ask.{kind}",
            detail=option.description or None,
            value="Recommended" if option.recommended else None,
            tone="accent" if row in entry.chosen else None,
            icon="check" if question.multi and row in entry.chosen else None,
            on_click=lambda _, row=row: form.click(row),
        )
        for row, option in enumerate(question.options)
    ]
    rows.append(
        ui.item(
            "Other…" if question.options else "Your answer",
            key=str(len(question.options)),
            role="omp.ask.other.check" if question.multi else "omp.ask.other",
            detail=f"“{entry.own}”" if entry.own else "Type it below",
            tone="accent" if entry.own else None,
            icon="check" if question.multi and entry.own else None,
            on_click=lambda _: form.mark_own(),
        )
    )
    options = question.options
    preview = options[entry.marked].preview if entry.marked < len(options) else ""
    return ui.col(
        ui.md(question.question, key="question", role="omp.ask.question"),
        ui.list(*rows, key="options", role="omp.ask.options", selected=f"{path}.{entry.marked}"),
        ui.md(preview, key="preview", role="omp.ask.preview") if preview else None,
        key=f"q{index}",
        role="omp.ask.open",
        gap="sm",
        props={"reveal": {"at": "nearest", "n": index}},
    )


def _folded(form: Form, index: int) -> Node:
    """The question, over its options or what the user wrote. A click opens it."""
    entry = form.entries[index]

    def look(_: object) -> None:
        form.open = index

    pills: list[Node] = []
    if not entry.own or entry.question.multi:
        options = list(enumerate(entry.question.options))
        # What was chosen always shows.
        first = sorted(options, key=lambda option: option[0] not in entry.chosen)[:_PILLS]
        for row, option in sorted(first, key=lambda option: option[0]):
            chosen = row in entry.chosen
            label = option.label
            pills.append(
                ui.button(
                    label if len(label) <= _PILL else label[: _PILL - 1].rstrip() + "…",
                    key=f"p{row}",
                    role="omp.ask.pill",
                    size="sm",
                    icon="check" if chosen else None,
                    title=label,
                    props={"on": True} if chosen else None,
                    on_click=lambda _, row=row: form.choose(row, question=index),
                )
            )
        if more := len(options) - len(first):
            pills.append(
                ui.button(
                    f"+{more}", key="more", role="omp.ask.pill.more", size="sm", on_click=look
                )
            )
    if entry.own:
        own = ui.text(
            f"“{entry.own}”", key="own", role="omp.ask.fold.answer", tone="muted", truncate="end"
        )
        pills.append(own)
    done = entry.is_answered
    return ui.col(
        ui.row(
            ui.text(
                [span("✓" if done else "○", "success" if done else "muted")],
                key="mark",
                role="omp.ask.fold.mark",
            ),
            ui.text(
                " ".join(entry.question.question.split()),
                key="question",
                role="omp.ask.fold.question",
                wrap="word",
            ),
            key="head",
            role="omp.ask.fold.head",
            gap="sm",
            align="baseline",
        ),
        ui.row(*pills, key="pills", role="omp.ask.pills", gap="xs", align="center", wrap=True)
        if pills
        else None,
        key=f"q{index}",
        role="omp.ask.fold",
        gap="xs",
        title="Answer this question",
        on_click=look,
    )


def replies(answers: tuple[Answer, ...], key: str) -> Node:
    """For the transcript."""
    return ui.col(
        *(
            ui.section(
                ui.text(answer.question, key="question", wrap="word"),
                ui.row(
                    ui.icon("check", key="mark", tone="success"),
                    ui.text(answer.text, key="answer", wrap="word"),
                    key="reply",
                    role="omp.tool.answer",
                    gap="sm",
                    align="baseline",
                )
                if answer.text
                else ui.text([span(UNANSWERED, "dim")], key="none", role="omp.tool.answer.off"),
                key=f"a{index}",
            )
            for index, answer in enumerate(answers)
        ),
        key=key,
        role="omp.ask.answers",
        gap="sm",
    )
