"""Questions for the user: the form, and that the answers get to the model."""

import asyncio
import json
from collections.abc import Callable
from unittest.mock import Mock

import pytest
from conftest import STOP, Serve, call, events, make_model, text, usage
from tern_sdk import Key, Session

from ferrite import tools
from ferrite.agent import Agent
from ferrite.app import App, Start
from ferrite.attachments import prepare
from ferrite.chat import Chat, Phase, Prompt
from ferrite.models import Call, Json, Output
from ferrite.preferences import Settings
from ferrite.questions import Answer, Form, Question, written
from ferrite.tern import Window
from ferrite.tern.ask import card, replies
from ferrite.tui import Tui
from ferrite.tui.ask import AskCard
from ferrite.tui.dialogs import UsageDialog

ASKED: list[Json] = [
    {
        "question": "Where should it live?",
        "options": [
            {"label": "SQLite", "description": "One file"},
            {"label": "Redis", "recommended": True, "preview": "```sh\nredis-server\n```"},
        ],
    },
    {
        "question": "What goes?",
        "multi": True,
        "options": [{"label": "Old"}, {"label": "Empty"}, {"label": "Lost"}],
    },
    {"question": "What should it say?"},
]


def make_form() -> Form:
    return Form([Question.model_validate(question) for question in ASKED])


async def said(form: Form) -> list[str]:
    async with asyncio.timeout(1):
        return [answer.text for answer in await form.answers()]


async def test_answers_open_the_next_question_and_the_last_one_sends():
    form = make_form()
    assert form.current.marked == 1  # What the model recommends.
    form.enter()
    assert form.open == 1 and form.answered == 1
    form.choose(0)
    form.move(1)
    form.move(1)
    form.choose(2)
    form.enter()
    assert form.open == 2
    # This one has no options, so there is nothing to take.
    form.enter()
    assert form.open == 2 and form.answered == 2
    form.write("  Come back! ")
    assert await said(form) == ["Redis", "Old, Lost", "Come back!"]


async def test_going_back_and_changing_an_answer():
    form = make_form()
    form.write("Postgres")
    form.switch(-1)
    assert form.open == 0 and form.current.own == "Postgres"
    form.click(0)
    assert form.current.answer.question == "What goes?"
    # Several can be taken, together with something else, and taken back.
    form.click(0)
    form.click(1)
    form.click(0)
    form.write("very big ones")
    # From a folded question, without opening it.
    form.choose(1, question=0)
    assert form.open == 2
    form.submit()
    form.submit()
    assert await said(form) == ["Redis", "Empty, very big ones", ""]


async def test_the_arrows_cross_into_the_other_questions():
    form = make_form()
    form.move(1)
    assert form.current.marked == 2  # An answer of the user's own.
    form.enter()
    assert form.open == 0 and not form.answered
    form.move(1)
    assert (form.open, form.current.marked) == (1, 0)
    form.move(-1)
    assert (form.open, form.current.marked) == (0, 2)
    form.switch(-1)
    form.switch(5)
    assert form.open == 2


def test_what_the_model_is_told():
    answers = [Answer(question="A?", chosen=("x", "y"), own="z"), Answer(question="B?")]
    assert written(answers) == (
        "Q: A?\nA: x\nA: y\nA, in the user's own words: z\nQ: B?\nA: (no answer)"
    )
    assert "as you think best" in written(answers[1:])


def asking(serve: Serve, sent: list[Json]) -> App:
    replies = [call("a", "ask", {"questions": ASKED}), (text("Fine."),)]

    def answer(body: Json) -> str:
        sent.append(body)
        return events(*usage(9, 1), *replies[len(sent) - 1], STOP)

    return App(serve(answer), Chat(), Settings(suggest=False), "org/m")


async def until(ready: Callable[[], object]) -> None:
    async with asyncio.timeout(5):
        while not ready():  # noqa: ASYNC110
            await asyncio.sleep(0.01)


async def test_the_text_interface_asks_and_goes_on(serve: Serve):
    sent: list[Json] = []
    app = asking(serve, sent)
    tui = Tui(app, Start.NEW)
    async with tui.run_test(size=(90, 40)) as user:
        await until(lambda: not app.is_loading)
        app.submit("go")
        await until(lambda: app.form and tui.query_one(AskCard).display)
        await user.pause(0.05)
        rows = [str(row.render()) for row in tui.query("#ask _Row")]
        assert any("redis-server" in row for row in rows) and "```" not in "".join(rows)
        await user.press("up", "enter")
        await user.pause(0.05)
        await user.press("space", "down", "space", "enter")
        assert tui.draft == "" and app.form and app.form.open == 2
        # A command is no answer. The question is still there after it.
        await user.press(*"/usage", "enter")
        await until(lambda: isinstance(tui.screen, UsageDialog))
        await user.press("escape")
        await until(lambda: not isinstance(tui.screen, UsageDialog))
        assert tui.draft == "" and app.form and app.form.open == 2 and not app.agent.queued
        await user.press(*"/tmp is ok", "enter")
        await until(lambda: not app.is_busy)
        await user.pause(0.05)
        assert not tui.query_one(AskCard).display and tui.draft == ""
    result = json.dumps(sent[1]["messages"])
    assert "A: SQLite" in result and "A: Empty" in result and "/tmp is ok" in result
    output = app.chat.turns[0].calls[0].output
    assert output and [answer.text for answer in output.answers][:2] == ["SQLite", "Old, Empty"]


async def test_escape_stops_and_a_file_goes_with_a_message(serve: Serve):
    sent: list[Json] = []
    app = asking(serve, sent)
    tui = Tui(app, Start.NEW)
    async with tui.run_test() as user:
        await until(lambda: not app.is_loading)
        app.submit("go")
        await until(lambda: app.form)
        await user.press("escape")
        await until(lambda: not app.is_busy)
        assert app.form is None and app.chat.turns[-1].phase == Phase.STOPPED
        sent.clear()
        app.submit("again")
        await until(lambda: app.form)
        app.attachments = prepare([__file__])
        await user.press(*"like this", "enter")
        await until(lambda: not app.is_busy)
    result = json.dumps(sent[1]["messages"])
    assert "See my next message" in result and "test_ask.py" in result and "like this" in result


async def test_nobody_to_ask(serve: Serve):
    replies = [call("a", "ask", {"questions": ASKED}), (text("I took Redis."),)]
    chat = Chat(model=make_model())
    agent = Agent(serve(lambda _: events(*usage(9, 1), *replies.pop(0), STOP)), chat)
    await agent.run(Prompt(prompt="go"))
    assert "nobody is there" in chat.turns[0].calls[0].result
    assert tools.allowed(Settings(access="Read only"), "ask")


@pytest.mark.parametrize("lines", [80, 36, 24])
async def test_the_card_in_tern(lines: int, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LINES", str(lines))
    monkeypatch.setenv("COLUMNS", "80")
    form = make_form()
    form.enter()
    body = card(form, "dock.stack", lambda: None).children[0]
    # Only what does not fit scrolls.
    assert (body.kind == "scroll") == (lines < 80)
    assert len(replies((Answer(question="A?", chosen=("x",)),), "answers").children) == 1


async def test_tern_takes_back_the_space_that_ticks(serve: Serve):
    app = asking(serve, [])
    session = Mock(spec=Session, closed=False)
    surface = session.open.return_value
    surface.id, surface.blocked = "sf", False
    app.view = window = Window(app, session)
    app.agent.form = form = make_form()
    form.switch(1)
    drawing = asyncio.create_task(window._keep_drawing())  # pyright: ignore[reportPrivateUsage]
    window._key(Key("space", text=" "))  # pyright: ignore[reportPrivateUsage]
    await until(lambda: surface.render.call_count == 2)
    drawing.cancel()
    assert form.current.chosen == {0} and window.draft == ""
    # It draws typing by itself until a frame has it, and would hide the hint.
    dock = [str(call.kwargs["dock"]) for call in surface.render.call_args_list]
    assert ["'text': ' '" in frame for frame in dock] == [True, False]


def test_how_it_reads_in_the_chat():
    asked = Call(id="1", name="ask", arguments=json.dumps({"questions": ASKED}))
    asked.output = Output(text="", summary="", failed=False, took=0)
    assert tools.describe(asked) == ("Ask", "Where should it live? and 2 more")
    assert tools.describe(Call(id="1", name="ask", arguments="{}")) == ("Ask", "")
