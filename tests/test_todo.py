"""The to-do list: what the model can do to it, and that it stays with the chat."""

import asyncio
import json

import pytest
from conftest import STOP, Serve, call, events, make_model, text, usage

from ferrite import sessions, todo, tools
from ferrite.agent import Agent
from ferrite.app import App, Start
from ferrite.chat import RESULTS, Chat, Prompt
from ferrite.errors import FerriteError
from ferrite.models import Call, Json, Output
from ferrite.preferences import Settings
from ferrite.tern.todo import checklist
from ferrite.todo import Change, List, Status
from ferrite.tui import Tui
from ferrite.tui.todo import brief, full

PLAN: Json = {
    "op": "init",
    "list": [
        {"phase": "Look", "items": ["Read the config", "Find the bug"]},
        {"phase": "Fix", "items": ["Change the parser", "Run the tests"]},
    ],
}


def change(stages: List, **arguments: object) -> List:
    return todo.apply(stages, Change.model_validate(arguments))


def states(stages: List) -> str:
    marks = {Status.PENDING: ".", Status.ACTIVE: ">", Status.DONE: "x", Status.DROPPED: "-"}
    return " ".join("".join(marks[task.status] for task in stage.tasks) for stage in stages)


def test_the_next_open_task_starts_by_itself():
    stages = change((), **PLAN)
    assert states(stages) == ">. .."
    stages = change(stages, op="done", task="read the  config.")
    assert states(stages) == "x> .."
    stages = change(stages, op="start", task="Run the tests")
    assert states(stages) == "x. .>"
    stages = change(stages, op="done", task=["Run the tests", "Find the bug"])
    assert states(stages) == "xx >x"
    stages = change(stages, op="append", items=["Update the notes"])
    assert [t.text for t in stages[1].tasks][-1] == "Update the notes"
    stages = change(stages, op="drop", phase="Fix")
    assert states(stages) == "xx -x-" and not todo.is_open(stages)
    assert "Nothing is left" in todo.written(stages)
    # A flat list, and one without its `op`.
    assert states(change((), op="init", items=["a", "b"])) == ">."
    assert states(change(stages, list=PLAN["list"])) == ">. .."


@pytest.mark.parametrize(
    ("arguments", "problem"),
    [
        ({"op": "done", "task": "2"}, "Read the config"),
        ({"op": "done"}, "needs a task"),
        ({"op": "drop", "phase": "Ship"}, "no phase"),
        ({"op": "start", "task": ["Find the bug", "Run the tests"]}, "only one"),
        ({"op": "append", "items": ["Find the bug"]}, "already"),
        ({"op": "append", "items": []}, "no tasks"),
        ({"op": "init"}, "no tasks"),
    ],
)
def test_a_mistake_says_what_to_do_instead(arguments: Json, problem: str):
    with pytest.raises(FerriteError, match=problem):
        change(change((), **PLAN), **arguments)


def listed(chat: Chat, arguments: Json) -> None:
    """The model changes its list."""
    made = Call(id=f"t{len(chat.turns)}", name="todo", arguments=json.dumps(arguments))
    chat.turns[-1].calls.append(made)
    stages = change(chat.todo, **arguments)
    made.output = Output(text=todo.written(stages), summary="", failed=False, took=0, todo=stages)


def test_it_shows_until_the_task_is_over():
    chat = Chat(model=make_model())
    chat.ask(Prompt(prompt="fix it"))
    assert chat.todo == chat.shown_todo == ()
    listed(chat, PLAN)
    chat.stop()
    chat.ask(Prompt(prompt="what is that?"))
    chat.stop()
    assert states(chat.shown_todo) == ">. .."
    # The model went on to something else and forgot about it.
    chat.ask(Prompt(prompt="another thing"))
    assert chat.shown_todo == () and states(chat.todo) == ">. .."
    chat.stop()
    chat.ask(Prompt(prompt="go on"))
    listed(chat, {"op": "drop", "task": [task.text for task in todo.tasks(chat.todo)]})
    assert states(chat.shown_todo) == "-- --"
    chat.stop()

    session = sessions.Session()
    session.save(chat)
    assert session.path
    session.close()
    assert Chat(turns=sessions.load(session.path).turns).todo == chat.todo
    chat.ask(Prompt(prompt="thanks"))
    assert chat.shown_todo == ()


async def test_the_model_goes_on_with_what_is_left(serve: Serve):
    replies = [
        [*call("a", "todo", PLAN), *call("b", "todo", {"op": "done", "task": "Read the config"})],
        [text("All set.")],
        [*call("c", "todo", {"op": "drop", "phase": "Fix"})],
        [text("Still the bug.")],
        [text("Bye.")],
    ]
    asked: list[Json] = []

    def answer(body: Json) -> str:
        asked.append(body)
        return events(*usage(9, 1), *replies[len(asked) - 1], STOP)

    chat = Chat(model=make_model())
    agent = Agent(serve(answer), chat)
    await agent.run(Prompt(prompt="do it"))
    # Both calls of one reply count, and it is only reminded once.
    assert states(chat.todo) == "x> --" and len(asked) == 4
    labels = [turn.input.label for turn in chat.turns if isinstance(turn.input, Prompt)]
    assert labels == ["", "3 left on the to-do list"]
    assert "Find the bug" in json.dumps(asked[2]) and "do it" not in labels
    # Nor for a list that this message had nothing to do with.
    await agent.run(Prompt(prompt="bye"))
    assert len(asked) == 5


async def test_a_question_to_the_user_is_no_reason_to_go_on(serve: Serve):
    replies = [[*call("a", "todo", PLAN)], [text("Which parser do you mean?")]]
    chat = Chat(model=make_model())
    agent = Agent(serve(lambda _: events(*usage(9, 1), *replies.pop(0), STOP)), chat)
    await agent.run(Prompt(prompt="do it"))
    assert not replies and chat.turns[-1].answer.endswith("?")


async def test_it_is_reminded_after_a_lot_of_work(serve: Serve):
    done = [call(f"c{i}", "bash", {"command": "true"}) for i in range(13)]
    replies = [
        [*call("a", "todo", PLAN)],
        [part for one in done for part in one],
        [text("And now?")],
    ]
    chat = Chat(model=make_model())
    agent = Agent(serve(lambda _: events(*usage(9, 1), *replies.pop(0), STOP)), chat)
    await agent.run(Prompt(prompt="do it"))
    told = ["left on the to-do list" in made.result for made in chat.turns[1].calls]
    assert told.index(True) == 11 and sum(told) == 1


def test_a_note_carries_the_list():
    chat = Chat(model=make_model(context_len=200_000))
    for size in (6000, 6000):
        chat.ask(Prompt(prompt="fix it"))
        chat.turns[-1].answer = "word " * size
        if size and not chat.todo:
            listed(chat, PLAN)
        chat.stop()
    chat.used = 20_000
    assert "[>] Read the config" in chat.plan_compaction().record


def test_read_only_access_leaves_it_on():
    assert tools.allowed(Settings(access="Read only"), "todo")
    assert not tools.allowed(Settings(access="Off"), "todo")
    assert tools.describe(Call(id="1", name="todo", arguments='{"op":"done","task":"x"}')) == (
        "To-do",
        "done · x",
    )


def test_both_interfaces_show_it():
    stages = change(change((), **PLAN), op="done", task="Read the config")
    node = checklist(stages, hud=True)
    assert node.kind == "checklist"
    shown = brief(stages).plain
    assert shown.splitlines() == ["To-do 1/4  Look", "  ☑ Read the config", "  ☐ Find the bug"]
    assert "Run the tests" in full(stages).plain
    finished = change(change(stages, op="done", phase="Look"), op="drop", phase="Fix")
    assert brief(finished).plain == "To-do 4/4  all done"
    long = change((), op="init", items=[f"task {i}" for i in range(9)])
    assert brief(long).plain.endswith("… 4 more")


async def test_the_text_interface_keeps_it_over_the_composer(serve: Serve):
    chat = Chat(model=make_model())
    app = App(serve(lambda _: ""), chat, Settings(suggest=False))
    tui = Tui(app, Start.NEW)
    async with tui.run_test() as user:
        chat.ask(Prompt(prompt="fix it"))
        listed(chat, PLAN)
        chat.ask(RESULTS)
        app.view.changed()
        async with asyncio.timeout(5):
            while not tui.query_one("#todo").display:
                await user.pause(0.02)
        assert "Read the config" in str(tui.query_one("#todo").render())
