import pytest
from conftest import make_model

from ferrite.chat import RESULTS, Chat, Prompt, parse_rating
from ferrite.errors import FerriteError
from ferrite.models import (
    Answer,
    AssistantText,
    Call,
    CallMade,
    Done,
    Effort,
    Output,
    Reasoning,
    Thinking,
    ToolResult,
    ToolUse,
    UserText,
    Verbatim,
)


def prompt(text: str) -> Prompt:
    return Prompt(prompt=text)


def output(text: str) -> Output:
    return Output(text=text, summary="", failed=False, took=0)


def sent(chat: Chat) -> list[str]:
    """What the model sees, with a mark for whose it is."""
    shown: list[str] = []
    for item in chat.items():
        match item:
            case UserText(text):
                shown.append(f"> {text}")
            case AssistantText(text):
                shown.append(f"< {text}")
            case Reasoning(text):
                shown.append(f"({text})")
            case ToolUse(call):
                shown.append(f"call {call.id}")
            case ToolResult(call):
                shown.append(f"{call.id}: {call.result}")
            case Verbatim(text=text):
                shown.append(f"< {text}")
    return shown


def test_what_the_view_can_do_joins_the_instructions():
    chat = Chat(model=make_model())
    plain = chat.instructions
    chat.display = "It can draw."
    assert chat.instructions == f"{plain}\n\nIt can draw."
    # Not if the user wrote their own.
    chat.system = "Be brief."
    assert chat.instructions == "Be brief."


def chat_with_note() -> Chat:
    """A chat with tool use, a compaction and a turn after it."""
    chat = Chat(model=make_model())
    done = Done(500, 50, reasoning_tokens=20)
    chat.ask(prompt("first"))
    chat.receive(Thinking("hm"))
    chat.receive(CallMade(Call(id="a", name="read", arguments="{}")))
    chat.receive(done)
    chat.called(0, Output(text="A", summary="1 line", failed=False, took=0.003))
    chat.ask(RESULTS)
    chat.receive(Answer("one"))
    chat.receive(done)
    chat.compacted("the note", 1)
    chat.ask(prompt("second"))
    chat.receive(Answer("two"))
    chat.receive(done)
    return chat


def test_unusable_turns_are_not_sent_back():
    chat = Chat(model=make_model(context_len=None))
    chat.ask(prompt("fails"))
    chat.receive(Answer("partial"))
    chat.fail("connection lost")

    chat.ask(prompt("stopped before answering"))
    chat.stop()

    chat.ask(prompt("stopped midway"))
    chat.receive(Answer("one two"))
    chat.stop()

    chat.ask(prompt("now"))
    assert sent(chat) == ["> stopped midway", "< one two", "> now"]


def test_a_note_replaces_the_older_turns():
    chat = Chat(model=make_model())

    def turn(name: str, used: int) -> None:
        chat.ask(prompt(f"{name}?"))
        chat.receive(Answer(name * 2_000))
        chat.receive(Done(used - 100, 500, reasoning_tokens=400))

    turn("first", 1_500)
    turn("second", 3_500)
    turn("third", 5_000)
    assert chat.used == 5_000
    assert not chat.is_full(RESULTS)
    turn("4", 27_000)
    assert chat.is_full(RESULTS)

    plan = chat.plan_compaction()
    assert plan.handoff is not None
    # The last two fit in a fifth of the context.
    assert plan.until == 2
    assert "second?" in plan.text
    assert "third?" not in plan.text
    chat.compacted("the note", plan.until)
    assert not chat.is_full(RESULTS)
    assert chat.compactions[0].note == "the note"
    items = sent(chat)
    assert items[0].endswith("the note")
    assert items[2] == "> third?"
    assert len(items) == 6

    # The next one builds on it, and never covers a live turn.
    turn("fifth" * 4, 32_000)
    chat.ask(prompt("live"))
    plan = chat.plan_compaction()
    assert plan.handoff is None, "it would not fit"
    assert plan.earlier == "the note"
    assert "second?" not in plan.text
    assert "live" not in plan.text
    assert plan.until == 5
    assert chat.take_back() == prompt("live")


def test_a_task_goes_on_through_tools_and_compaction():
    chat = Chat(model=make_model())

    def read(id: str, used: int, result: str) -> None:
        chat.receive(Thinking(f"why {id}"))
        chat.receive(CallMade(Call(id=id, name="read", arguments="{}")))
        assert not chat.pending_calls, "the reply is not complete"
        chat.receive(Done(used, 0))
        assert len(chat.pending_calls) == 1
        chat.called(0, output(result))
        assert chat.live is None

    chat.ask(prompt("task"))
    read("a", 100, "A")
    chat.ask(RESULTS)
    # Reasoning goes back while the task lasts, and only then.
    assert sent(chat) == ["> task", "(why a)", "call a", "a: A"]
    chat.receive(Answer("half"))
    read("b", 20_000, "B" * 21_000)
    assert chat.used == 27_000
    assert chat.is_full(RESULTS)

    # What was just read stays, and so does the request.
    chat.turns[0].calls[0].output = output("A" * 9_000)
    plan = chat.plan_compaction()
    assert plan.until == 1
    assert plan.handoff is not None
    assert "task" in plan.text
    assert "AAA" in plan.text
    chat.compacted("the note", plan.until)
    chat.ask(RESULTS)
    items = sent(chat)
    assert items[0].endswith("the note")
    assert items[2].startswith("> ")
    assert items[2].endswith("\n\ntask")
    assert items[3:6] == ["(why b)", "< half", "call b"]
    assert len(items) == 7

    chat.receive(Answer("answer"))
    chat.receive(Done(9_000, 0))
    chat.ask(prompt("next"))
    assert "(why b)" not in sent(chat)

    # Every call gets an answer, even if stopped.
    chat.receive(CallMade(Call(id="c", name="read", arguments="{}")))
    chat.receive(Done(9_000, 0))
    chat.pending_calls[0].live = "so far"
    chat.stop()
    chat.ask(prompt("again"))
    assert sent(chat)[-2] == "c: so far\n[the user stopped this]"


def test_digests_skip_the_middle():
    chat = chat_with_note()
    assert chat.digest() == "User: first\nAssistant: one\n\nUser: second\nAssistant: two\n\n"
    for number in range(3, 11):
        chat.ask(prompt(f"p{number} {'x' * 500}"))
        chat.receive(Answer("a"))
        chat.stop()
    digest = chat.digest()
    assert "second" in digest
    assert "[…]\n\nUser: p5" in digest
    assert "p3" not in digest
    assert "p4" not in digest
    assert "p10" in digest
    assert len(digest) < 4_000


def test_levels_follow_the_model():
    gpt = make_model("M", efforts=(Effort.LOW, Effort.MEDIUM, Effort.MAX))
    chat = Chat(model=gpt)
    cycle: list[str] = []
    for _ in range(5):
        chat.cycle_effort()
        cycle.append(chat.effort)
    # High, the default, runs as max here.
    assert cycle == ["auto", "low", "medium", "max", "auto"]
    with pytest.raises(FerriteError, match=r"M has auto, low, medium, max$"):
        chat.set_effort("off")

    # The choice comes back with a model that has it.
    chat.set_effort("medium")
    chat.model = make_model(efforts=(Effort.OFF, Effort.HIGH))
    assert chat.effort == Effort.HIGH
    chat.model = gpt
    assert chat.effort == Effort.MEDIUM


def test_missing_efforts_run_as_the_next_stronger_one():
    qwen = make_model(efforts=(Effort.OFF, Effort.LOW, Effort.HIGH, Effort.MAX))
    assert [effort.on(qwen) for effort in (Effort.OFF, Effort.MEDIUM, Effort.XHIGH)] == [
        Effort.OFF,
        Effort.HIGH,
        Effort.MAX,
    ]
    gpt = make_model(efforts=(Effort.LOW, Effort.MEDIUM, Effort.HIGH, Effort.XHIGH))
    assert [effort.on(gpt) for effort in (Effort.OFF, Effort.MEDIUM, Effort.MAX)] == [
        Effort.LOW,
        Effort.MEDIUM,
        Effort.XHIGH,
    ]


@pytest.mark.parametrize(
    ("reply", "effort"),
    [
        ("low", Effort.LOW),
        (" **Max**.", Effort.MAX),
        ("High, because", Effort.HIGH),
        ("", Effort.HIGH),
        ("maximum", Effort.HIGH),
    ],
)
def test_ratings_survive_chatty_models(reply: str, effort: Effort):
    assert parse_rating(reply) == effort
