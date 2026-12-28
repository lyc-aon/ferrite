from collections.abc import Callable

import pytest
from conftest import STOP, TOO_LONG, Serve, events, make_model, text

from ferrite.compact import Plan
from ferrite.errors import FerriteError
from ferrite.models import Json


def plan(text: str) -> Plan:
    return Plan(
        model=make_model(context_len=None),
        until=1,
        handoff={"messages": [{"role": "user", "content": [{"text": "handoff"}]}]},
        earlier="earlier note",
        text=text,
        size=len(text),
    )


def answering(asked: list[str], answer: Callable[[str], str | None]) -> Callable[[Json], str]:
    """Replies to the last message of a request; `None` says it is too long."""

    def reply(body: Json) -> str:
        prompt = body["messages"][-1]["content"][0]["text"]
        asked.append(prompt)
        if (note := answer(prompt)) is None:
            return events({"type": "error", "error": {"message": TOO_LONG}})
        return events(text(note), STOP)

    return reply


async def test_too_long_a_chat_is_summarized_in_pieces(serve: Serve):
    def answer(prompt: str) -> str | None:
        if prompt == "handoff" or len(prompt) > 20_000:
            return None
        return prompt.split("<note>\n")[1].split("\n")[0] + "+"

    chat = "a line with an é in it\n" * 1_500
    asked: list[str] = []
    note = await plan(chat).write_note(serve(answering(asked, answer)))
    pieces = [
        prompt.split("<conversation>\n")[1].split("\n</conversation>")[0]
        for prompt in asked
        if len(prompt) <= 20_000 and prompt != "handoff"
    ]
    # Nothing is lost or read twice, and each note builds on the last.
    assert "".join(pieces) == chat
    assert len(pieces) > 1
    assert note == "earlier note" + "+" * len(pieces)


async def test_useless_notes_are_refused(serve: Serve):
    asked: list[str] = []
    backends = serve(answering(asked, lambda _: "a much longer note than that"))
    with pytest.raises(FerriteError, match="no shorter"):
        await plan("short").write_note(backends)
    assert len(asked) == 2
    with pytest.raises(FerriteError, match="no summary"):
        await plan("short").write_note(serve(answering([], lambda _: "  ")))
