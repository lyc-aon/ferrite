"""Recover text from this chat, without reopening files or rerunning old tools."""

import json
from pathlib import Path

from conftest import STOP, Serve, events, make_model, text
from conftest import call as request_call
from test_handoff import add, call, read, result

from ferrite import sessions, tools
from ferrite.agent import Agent
from ferrite.chat import RESULTS, Chat, Prompt
from ferrite.jobs import Jobs
from ferrite.models import Call, Json, Output
from ferrite.preferences import Settings
from ferrite.python import Python


async def lookup(chat: Chat, path: str, **kwargs: int) -> Output:
    args = json.dumps({"path": path, **kwargs})
    calls = [Call(id="lookup", name="read", arguments=args)]
    batch = tools.run(
        calls,
        make_model(),
        Jobs(),
        Python(),
        lambda i, s: None,
        settings=chat.settings,
        history=chat.turns[: chat.compactions[-1].until],
    )
    [output] = [out async for _, out in batch]
    return output


async def test_agent_recovers_original_version_after_rolling_handoff_and_resume(
    serve: Serve, tmp_path: Path
):
    path = tmp_path / "snap.py"
    path.write_text("current rate")
    chat = Chat(model=make_model())
    add(chat, Prompt(prompt="Compare exports"), read(str(path), "1: old rate\n"))
    add(chat, RESULTS, read(str(path), "1: next rate\n"))
    chat.compacted("One export", 1)
    add(chat, RESULTS, read("recent.py", "not compacted"))
    chat.compacted("Two exports", 2)
    session = sessions.Session()
    session.save(chat)
    session.close()
    assert session.path
    saved = sessions.load(session.path)
    saved.session.close()
    resumed = Chat(model=make_model(), turns=saved.turns, compactions=saved.compactions)
    resumed.settings.access = "Read only"
    requests: list[Json] = []

    def reply(body: Json) -> str:
        requests.append(body)
        if len(requests) == 1:
            assert "history://" in str(body) and "old rate" not in str(body)
            return events(*request_call("a", "read", {"path": "history://"}), STOP)
        output = body["messages"][-1]["content"][0]["content"]
        if len(requests) == 2:
            assert output.index("history://2/1") < output.index("history://1/1")
            assert "recent.py" not in output and "old rate" not in output
            return events(*request_call("b", "read", {"path": "history://1/1"}), STOP)
        assert "Historical" in output and output.endswith("1: old rate\n")
        assert "current rate" not in output and "next rate" not in output
        return events(text("Recovered"), STOP)

    agent = Agent(serve(reply), resumed)
    await agent.run(Prompt(prompt="What was the original rate?"))
    assert resumed.turns[-1].answer == "Recovered" and len(requests) == 3
    assert path.read_text() == "current rate"


async def test_history_respects_access_and_does_not_recurse():
    chat = Chat(model=make_model(), settings=Settings(web=False, access="Read only"))
    add(
        chat,
        Prompt(prompt="go"),
        call("bash", {"command": "echo secret"}, result("secret", failed=True)),
        call("read", {"path": "https://example.org"}, result("remote")),
        call("ext_demo__query", {"key": "secret"}, result("external")),
        call("read", {"path": "history://1/1"}, result("recursive")),
        read("safe.py", "first\nsecond\nthird\n"),
    )
    chat.compacted("summary", 1)
    index = await lookup(chat, "history://")
    assert index.text.splitlines() == ['1: history://1/5 read "safe.py"']
    for path in ("1/1", "1/2", "1/3", "1/4", "1/0", "2/1", "../1", "1/-1"):
        assert (await lookup(chat, "history://" + path)).failed
    part = await lookup(chat, "history://1/5", offset=2, limit=1)
    assert "second" in part.text and "third" not in part.text and "offset 3" in part.text
    assert not part.full_read and not part.files
    chat.settings.access = "Full"
    assert "secret" in (await lookup(chat, "history://1/1")).text
    assert (await lookup(chat, "history://1/2")).failed
    assert "external" in (await lookup(chat, "history://1/3")).text
    chat.settings.access = "Off"
    assert (await lookup(chat, "history://")).failed
    assert (await lookup(chat, "history://1/5")).failed


async def test_large_saved_result_is_paged_and_never_reclassified_as_a_file():
    chat = Chat(model=make_model())
    add(chat, Prompt(prompt="go"), read("old.py", "original row\n" * 4000))
    chat.compacted("summary", 1)
    part = await lookup(chat, "history://1/1")
    assert not part.full_read and "go on with offset" in part.text
    assert len(part.text.encode()) < 25_000
    assert (await lookup(chat, "history://1/1", offset=4000)).text.endswith("4000: original row\n")
