"""Summarization may omit recoverable noise, but it must not edit the transcript."""

import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from conftest import STOP, Serve, events, make_model, text
from test_edits import use

from ferrite import compact, handoff, sessions
from ferrite.app import App, Start
from ferrite.backends import KEYED
from ferrite.chat import RESULTS, Chat, Input, Prompt
from ferrite.models import Answer, Call, CallMade, Done, Json, Output, Provider, ToolResult
from ferrite.preferences import Settings


def result(body: str, **kwargs: object) -> Output:
    output = Output(text=body, summary="", failed=False, took=0)
    return output.model_copy(update=kwargs)


def call(name: str, args: Json, output: Output) -> Call:
    return Call(id=name, name=name, arguments=json.dumps(args), output=output)


def add(chat: Chat, prompt: Input, *calls: Call) -> None:
    chat.ask(prompt)
    for i, c in enumerate(calls):
        pending = c.model_copy(update={"id": f"{len(chat.turns)}-{i}", "output": None})
        chat.receive(CallMade(pending))
    chat.receive(Done(3000, 50))
    for i, c in enumerate(calls):
        assert c.output
        chat.called(i, c.output)


def read(path: str, body: str) -> Call:
    return call("read", {"path": path}, result(body, full_read=path))


@pytest.mark.parametrize("provider", list(Provider))
async def test_summary_has_its_own_role_and_sees_old_results_in_full(
    provider: Provider, tmp_path: Path
):
    chat = Chat(
        model=make_model("claude-opus-5-6", provider=provider, context_len=8192),
        system="Do not disclose credentials.",
    )
    path = tmp_path / "a.py"
    source = [f"line_{i} = {i}" for i in range(400)]
    source[200] = "def lookupOrder(): ..."
    source[240] = "RETRY_BUDGET = 41"
    source[280] = "def verify(): ..."
    path.write_text("\n".join(source))
    output = await use("read", path=str(path))
    path.unlink()  # Compaction uses only the snapshot, never a fresh read.
    a = call("read", {"path": str(path)}, output)
    b = read("b.py", output.text.replace("= 41", "= 45").replace("lookupOrder", "other"))
    add(chat, Prompt(prompt="Check lookupOrder, `verify` and RETRY_BUDGET."), a, b)
    add(chat, RESULTS, read("newest.py", "new result\n" * 400))
    before = chat.items()
    plan = chat.plan_compaction()
    assert plan.until == 1 and plan.handoff
    body = plan.handoff
    data = json.dumps(body)
    assert "Do not disclose credentials" in data and "internal housekeeping" in data
    assert "Stop here" not in data
    history = body["input" if provider == Provider.CHATGPT else "messages"]
    if provider == Provider.ANTHROPIC:
        directive = history[-1]
        assert directive["role"] == "system" and "Write the handoff note" in str(directive)
        assert body["tool_choice"] == {"type": "auto"}
        assert [block["tool"]["name"] for block in directive["content"][:-1]] == [
            tool["name"] for tool in body["tools"]
        ]
        history = history[:-1]
    else:
        assert "cache_control" not in data
        # The services in KEYED would lose what is cached.
        keyed = provider in [client.service.provider for client in KEYED]
        wanted = (None, {"type": "auto"}) if keyed else ("none", {"type": "none"})
        assert body.get("tool_choice") in wanted
    if provider == Provider.CHATGPT:
        assert history[-1]["role"] == "developer"
        assert "Write the handoff note" in history[-1]["content"]
        history = history[:-1]
    if provider == Provider.DEEPSEEK:
        assert "Do not call tools" in history[-1]["content"].pop()["text"]
    elif "stream_options" in body:
        assert "Do not call tools" in history[-1]["content"]
        history = history[:-1]
    last = history[-1]["content"]
    assert (last if isinstance(last, str) else last[-1]["text"]) == compact.END_OF_HISTORY
    assert "Write the handoff note" in data and "Write the handoff note" not in str(history)
    assert "new result" not in data
    assert all(json.dumps(c.result)[1:-1] in data for c in chat.turns[0].calls)
    assert f"lookupOrder in {path}" in plan.record and "lookupOrder in b.py" not in plan.record
    if provider == Provider.CHATGPT:
        assert body["tools"] and "instructions" not in body
        assert [v["call_id"] for v in body["input"] if "output" in v] == ["1-0", "1-1"]
    assert chat.items() == before
    assert chat.turns[0].calls[0].result == output.text
    chat.compacted("summary", plan.until)
    assert any(isinstance(x, ToolResult) and x.text == "new result\n" * 400 for x in chat.items())


@pytest.mark.parametrize("provider", list(Provider))
def test_a_large_history_reaches_the_summarizer_whole(provider: Provider):
    chat = Chat(model=make_model(provider=provider, context_len=1_000_000))
    files = [
        read(f"part{i}.py", f"# start {i}\n" + "x = 1  # generated\n" * 14_000 + f"# end {i}\n")
        for i in range(8)
    ]
    for i, file in enumerate(files):
        add(chat, RESULTS if i else Prompt(prompt="Trace pricing"), file)
    add(chat, RESULTS, read("newest.py", "new\n" * 20_000))
    chat.used = 800_000
    plan = chat.plan_compaction()
    assert plan.until == len(files) and plan.handoff
    data = json.dumps(plan.handoff)
    # Far more than 64k tokens, and nothing picked out of it beforehand.
    assert len(data) > 2_000_000
    assert all(json.dumps(file.result)[1:-1] in data for file in files)


def test_a_history_that_cannot_fit_is_left_to_the_pieces():
    chat = Chat(model=make_model(context_len=100_000))
    add(chat, Prompt(prompt="Trace pricing"), read("a.py", "x = 1\n" * 60_000))
    add(chat, RESULTS, read("b.py", "y = 2\n" * 100))
    chat.used = 99_000
    plan = chat.plan_compaction()
    assert plan.handoff is None and "x = 1\n" * 60_000 in plan.text


def test_fold_only_recognized_passing_lines_and_keep_middle_diagnostics():
    passing = "test_order (tests.Orders.test_order) ... ok\n" * 100
    pytest_lines = "tests/orders.py::test_total PASSED  [ 50%]\n" * 100
    warning = "WARNING: late invoice W-282\n"
    log = passing + warning + passing + "Ran 200 tests\nOK\n"
    for raw in (log, pytest_lines + warning + "100 passed in 0.2s\n"):
        shell = call("bash", {"command": "test"}, result(raw))
        [item] = handoff.fold_passing([ToolResult(shell)])
        assert isinstance(item, ToolResult) and "100 passing tests omitted" in item.text
        assert warning in item.text and item.text.endswith(raw.splitlines()[-1] + "\n")
        assert shell.result == raw
        evidence = handoff.record([], [shell], 1000)
        assert ("Ran 200 tests" if raw == log else "100 passed") in evidence
    for c in (
        call("bash", {}, result(log, failed=True)),
        call("bash", {}, result(log + "\nMeanwhile:\nbuild complete")),
        call("python", {}, result(log)),
        call("ext_svc__tests", {}, result(log)),
        call("read", {}, result(log)),  # partial read or web page
        read("notes.txt", log),
        call("write", {}, result(log)),
    ):
        assert handoff.fold_passing([ToolResult(c)]) == [ToolResult(c)]


def test_bounded_record_of_observed_results_and_python_resets():
    calls = [
        read("orders.py", "..."),
        call("edit", {"path": "broken.py"}, result("no match", failed=True)),
        call("write", {"path": "fixed.py"}, result("written")),
        call("bash", {"command": "test"}, result("AssertionError: E-191", failed=True)),
        call("bash", {"command": "test -q"}, result("passed")),
        call("bash", {"command": "build", "background": True}, result("started")),
        call("python", {"code": "old = 23"}, result("")),
        call("python", {"code": "new = probe()", "fresh": True}, result("")),
        call("python", {"code": "bad = fail()"}, result("error", failed=True)),
        call("python", {"code": "not valid :"}, result("")),
        Call(id="oops", name="bash", arguments="{", output=result("", failed=True)),
    ]
    evidence = handoff.record(["FRT-208, no commit", "do not " * 1000], calls, 2000)
    assert "FRT-208" in evidence and "do not do" not in evidence
    for word in ("orders.py", "fixed.py", "failed: test", "ok: test -q", "E-191", "new"):
        assert word in evidence
    assert "background: build" in evidence
    assert not any(word in evidence for word in ("broken.py", "old", "bad"))
    for budget in (0, 80, 250, 500):
        record = handoff.record(["訂單" * 100], calls, budget)
        assert len(record.encode()) <= budget


async def test_rolling_summary_preserves_scope_and_history_across_resume(serve: Serve):
    chat = Chat(model=make_model())
    change = call("edit", {"path": "abc.py"}, result("Changed abc.py"))
    add(chat, Prompt(prompt="FRT-904. No network. Check quantity."), change)
    add(chat, RESULTS, read("a.py", "details\n" * 500))
    add(chat, RESULTS, read("b.py", "details\n" * 500))
    answers: list[Json] = []

    def reply(body: Json) -> str:
        answers.append(body)
        return events(text("## Task\nReview validators"), STOP)

    backend = serve(reply)
    plan = chat.plan_compaction()
    chat.compacted(await plan.write_note(backend), plan.until)
    chat.ask(RESULTS)
    chat.receive(Answer("Quantity reviewed."))
    chat.receive(Done(1000, 20))
    add(chat, Prompt(prompt="Correction: price only. No tests."), read("c.py", "c\n" * 2000))
    add(chat, Prompt(prompt="Check related modules too."), read("d.py", "d\n" * 2000))
    add(chat, Prompt(prompt="Wait before reporting.", steering=True), read("e.py", "e\n" * 2000))
    add(chat, RESULTS, read("f.py", "f\n" * 2000))
    plan = chat.plan_compaction()
    chat.compacted(await plan.write_note(backend), plan.until)
    assert len(answers) == 2 and "abc.py" in str(answers[-1])
    saved = sessions.Session()
    saved.save(chat)
    saved.close()
    assert saved.path
    loaded = sessions.load(saved.path)
    loaded.session.close()
    last = loaded.compactions[-1]
    assert last.note.count("## Recorded history") == 1
    assert "abc.py" in last.note and "No network" in last.note
    assert last.request and "price only" in last.request and "quantity" not in last.request
    assert last.request.endswith("Check related modules too.\n\nWait before reporting.")
    assert "details" in loaded.turns[1].calls[0].result


async def test_piecewise_instructions_and_record_are_applied_once(serve: Serve):
    chat = Chat(model=make_model())
    add(chat, Prompt(prompt="No commits"), read("a.py", "lines\n" * 16000))
    add(chat, RESULTS, read("b.py", "last\n" * 1000))
    asked: list[Json] = []

    def respond(body: Json) -> str:
        asked.append(body)
        return events(text("note"), STOP)

    plan = chat.plan_compaction(too_long=True)
    assert not plan.handoff and plan.record
    note = await plan.write_note(serve(respond))
    assert len(asked) > 1 and all(body["system"] == compact.SYSTEM for body in asked)
    assert note.count("## Recorded history") == 1 and "a.py" in note and "b.py" not in note


async def test_the_user_can_say_what_to_keep(serve: Serve):
    wish = "every port number"
    chat = Chat(model=make_model())
    add(chat, Prompt(prompt="Go"), read("a.py", "lines\n" * 16000))
    add(chat, RESULTS, read("b.py", "last\n" * 1000))
    asked: list[str] = []

    def respond(body: Json) -> str:
        asked.append(json.dumps(body))
        return events(text("note"), STOP)

    # In every piece, as each one replaces the note before it.
    await chat.plan_compaction(too_long=True, focus=wish).write_note(serve(respond))
    assert len(asked) > 1 and all(wish in body for body in asked)

    app = App(serve(respond), chat, Settings(suggest=False))
    asked.clear()
    chat.used = 30_000
    app.start(Mock(draft=""), Start.NEW)
    app.submit(f"/compact keep {wish}")
    async with asyncio.timeout(5):
        while not chat.compactions:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
    assert f"keep {wish}" in asked[0] and wish not in str(chat.turns)
    app.close()


@pytest.mark.parametrize("provider", list(Provider))
def test_what_to_keep_reaches_every_provider(provider: Provider):
    chat = Chat(model=make_model(provider=provider, context_len=100_000))
    add(chat, Prompt(prompt="Go"), read("a.py", "lines\n" * 3000))
    add(chat, RESULTS, read("b.py", "last\n" * 1000))
    plan = chat.plan_compaction(focus="every port number")
    assert "every port number" in json.dumps(plan.handoff)
    assert "<focus>" not in json.dumps(chat.plan_compaction().handoff)
