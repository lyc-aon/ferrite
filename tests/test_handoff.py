"""Summarization may omit recoverable noise, but it must not edit the transcript."""

import json
from pathlib import Path

import pytest
from conftest import STOP, Serve, events, make_model, text
from test_edits import use

from ferrite import compact, handoff, sessions
from ferrite.chat import RESULTS, Chat, Input, Prompt
from ferrite.models import Answer, Call, CallMade, Done, Json, Output, Provider, ToolResult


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
async def test_summary_has_its_own_role_and_only_excerpts_old_results(
    provider: Provider, tmp_path: Path
):
    # Force the two old files over the source budget, even after cutting the newest turn.
    chat = Chat(
        model=make_model(provider=provider, context_len=8192), system="Do not disclose credentials."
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
    last = history[-1]["content"]
    assert (last if provider == Provider.CHATGPT else last[-1]["text"]) == compact.END_OF_HISTORY
    assert "Write the handoff note" in data and "Write the handoff note" not in str(history)
    assert "new result" not in data and "line_101" not in data
    assert "line_0" in data and "line_399" in data
    assert "lookupOrder" in data and "def verify" in data
    assert f"'{path}':241: RETRY_BUDGET = 41" in data
    assert "'b.py':241: RETRY_BUDGET = 45" in data
    assert f"lookupOrder in {path}" in plan.record and "lookupOrder in b.py" not in plan.record
    if provider == Provider.CHATGPT:
        assert body["tools"] == [] and body["tool_choice"] == "none"
        assert [v["call_id"] for v in body["input"] if "output" in v] == ["1-0", "1-1"]
    else:
        assert body["tool_choice"]["type"] == "none"
    assert chat.items() == before
    assert chat.turns[0].calls[0].result == output.text
    chat.compacted("summary", plan.until)
    assert any(isinstance(x, ToolResult) and x.text == "new result\n" * 400 for x in chat.items())


def test_moderate_investigation_reaches_summarizer_in_full():
    chat = Chat(model=make_model(context_len=272_000))
    source = "# generated\n" * 800
    earlier = source + "return quote(units + 2)\n" + source
    add(chat, Prompt(prompt="Trace pricing"), read("billing.py", earlier))
    add(chat, RESULTS, read("other.py", source * 3))
    plan = chat.plan_compaction()
    assert plan.handoff and "return quote(units + 2)" in str(plan.handoff)
    assert "Source excerpt" not in str(plan.handoff)
    assert "verbatim" in str(plan.handoff)


def test_pressure_preserves_structure_and_natural_language_matches():
    padding = "# generated\n" * 300
    code = (
        padding
        + "from prices import quote\nMAX_UNITS = 77\n"
        + "def checkQuantity(units):\n    return quote(units + 2)\n"
        + padding
        + "def unrelated():\n    pass\n"
        + padding
    )
    original = ToolResult(read("validators.py", code))
    [part] = handoff.excerpts([original], ["Review quantity bounds"], excess=len(code))
    assert isinstance(part, ToolResult) and len(part.text) < 512
    assert "def checkQuantity(units):\n    return quote(units + 2)" in part.text
    assert "from prices import quote" in part.text and "MAX_UNITS = 77" in part.text
    assert "def unrelated" in part.text and original.text == code


def test_trim_less_relevant_reads_first_and_stop_at_budget():
    body = "# boilerplate\n" * 400
    target = ToolResult(read("a.py", body + "def check_quantity(): pass\n" + body))
    noise = ToolResult(read("b.py", body * 2))
    for context in ("Review quantity bounds", "Investigate a.py"):
        first, last = handoff.excerpts([target, noise], [context], excess=6000)
        assert first is target and isinstance(last, ToolResult) and last.reference
    # Even without a keyword, the read before a failure outweighs a later routine read.
    failure = ToolResult(call("bash", {}, result("Oops", failed=True)))
    first, middle, last = handoff.excerpts([target, failure, noise], [], excess=6000)
    assert first is target and middle is failure and last != noise


def test_pending_prompt_can_prioritize_a_file_without_becoming_history():
    chat = Chat(model=make_model(context_len=16_384))
    code = "# boilerplate\n" * 800
    first = read("a.py", code + "unrelated_a = 1\n" + code[:400])
    other = read("b.py", code + "unrelated_b = 2\n" + code[:400])
    add(chat, Prompt(prompt="Review"), first, other)
    add(chat, RESULTS, read("tail.py", code))
    plan = chat.plan_compaction(pending=Prompt(prompt="Revisit a.py now"))
    data = str(plan.handoff)
    assert "unrelated_a" in data and "unrelated_b" not in data
    assert "Revisit" not in data + plan.text + plan.record


def test_fold_only_recognized_passing_lines_and_keep_middle_diagnostics():
    passing = "test_order (tests.Orders.test_order) ... ok\n" * 100
    pytest_lines = "tests/orders.py::test_total PASSED  [ 50%]\n" * 100
    warning = "WARNING: late invoice W-282\n"
    log = passing + warning + passing + "Ran 200 tests\nOK\n"
    for raw in (log, pytest_lines + warning + "100 passed in 0.2s\n"):
        shell = call("bash", {"command": "test"}, result(raw))
        [item] = handoff.excerpts([ToolResult(shell)], [])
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
        assert handoff.excerpts([ToolResult(c)], []) == [ToolResult(c)]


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
