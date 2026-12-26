from pathlib import Path

import pytest
from test_chat import chat_with_note, prompt, sent

from ferrite import sessions
from ferrite.chat import Chat, Failed, Phase
from ferrite.errors import FerriteError
from ferrite.models import Answer, Effort, Provider
from ferrite.sessions import Session


def overview(chat: Chat) -> tuple[list[str], int, int]:
    """Everything about it that matters, to compare."""
    return sent(chat), chat.used, len(chat.turns)


def load(path: Path, chat: Chat) -> Session:
    loaded = sessions.load(path)
    chat.turns, chat.compactions, chat.used = loaded.turns, loaded.compactions, loaded.used
    return loaded.session


def test_a_chat_comes_back_as_it_was():
    chat = chat_with_note()
    session = Session()
    session.save(chat)
    session.set_name("A name", own=False)
    path = session.path
    assert path is not None
    assert path.stat().st_mode & 0o777 == 0o600
    # Nothing new, nothing written; and a live turn is not saved.
    size = path.stat().st_size
    chat.ask(prompt("live"))
    session.save(chat)
    assert path.stat().st_size == size

    with pytest.raises(FerriteError, match="another ferrite"):
        sessions.load(path)
    chat.receive(Answer("half"))
    chat.stop()
    session.save(chat)
    session.close()

    # As if it had crashed while writing.
    with path.open("ab") as file:
        file.write(b'{"turn":{"tur')

    copy = Chat(model=chat.model)
    again = load(path, copy)
    assert again.name == "A name"
    assert overview(copy) == overview(chat)
    assert copy.turns[0].thought_for == pytest.approx(chat.turns[0].thought_for, abs=1e-8)

    # It goes on in the same file, after the whole lines.
    for each in (chat, copy):
        each.ask(prompt("more"))
        each.receive(Answer("yes"))
        each.stop()
    again.save(copy)
    again.close()
    [summary] = sessions.summaries()
    assert summary.path == path
    assert summary.title == "A name"
    assert summary.text == "a name\nfirst\nsecond\nlive\nmore"
    assert summary.folder == Path.cwd()
    load(path, copy).close()
    assert overview(copy) == overview(chat)

    sessions.delete(path)
    assert not path.exists()


def test_the_users_name_stays():
    session = Session()
    # Before anything is on disk.
    assert session.wants_name(1)
    session.set_name("Model's", own=False)
    assert not session.wants_name(5)
    assert session.wants_name(6)
    assert not session.wants_name(6)
    session.set_name("Mine", own=True)
    assert not session.wants_name(100)
    session.save(chat_with_note())
    session.close()
    assert session.path is not None
    session = sessions.load(session.path).session
    assert session.name == "Mine"
    assert not session.wants_name(100)
    session.close()


def test_chats_from_the_rust_version_open(config: Path):
    """Ferrite used to be written in Rust. These lines are from then."""
    turns = (
        '{"turn":{"turn":{"input":{"prompt":"hi"},"thoughts":"hm","sealed":[{"id":"r"}],'
        '"answer":"","calls":[{"id":"c","name":"bash","arguments":"{}","output":{"text":"x",'
        '"summary":"exit code 1","failed":true,"took":{"secs":1,"nanos":500000000}}}],'
        '"model":["chatgpt","gpt-6-sol"],"phase":"done","thought_for":{"secs":0,"nanos":250000000},'
        '"speed":81.5,"picked":"low"},"used":120}}',
        '{"turn":{"turn":{"input":"results","thoughts":"","sealed":[],"answer":"half","calls":[],'
        '"model":["server","m"],"phase":{"failed":"boom"},"thought_for":null,"speed":null,'
        '"picked":null},"used":130}}',
        '{"turn":{"turn":{"input":"results","thoughts":"","sealed":[],"answer":"a","calls":[],'
        '"model":["server","m"],"phase":"cut_off","thought_for":null,"speed":null,'
        '"picked":null},"used":140}}',
    )
    lines = (
        '{"folder":"/tmp"}',
        turns[0],
        '{"title":"A"}',
        turns[1],
        '{"compaction":{"at":2,"message":"note","until":1,"request":null,"before":130,"after":9}}',
        '{"renamed":"B"}',
        turns[2],
    )
    path = config / "sessions" / "1.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(lines) + "\n")

    loaded = sessions.load(path)
    first, second, third = loaded.turns
    assert first.prompt == "hi"
    assert first.model == (Provider.CHATGPT, "gpt-6-sol")
    assert first.thought_for == 0.25
    assert first.picked == Effort.LOW
    assert first.calls[0].output is not None
    assert first.calls[0].output.took == 1.5
    assert second.phase == Failed(failed="boom")
    assert third.phase == Phase.CUT_OFF
    assert (loaded.used, loaded.compactions[0].after) == (140, 9)
    assert (loaded.session.name, loaded.session.own_name) == ("B", True)
    loaded.session.close()
    # And what is written now looks the same.
    assert first.model_dump(mode="json")["calls"][0]["output"]["took"] == {
        "secs": 1,
        "nanos": 500_000_000,
    }
    assert second.model_dump(mode="json")["phase"] == {"failed": "boom"}
    assert second.model_dump(mode="json")["input"] == "results"


def test_damaged_files_do_not_hide_the_others(config: Path):
    session = Session()
    session.save(chat_with_note())
    session.close()
    folder = config / "sessions"
    (folder / "broken.jsonl").write_bytes(b"\xff\xfe nonsense\n")
    (folder / "empty.jsonl").write_text("")
    assert [summary.title for summary in sessions.summaries()] == ["first"]
    with pytest.raises(FerriteError, match="damaged"):
        sessions.load(folder / "broken.jsonl")
    with pytest.raises(FerriteError, match="is empty"):
        sessions.load(folder / "empty.jsonl")


def test_searching():
    session = Session()
    session.save(chat_with_note())
    session.close()
    chats = sessions.summaries()
    assert sessions.search(chats, "SECOND fir", Path.cwd()) == chats
    assert sessions.search(chats, "second third", None) == []
    assert sessions.search(chats, "", Path("/elsewhere")) == []
