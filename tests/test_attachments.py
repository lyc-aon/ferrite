import base64
import io
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from urllib.parse import quote

import pytest
from conftest import STOP, Serve, call, events, make_model, text, usage
from PIL import Image
from test_tui import running, until, write
from textual import events as tui_events

from ferrite import clipboard, sessions
from ferrite.attachments import dropped, paths, prepare
from ferrite.backends import anthropic, responses
from ferrite.chat import Chat, Prompt
from ferrite.errors import FerriteError
from ferrite.models import Answer, Done, Effort, Json, Request, UserText
from ferrite.tui.attachments import Tile, preview
from ferrite.tui.composer import Composer


def test_mixed_files_survive_resume_without_reading_replacements(tmp_path: Path):
    image = tmp_path / "two words.png"
    Image.new("RGB", (32, 16), "teal").save(image)
    document = tmp_path / "invoice.pdf"
    Image.new("RGB", (64, 64), "blue").save(document)
    notes = tmp_path / "notes"
    notes.write_text("April total")
    binary = tmp_path / "unknown.bin"
    binary.write_bytes(b"\x00\xff\x00")
    files = prepare(paths(f'"{image}" {document} {notes} {binary}'))
    chat = Chat(model=make_model())
    ask = chat.ask(Prompt(prompt="compare", attachments=files))
    blocks = ask.body["messages"][0]["content"]
    assert blocks[1]["type"] == "image"
    assert any("April total" in block.get("text", "") for block in blocks)
    assert "path only" in blocks[-2]["text"] and binary.name in blocks[-2]["text"]
    assert blocks[-1]["text"] == "compare"
    if shutil.which("pdftoppm"):
        assert files[1].images and "▀" in preview(files[1]).plain
    chat.receive(Answer("ok"))
    chat.receive(Done(200, 1))
    session = sessions.Session()
    session.save(chat)
    session.close()
    assert session.path is not None
    original = document.read_bytes()
    document.unlink()
    image.unlink()
    notes.write_text("not to be sent")
    loaded = sessions.load(session.path)
    loaded.session.close()
    chat.turns = loaded.turns
    assert sessions.search(sessions.summaries(), "two words.png", None)
    aside = chat.aside("next?")
    assert aside and "April total" not in str(aside[1]) and files[0].images[0] not in str(aside[1])
    items = chat.items()
    assert anthropic.messages(items)[0]["content"] == blocks
    hosted = anthropic.messages(items, subscription=True)[0]["content"]
    assert hosted[3]["type"] == "document"
    assert base64.b64decode(hosted[3]["source"]["data"]) == original
    request = Request("m", items, Effort.OFF, 100)
    parts = responses.body(request)["input"][0]["content"]
    assert parts[1]["image_url"].startswith("data:image/jpeg;base64,")
    assert parts[3]["filename"] == document.name
    assert base64.b64decode(parts[3]["file_data"].split(",")[1]) == original
    assert parts[-1] == {"type": "input_text", "text": "compare"}


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs FFmpeg")
def test_sound_and_video_send_waveform_and_sampled_frames(tmp_path: Path):
    audio = tmp_path / "sound.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 1, 8000, 0, "NONE", "none"))
        stream.writeframes(bytes(range(256)) * 32)
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=64x32:d=2",
            "-c:v",
            "mpeg4",
            str(clip),
        ],
        check=True,
    )
    files = prepare([str(audio), str(clip)])
    assert "waveform" in files[0].detail
    assert len(set(files[1].images)) == 3
    for file in files:
        assert "▀" in preview(file).plain
    content = anthropic.messages([UserText("", files)])[0]["content"]
    assert [b["type"] for b in content] == ["text", "image", "text", "image", "image", "image"]
    with Image.open(io.BytesIO(base64.b64decode(content[1]["source"]["data"]))) as wave_image:
        assert wave_image.size == (900, 180)


def test_deduplicate_and_reject_bad_batches(tmp_path: Path):
    names = [str(tmp_path / str(i)) for i in range(9)]
    for name in names:
        Path(name).write_text("a" * 50000)
    files = prepare(names[:8])
    assert len(prepare(names[:1], files)) == 8
    assert len(files[0].text) == 32768 and "excerpt" in files[0].detail
    with pytest.raises(FerriteError, match="at most"):
        prepare(names)
    with pytest.raises(FerriteError, match="regular file"):
        prepare([str(tmp_path)])
    with pytest.raises(FerriteError):
        paths('"unfinished')


async def test_attach_remove_and_send_without_a_caption(serve: Serve, tmp_path: Path):
    seen: list[Json] = []

    def reply(body: Json) -> str:
        seen.append(body)
        return events(*usage(100, 5), text("got it"), STOP)

    image = tmp_path / "frame one.png"
    Image.new("RGB", (64, 32), "blue").save(image)
    async with running(serve(reply)) as (user, app, tui):
        composer = tui.query_one(Composer)
        composer.insert("my draft")
        await user.press("ctrl+t", "escape")
        assert composer.text == "my draft"
        await user.click("#attach")
        composer.insert(f'"{image}"')
        await user.press("enter")
        await until(user, lambda: bool(tui.query(Tile)))
        assert composer.text == "my draft" and not seen
        await user.click(Tile)
        await until(user, lambda: not app.attachments)
        composer.clear()
        await write(user, tui, f'/attach "{image}"')
        await until(user, lambda: not app.preparing)
        await write(user, tui, "/attach missing-file")
        await until(user, lambda: not app.preparing)
        assert app.notice and "Cannot attach" in app.notice and app.attachments
        await user.press("enter")
        await until(user, lambda: bool(tui.query(".prompt")))
        assert not app.attachments and seen[0]["messages"][0]["content"][-1]["type"] == "image"
        assert "▀" in str(tui.query_one(".prompt").render())
        await write(user, tui, f'/attach "{image}"')
        await until(user, lambda: bool(app.attachments))
        await write(user, tui, "/new")
        assert not app.attachments


async def test_recover_separate_drafts_and_files_on_stop(serve: Serve, tmp_path: Path):
    slow = {"command": "sleep 30"}
    backends = serve(lambda _: events(*call("c", "bash", slow), STOP))
    file = tmp_path / "example.txt"
    file.write_text("original")
    async with running(backends) as (user, app, tui):
        await write(user, tui, "go")
        await until(user, lambda: bool(app.chat.pending_calls))
        assert app.paste(str(file))
        await until(user, lambda: not app.preparing)
        await user.press("enter")  # No caption.
        assert app.agent.queued[0].preview == file.name
        assert not app.attachments
        file.write_text("replacement")
        await user.press("shift+up")
        assert app.attachments[0].text == "original"
        await write(user, tui, "with file")
        app.view.put_draft("afterwards")
        await user.press("ctrl+q")
        app.view.put_draft("draft")
        await user.press("escape")
        assert app.view.draft == "draft" and not app.attachments
        assert not app.agent.queued and not app.is_busy
        await user.press("alt+up")
        assert app.view.draft == "with file" and app.attachments[0].text == "original"
        await user.press("alt+up")
        assert app.view.draft == "afterwards" and not app.attachments
        await user.press("alt+up")
        assert app.view.draft == "draft" and not app.attachments
        assert len(app.chat.turns) == 1


def test_only_full_paths_of_files_count_as_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PWD", str(tmp_path))
    monkeypatch.setenv("TERM_PROGRAM", "ghostty")
    one, two = tmp_path / "it's (1) é\u202f.png", tmp_path / "b.txt"
    for file in (one, two):
        file.write_text("x")
    both = [str(one), str(two)]
    escaped = str(one).replace("'", "\\'").replace(" ", "\\ ").replace("(", "\\(")
    for pasted in (
        f"{escaped} {two} ",
        f'"{one}" {two}',
        f"{one}\n{two}\n",
        f"file://{quote(str(one))}\r\nfile://{quote(str(two))}\r\n",
    ):
        assert dropped(pasted) == both, pasted
    assert dropped(str(one)) == [str(one)]
    assert dropped("~/b.txt") == [str(two)]
    for pasted in (
        "b.txt",
        "b.txt ",
        "",
        "/help",
        str(tmp_path),
        f"look at {two}",
        f"{two} please",
        f"{two} {tmp_path}",
        f"{two}.missing",
        "/" + "x" * 5000,
        "/a\0b",
        "'unfinished",
    ):
        assert dropped(pasted) == [], pasted

    # Tern's names for a program that draws text.
    monkeypatch.setenv("TERM_PROGRAM", "tern")
    assert dropped("'it'\\''s (1) é\u202f.png' b.txt ") == both
    assert dropped("b.txt") == dropped("b.txt please ") == dropped(" ") == []


def test_a_copied_picture_becomes_a_private_file(
    tmp_path: Path, config: Path, monkeypatch: pytest.MonkeyPatch
):
    picture = tmp_path / "copied.png"
    Image.new("RGB", (8, 8), "red").save(picture)
    tool = tmp_path / "wl-paste"
    tool.write_text(f'#!/bin/sh\n[ "$3" = image/png ] && exec /bin/cat "{picture}"\nexit 1\n')
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    with monkeypatch.context() as linux:
        linux.setattr(sys, "platform", "linux")
        [saved] = clipboard.files()
        assert clipboard.files() == [saved]
        tool.unlink()
        assert clipboard.files() == []
    assert Path(saved).parent == config / "pastes"
    assert Path(saved).read_bytes() == picture.read_bytes()
    assert Path(saved).stat().st_mode & 0o777 == 0o600


async def test_dropping_and_pasting_keep_the_draft(
    serve: Serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    files = [tmp_path / f"{name} file.txt" for name in "abcd"]
    for file in files:
        file.write_text(file.name)
    copied: list[str] = []
    monkeypatch.setattr(clipboard, "files", lambda: copied)

    async with running(serve(lambda _: events(text("ok"), STOP))) as (user, app, tui):
        composer = tui.query_one(Composer)

        def names() -> str:
            return "".join(file.name[0] for file in app.attachments)

        def paste(text: str) -> None:
            tui.post_message(tui_events.Paste(text))

        composer.insert("my draft")
        # The second arrives while the first is being read.
        paste(f"'{files[0]}' ")
        paste(f"'{files[1]}' ")
        await until(user, lambda: names() == "ab")
        assert composer.text == "my draft"
        # What terminals send for a copied picture.
        copied.append(str(files[2]))
        paste("")
        await until(user, lambda: names() == "abc")
        await user.press("ctrl+v")
        await until(user, lambda: not app.preparing)
        assert names() == "abc" and composer.text == "my draft"

        # Text is still text, once.
        paste(f" and {files[3]}")
        await until(user, lambda: composer.text == f"my draft and {files[3]}")
        copied.clear()
        await user.press("ctrl+v")
        await until(user, lambda: not app.preparing)
        assert app.notice and "no file or picture" in app.notice
        tui.copy_to_clipboard("!")
        await user.press("ctrl+v")
        await until(user, lambda: composer.text.endswith("txt!"))

        # Dropping where a path was asked for needs no Enter either.
        await user.press("ctrl+t")
        assert composer.text == "/attach "
        paste(f"'{files[3]}'")
        await until(user, lambda: names() == "abcd")
        assert composer.text.startswith("my draft")
