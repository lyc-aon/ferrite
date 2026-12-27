import base64
import io
import shutil
import subprocess
import wave
from pathlib import Path

import pytest
from conftest import STOP, Serve, events, make_model, text, usage
from PIL import Image
from test_tui import running, until, write

from ferrite import sessions
from ferrite.attachments import paths, prepare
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
