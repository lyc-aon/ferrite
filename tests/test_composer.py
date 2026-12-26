"""The text field in Tern."""

from tern_sdk import EditEvent, Key

from ferrite.tern.composer import Composer


def press(composer: Composer, *names: str) -> None:
    for name in names:
        *held, key = name.split("+")
        text = " " if key == "space" else key if len(key) == 1 else None
        pressed = Key(key, text, ctrl="ctrl" in held, alt="alt" in held)
        assert composer.key(pressed), f"{name} did nothing"


def edit(start: int, end: int, text: str, cursor: int, length: int) -> EditEvent:
    return EditEvent(
        ev="edit",
        sf=None,
        raw={},
        id=None,
        from_=start,
        to=end,
        text=text,
        cursor=cursor,
        len=length,
    )


def test_edits_around_wide_characters():
    composer = Composer()
    press(composer, "a", "🦀", "é", "space", "b")
    assert composer.cursor == 6
    press(composer, "alt+backspace", "backspace", "left", "backspace")
    assert (composer.text, composer.cursor) == ("aé", 1)


def test_native_edits_use_utf16_and_ignore_stale_text():
    composer = Composer()
    press(composer, "🦀", "a", "b")
    composer.edit(edit(2, 3, "XY", 4, 4))
    assert (composer.text, composer.cursor) == ("🦀XYb", 4)
    composer.edit(edit(2, 3, "XY", 4, 4))
    assert composer.text == "🦀XYb"
    composer.undo()
    assert composer.text == "🦀ab"
    # Typing was one step.
    composer.undo()
    assert composer.text == ""


def test_history_returns_to_the_draft():
    composer = Composer()
    for sent in ("1", "2"):
        press(composer, sent)
        assert composer.take() == sent
    press(composer, "d", "up")
    assert composer.text == "2"
    press(composer, "up", "up")
    assert composer.text == "1"
    press(composer, "down", "down", "down")
    assert composer.text == "d"
