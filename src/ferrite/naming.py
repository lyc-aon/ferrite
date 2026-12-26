"""Names chats, for the tab and the list of earlier ones."""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

from ferrite.backends import request_body
from ferrite.models import Effort, Json, Model, Provider, Request, UserText

NAMING_MODEL = "gpt-6-luna"
"""Names chats with OpenAI models; it is small and quick. Chats with a local
model are named by that model, so they stay on the user's machines."""
_NONE = "NONE"
_KEEP = "KEEP"
MAX_LEN = 60
"""In characters."""
_CODE = re.compile(r"[A-Z0-9]{1,8}")
"""Tern takes nothing longer for a code."""


def choose_model(current: Model, models: Iterable[Model]) -> Model:
    """The model to ask, for a chat with `current`."""
    if current.provider == Provider.CHATGPT:
        for model in models:
            if model.provider == Provider.CHATGPT and model.id == NAMING_MODEL:
                return model
    return current


def request(model: Model, digest: str, name: str | None, *, own: bool) -> Json:
    """The request for a label. `digest` is the chat in short, `name` what it is
    called so far, and `own` whether the user chose that."""
    # Models do not know the names of icons well, so they only say what one
    # could show.
    if name and own:
        now = f'The user calls it "{name}", so label that, with exactly that as NAME.'
    elif name and (label := _code_and_title(name)):
        now = (
            f'It has the label "{label}" now, and a good label stays. Reply with just {_KEEP}, '
            "unless each of the last three User lines is about something else than that label. A "
            f"single line off the subject is a side question: {_KEEP}. Only when the user has "
            "left the subject behind, reply with a label for what they talk about now."
        )
    else:
        now = (
            "If there is no subject yet, only greetings, small talk or trying things out, reply "
            f"with just: {_NONE}"
        )
    question = f"""\
Label the conversation below for a narrow list, so that its user finds it again. Reply with \
three lines and nothing else, like this:

ENGLISH ICON WORDS: dog, mailbox, letter, paw, bone
CODE: DOG
NAME: Barking at the mailman

ENGLISH ICON WORDS: five things an icon for it could show, best first, each an English noun of \
one or two words, also when the conversation is in another language. Start with the subject \
itself: the object it is about, or the language, tool or service by name if it is about that, \
such as rust or docker. End with simpler, everyday things that still stand for it. No bug, gear \
or chat bubble for the kind of work.

CODE: one word for the subject, 2 to 6 capital letters or digits. Shorten a longer word so that \
it stays readable.

NAME: 2 to 5 words that say what it is about. It stands right after the code, so do not repeat \
that. Be specific: no words that fit any conversation, such as chat, help or question, and no \
activity such as fixing or explaining at the start. Write it in the language of the lines marked \
User; if those are in English, in English. Only the first word and names start with a capital.

{now}

<conversation>
{digest}
</conversation>"""
    return request_body(
        model.provider,
        Request(
            model=model.id,
            items=[UserText(question)],
            effort=Effort.OFF.on(model),
            max_tokens=100,
        ),
    )


@dataclass(frozen=True)
class Label:
    """What a model makes of a chat. As a name that is `<icon> DOG: Barking at
    the mailman`, which Tern shows with the icon as the tab's own."""

    icon: str | None
    code: str | None
    title: str

    def name(self, current: str | None, *, own: bool) -> str | None:
        """The name this makes for a chat called `current` so far, if it is
        another. One that is the user's `own` only gets an icon."""
        title = current if own and current else self.title
        if self.icon and self.code:
            # Tern wants both.
            name = f"{self.icon} {self.code}: {title}"
        elif self.code and not own:
            name = f"{self.code}: {title}"
        else:
            name = title
        # The same label again may come with another icon, which is no reason to
        # change it.
        label = _code_and_title(current or "")
        if name == current or (label and label == _code_and_title(name)):
            return None
        return name


def parse(reply: str) -> Label | None:
    """The label in the model's reply, if there is a new one."""
    lines = [line.strip() for line in reply.splitlines()]
    # Some models write a label and then think better of it.
    if any(line.rstrip(".") == _KEEP for line in lines):
        return None

    def field(name: str) -> str | None:
        for line in lines:
            key, colon, value = line.partition(":")
            if colon and key.strip().endswith(name):
                return value.strip()
        return None

    title = clean((field("NAME") or "").strip('"').rstrip("."))
    if title is None:
        return None
    code = (field("CODE") or "").upper()
    if not _CODE.fullmatch(code):
        code = None
    # They repeat the code now and then, and the list has no room for that.
    first, _, rest = title.partition(" ")
    if code and rest and first.upper() == code:
        title = rest[0].upper() + rest[1:]
    icons = (icon(word) for word in (field("WORDS") or "").split(","))
    return Label(icon=next(filter(None, icons), None), code=code, title=title)


def icon(word: str) -> str | None:
    """The icon called `word`."""
    return _icons().get(re.sub(r"[ -]", "_", word.strip().lower()))


@cache
def _icons() -> dict[str, str]:
    """Characters by name, from lines of a name and a hexadecimal number."""
    text = files("ferrite").joinpath("icons.txt").read_text()
    lines = (line.split(" ") for line in text.splitlines() if not line.startswith("#"))
    return {name: chr(int(code, 16)) for name, code in lines}


def _code_and_title(name: str) -> str | None:
    """`name` without its icon, if a model made it."""
    first, _, rest = name.partition(" ")
    label = rest if len(first) == 1 and not first.isascii() else name
    code, colon, _ = label.partition(": ")
    return label if colon and _CODE.fullmatch(code) else None


def without_icon(name: str) -> str:
    """`name` for where its icon may not show: other terminals need a Nerd Font."""
    return _code_and_title(name) or name


def clean(name: str) -> str | None:
    """Makes a name fit for a tab: one short line without control characters,
    which terminals would act on."""
    line = next(iter(name.strip().splitlines()), "")
    visible = "".join(char for char in line if unicodedata.category(char) != "Cc")
    return visible[:MAX_LEN].strip() or None
