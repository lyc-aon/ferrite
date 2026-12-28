"""Compaction: the model writes a note that stands in for the older part of the chat."""

from dataclasses import dataclass

from ferrite.backends import Backends, request_body
from ferrite.errors import FerriteError, TooLongError
from ferrite.models import Effort, Json, Model, Request, UserText

_MIN_PIECE = 4_000
"""Never cut the chat into pieces smaller than this, in characters."""
_CONTEXT_LEN = 32_768
"""Assumed for models that do not say."""


def note_tokens(model: Model) -> int:
    """Room for a note, in tokens."""
    return min((model.context_len or _CONTEXT_LEN) // 8, 8_192)


def handoff_prompt(model: Model) -> str:
    """The request that ends a handoff."""
    return "Stop here and write a note that will replace the whole conversation above. " + _rules(
        model
    )


def _rules(model: Model) -> str:
    # A word takes one to two tokens.
    words = note_tokens(model) // 2
    return f"""\
You will continue the conversation from this note and the messages after it, so whatever it \
leaves out is forgotten.

Use these headings, without the ones that would be empty:
## Goal
What the user wants.
## Preferences
How they want things done, and what they ruled out.
## Decisions
What was settled, and why.
## Done
What was worked out, read or finished, with the results.
## Open
Unanswered questions and what comes next.
## Details
Every other fact, however small: names, numbers, dates, places, paths, commands, code, what the \
Python session holds, and what the user said about themselves.
## Pictures and documents
Where each one is, and everything it shows: text, things, colors and layout. You will not see \
them again unless you read the file again.

Copy names, numbers and code exactly. Where something changed, give the latest state. Keep \
everything from an earlier note that still holds. Only record what was said: add no advice, and \
neither answer nor continue the conversation. Write in its language, in at most {words} words, \
and reply with nothing but the note."""


@dataclass(frozen=True)
class Plan:
    """Everything needed to write the note, independent of the chat it came from."""

    model: Model
    until: int
    """The first turn to keep."""
    handoff: Json | None
    """Asks for the note at the end of the chat itself: fast, as the server
    has read all of it before. `None` when that would not fit."""
    earlier: str
    """The note that already stands in for what came before `text`, if any."""
    text: str
    """What to replace, written out."""
    size: int
    """How much room that takes in the chat, with pictures and documents, in bytes."""

    async def write_note(self, backends: Backends) -> str:
        replaced = self.size + len(self.earlier)
        if self.handoff is not None:
            try:
                note = await self._ask(backends, self.handoff)
            except FerriteError:
                pass
            else:
                if len(note) < replaced:
                    return note
        note = await self._in_pieces(backends)
        if len(note) >= replaced:
            raise FerriteError("the summary came out no shorter than the chat")
        return note

    async def _in_pieces(self, backends: Backends) -> str:
        """Works through the text piece by piece, updating the note each time,
        so it does not matter how long the chat is."""
        room = note_tokens(self.model)
        # Besides the piece there are the old note, the new one and the rules.
        size = ((self.model.context_len or _CONTEXT_LEN) - 2 * room - 1024) * 3
        # That was in bytes, three to a token.
        size = max(size * len(self.text) // len(self.text.encode()), _MIN_PIECE)
        note, rest = self.earlier, self.text
        while rest:
            piece = _first_piece(rest, size)
            prompt = f"""\
Below is part of a conversation between a user and you, the assistant, after the note on what \
came before. Write a new note that will replace both. {_rules(self.model)}

<note>
{note}
</note>

<conversation>
{piece}
</conversation>"""
            request = Request(
                model=self.model.id,
                items=[UserText(prompt)],
                effort=Effort.OFF.on(self.model),
                max_tokens=room,
            )
            try:
                note = await self._ask(backends, request_body(self.model.provider, request))
            except TooLongError:
                if size == _MIN_PIECE:
                    raise
                size = max(len(piece) // 2, _MIN_PIECE)
            else:
                rest = rest[len(piece) :]
        return note

    async def _ask(self, backends: Backends, body: Json) -> str:
        note, cut_off = await backends.text(self.model.provider, body)
        if cut_off:
            raise FerriteError("the summary ran past its length limit")
        if not (note := note.strip()):
            raise FerriteError("the model wrote no summary")
        return note


def _first_piece(text: str, size: int) -> str:
    """At most `size` characters, up to a line break if there is one in the
    second half."""
    if len(text) <= size:
        return text
    line = text.rfind("\n", size // 2, size) + 1
    return text[: line or size]
