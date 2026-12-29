"""Guesses the user's next message, to offer it in the empty composer."""

_SKIP = "SKIP"
_MAX_LEN = 200
"""Longer guesses are not what people type."""

PROMPT = f"""\
<suggest-next-message>
This is not from the user. Predict the message they will send next, so it can be offered in \
their empty message box.
- Write it exactly as they would type it: their language, tone and usual length, judged from \
their own messages above.
- It follows up on your last reply: agree, redirect, answer what you asked, ask for the next \
step or a related question, or report how it went.
- Respect the user's constraints. Keep names and details accurate; don't invent new ones.
- A plausible guess is enough; they can ignore it. Only if the conversation is clearly over, \
reply exactly: {_SKIP}
- One line, usually under 20 words. No quotes, no explanation.
</suggest-next-message>"""


def parse(reply: str) -> str | None:
    """The guess, if the model made one. Anything but a single short line is
    the model explaining itself."""
    guess = reply.strip().strip('"“”').strip()
    if not guess or "\n" in guess or len(guess) > _MAX_LEN:
        return None
    return None if guess.rstrip(".").upper() == _SKIP else guess
