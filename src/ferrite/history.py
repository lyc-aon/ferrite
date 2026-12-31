"""The messages sent before, to go through with ↑ and ↓ in the message field."""


class History:
    def __init__(self) -> None:
        self._sent: list[str] = []
        """Oldest first."""
        self._browsing: tuple[int, str] | None = None
        """The one shown, with the draft it replaced."""

    def add(self, text: str) -> None:
        self._browsing = None
        if text.strip() != "." and self._sent[-1:] != [text]:
            self._sent.append(text)

    def step(self, by: int, draft: str) -> str | None:
        """What to show instead of `draft`, if there is anything further that way."""
        at, draft = self._browsing or (len(self._sent), draft)
        to = min(max(at + by, 0), len(self._sent))
        self._browsing = (to, draft) if to < len(self._sent) else None
        if to == at:
            return None
        return self._sent[to] if to < len(self._sent) else draft
