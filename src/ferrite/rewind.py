"""User messages to pick up from, shared by both conversation pickers."""

from dataclasses import dataclass

from ferrite.chat import Prompt, Turn

SEARCH = "Search messages, files or #number…"


@dataclass
class Message:
    index: int
    """Turn index, independent of filtering and hidden turns."""
    number: int
    prompt: Prompt
    before: str
    search: str
    duplicate: bool = False

    @property
    def hint(self) -> str:
        if not self.duplicate:
            return ""
        if not self.index:
            return "  ·  start of chat"
        tail = self.before.removeprefix("Ferrite: ")
        if len(tail) > 64:
            tail = "…" + tail[-64:]
        return f"  ·  after “{tail}”"

    @property
    def heading(self) -> str:
        kind = "Steer" if self.prompt.steering else "Message"
        return f"{kind} #{self.number}"

    def excerpt(self, query: str, limit: int) -> str:
        """Show the match even if it's buried in a long paste."""
        text = self.prompt.prompt
        start = 0
        for word in query.casefold().split():
            match = self.search.find(word, 0, len(text))
            if match >= min(100, limit // 2):
                start = match - min(40, limit // 4)
                break
        end = start + limit
        return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")

    def label(self, query: str) -> str:
        files = [file.name for file in self.prompt.attachments]
        text = " ".join(self.excerpt(query, 100).split())
        return " · ".join(filter(None, [text, *files]))

    def preview(self, query: str) -> str:
        files = [file.label for file in self.prompt.attachments]
        return "\n".join(filter(None, [*files, self.excerpt(query, 1200)]))


def messages(turns: list[Turn]) -> list[Message]:
    """Newest first. Include a little context to tell identical replies apart."""
    found: list[Message] = []
    labels: dict[str, Message] = {}
    before = "Start of chat"
    for index, turn in enumerate(turns):
        prompt = turn.input
        if isinstance(prompt, Prompt) and not prompt.label:
            search = "\n".join([prompt.prompt, *(file.name for file in prompt.attachments)])
            message = Message(index, len(found) + 1, prompt, before, search.casefold())
            found.append(message)
            label = message.label("")
            if previous := labels.get(label.casefold()):
                previous.duplicate = message.duplicate = True
            labels[label.casefold()] = message
            before = f"You: {label}"
        if turn.answer:
            tail = " ".join(turn.answer[-240:].split())
            before = "Ferrite: " + ("…" if len(turn.answer) > 240 else "") + tail
    return found[::-1]


def search(messages: list[Message], query: str) -> list[Message]:
    words = query.casefold().split()
    if not words:
        return messages
    return [
        message
        for message in messages
        if all(
            f"#{message.number}" == word
            if word.startswith("#") and word[1:].isdecimal()
            else word in message.search
            for word in words
        )
    ]
