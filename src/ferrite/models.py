"""What passes between the chat and a model, whichever service runs it."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field, PlainSerializer

from ferrite.attachments import Attachment
from ferrite.questions import Answer as Reply
from ferrite.todo import Stage

type Json = dict[str, Any]


def _from_parts(value: Any) -> Any:
    if isinstance(value, dict):
        return value["secs"] + value["nanos"] / 1e9  # pyright: ignore[reportUnknownVariableType]
    return value


def _to_parts(seconds: float) -> Json:
    secs, nanos = divmod(round(seconds * 1e9), 10**9)
    return {"secs": secs, "nanos": nanos}


type Seconds = Annotated[float, BeforeValidator(_from_parts), PlainSerializer(_to_parts)]
"""A length of time. Files have it as whole seconds and nanoseconds."""


class Provider(StrEnum):
    """Each has a name for files and commands, and one for the user."""

    source: str

    def __new__(cls, value: str, source: str) -> "Provider":
        provider = str.__new__(cls, value)
        provider._value_ = value
        provider.source = source
        return provider

    SERVER = "server", "local server"
    """The server at `--url`."""
    CHATGPT = "chatgpt", "ChatGPT plan"
    ANTHROPIC = "anthropic", "Anthropic"
    # With an API key.
    DEEPSEEK = "deepseek", "DeepSeek"
    OPENCODE = "opencode", "OpenCode Go"


class Effort(StrEnum):
    """How much the model reasons before it answers, weakest first."""

    AUTO = "auto"
    """Pick a supported reasoning level for each task."""
    OFF = "off"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"

    @property
    def rank(self) -> int:
        return list(Effort).index(self)

    def on(self, model: "Model") -> "Effort":
        """The strength `model` runs for this one: itself, else the next
        stronger one it has, else its strongest."""
        stronger = (effort for effort in model.efforts if effort.rank >= self.rank)
        return next(stronger, model.efforts[-1])


@dataclass(frozen=True)
class Model:
    provider: Provider
    id: str
    name: str
    context_len: int | None
    efforts: tuple[Effort, ...]
    """The strengths it really has, weakest first. Never empty."""
    max_tokens: int | None = None
    adaptive: bool = False
    """Claude plan limits needed even for a reply before discovery finishes."""


@dataclass(frozen=True)
class Limit:
    """How much of the plan is used in one of its time windows."""

    used: float
    """In percent."""
    minutes: int | None = None
    """How long the window is."""
    resets_at: int | None = None
    """Unix seconds."""
    scope: str = ""
    """The model it is for, if not for all."""

    @property
    def left(self) -> int:
        """In percent, never 0 while there is some."""
        return 100 - int(min(self.used, 100))

    @property
    def name(self) -> str:
        match self.minutes:
            case None:
                name = "Limit"
            case 10_080:
                name = "Weekly"
            case minutes if minutes % 1440 == 0:
                name = f"{minutes // 1440}-day"
            case minutes:
                name = f"{max(1, round(minutes / 60))}-hour"
        return f"{name}, {self.scope}" if self.scope else name


class Output(BaseModel, defer_build=True):
    """What came of a tool call."""

    text: str
    """What the model gets to see."""
    summary: str = ""
    """A few words for the user."""
    failed: bool = False
    took: Seconds = 0
    diff: str = ""
    """What changed in a file, for the user."""
    files: tuple[Attachment, ...] = ()
    """Pictures and documents for the model to look at. `text` describes them."""
    full_read: str | None = None
    """The path if this is just the complete text of a local file."""
    todo: tuple[Stage, ...] | None = None
    """All of the to-do list, if the call changed it."""
    answers: tuple[Reply, ...] = ()
    """What the user said to questions."""


class Call(BaseModel, defer_build=True):
    """The model's use of a tool."""

    id: str
    name: str
    arguments: str
    """JSON, as the model wrote it."""
    live: str = Field(default="", exclude=True)
    """The end of its output while it runs."""
    output: Output | None = None
    """Once it has run."""

    @property
    def result(self) -> str:
        return self.output.text if self.output else ""


# What the model sees, one entry at a time.


@dataclass(frozen=True)
class UserText:
    text: str
    attachments: tuple[Attachment, ...] = ()
    effort: Effort | None = None
    """Set where the effort changes, for models that take this in between."""


@dataclass(frozen=True)
class AssistantText:
    text: str


@dataclass(frozen=True)
class Reasoning:
    """Earlier reasoning the service can reuse."""

    text: str
    sealed: Sequence[Json]


@dataclass(frozen=True)
class ToolUse:
    call: Call


@dataclass(frozen=True)
class ToolResult:
    call: Call
    files: tuple[Attachment, ...] = ()
    """Those of the output, unless they are left out by now."""
    reference: str | None = None
    """A reminder in place of a repeated read, only for this request."""

    @property
    def text(self) -> str:
        if self.reference is not None:
            return self.reference
        if self.call.output and self.call.output.files and not self.files:
            return f"{self.call.result}\n[no longer shown; open it again to see it]"
        return self.call.result

    def parts(self, *, documents: bool) -> Iterator[tuple[str, str]]:
        """The text and what is in the files, each with its type."""
        if documents and any(file.pdf for file in self.files):
            # Those come with less of a text.
            for file in self.files:
                yield from file.parts(documents=True)
            return
        yield "text/plain", self.text
        for file in self.files:
            for data in file.images:
                yield "image/jpeg", data


@dataclass(frozen=True)
class Verbatim:
    """A whole reply just as the service gave it. Anything else in its place
    would lose the cache and the reasoning after it."""

    sealed: Sequence[Json]
    text: str
    """What there is to read in it."""


type Item = UserText | AssistantText | Reasoning | ToolUse | ToolResult | Verbatim


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: Json
    """The JSON schema of its arguments."""


@dataclass(frozen=True)
class Request:
    """A request before it takes a service's format."""

    model: str
    items: Sequence[Item]
    effort: Effort
    """One the model has."""
    max_tokens: int
    """A limit for the reply, where the service takes one."""
    system: str | None = None
    tools: bool = False
    """Whether the model may use tools. It is told about them regardless, as
    services want to know the tools a conversation used."""
    definitions: tuple[Tool, ...] | None = None
    spare: int | None = None
    """How much of the context is left for thinking, if that is known to be tight."""
    cache: str | None = None
    """What to call a growing conversation, always the same, so that the service
    finds what it has cached of it. `None` for a one-off prompt."""


# What a reply is made of, as it arrives.


@dataclass(frozen=True)
class Picked:
    """The effort chosen for the reply, which starts now."""

    effort: Effort


@dataclass(frozen=True)
class Thinking:
    """More reasoning. Empty when a service only says that it has begun."""

    text: str


@dataclass(frozen=True)
class Sealed:
    """Part of the reply in the service's own form, to be sent back to it. For
    Claude only the reasoning, which nobody else can read."""

    item: Json


@dataclass(frozen=True)
class Answer:
    text: str


@dataclass(frozen=True)
class CallMade:
    call: Call
    sealed: Json | None = None
    """The same in the service's own form, where that goes back too."""


@dataclass(frozen=True)
class Done:
    """The reply is complete."""

    input_tokens: int
    """Total context on input, including cache reads and writes."""
    output_tokens: int
    reasoning_tokens: int | None = None
    """How much of the output was reasoning, if the service says."""
    cut_off: bool = False
    """It ended at a length limit."""
    cached_tokens: int = 0
    """Input served from cache."""
    cache_write_tokens: int = 0
    """Input used to create a cache entry, where reported separately."""
    steered: bool = False
    """It ended early for a message that arrived meanwhile."""


type Event = Picked | Thinking | Sealed | Answer | CallMade | Done
