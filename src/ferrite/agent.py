"""The agent loop: ask the model, run the tools it calls, and go on until it is done."""

import asyncio
from collections.abc import Callable
from contextlib import aclosing
from dataclasses import dataclass, replace

from ferrite import todo, tools
from ferrite.backends import Backends, retry
from ferrite.chat import RESULTS, Chat, Input, Phase, Prompt
from ferrite.compact import Plan
from ferrite.errors import FerriteError, TooLongError
from ferrite.jobs import Jobs
from ferrite.mcp_client import Hub
from ferrite.models import Event, Output, Provider, Tool, UserText
from ferrite.python import Python
from ferrite.questions import Answer, Form, Question

_CHANGES = {"edit", "write", "bash", "python"}
_LEFT = "left on the to-do list"
_NUDGES = {12, 36, 84, 180}
"""After how many of those without a word on the to-do list the model hears of it."""


_CUT_OFF = Prompt(
    prompt="Your last reply reached the length limit, which includes your reasoning. If you were "
    "in the middle of a tool call, it did not run and is lost. Go on from there in smaller "
    "steps: write a long file in several calls, one part at a time.",
    label="The reply got too long · going on in smaller steps",
)
_MOST_CUT_OFF = 3
"""After how many of those in a row it is no use."""


def _ignore(_: object) -> None:
    pass


@dataclass(frozen=True)
class Queued:
    prompt: Prompt
    follow_up: bool = False
    delivered: bool = False
    """The model has it already, and answers it next."""

    @property
    def preview(self) -> str:
        files = [f.name for f in self.prompt.attachments]
        text = self.prompt.prompt
        # A single line in the dock, even for a very large paste.
        line = " ".join(text[:256].split()) + ("…" if len(text) > 256 else "")
        return " · ".join(filter(None, [*files, line]))


class Agent:
    """Works on a chat. Only one of its coroutines may run at a time; cancel it
    and call `stop` to end it early."""

    def __init__(
        self,
        backends: Backends,
        chat: Chat,
        *,
        on_event: Callable[[Event | None], object] = _ignore,
        on_problem: Callable[[str], object] = _ignore,
        on_job_end: Callable[[], object] = lambda: None,
        on_mcp_change: Callable[[], object] = lambda: None,
        attended: bool = False,
    ) -> None:
        self.chat = chat
        self.jobs = Jobs(on_job_end)
        self.python = Python()
        self.mcp = Hub(on_mcp_change)
        self.waiting: Input | None = None
        """Input already committed to the next request, including retries."""
        self.queued: list[Queued] = []
        """In submission order, so the last one is always the one to edit."""
        self.compacting = False
        self.retrying: str | None = None
        self.form: Form | None = None
        """Questions the model waits for the user to answer."""
        self._attended = attended
        """Someone is there who can answer them."""
        self._backends = backends
        self._on_event = on_event
        """Hears of every event of a reply, and with `None` of other changes."""
        self._on_problem = on_problem
        """Hears of what went wrong outside of a reply."""
        self._replying: Provider | None = None
        self._offered: Queued | None = None
        """The steer last offered to the model during this reply."""
        self._offering: asyncio.Task[None] | None = None
        self._unlisted = 0
        """How much was done since the to-do list last changed."""
        self._tools: asyncio.Task[None] | None = None
        """The calls being run."""
        self._aside = asyncio.Event()
        """The user has something to say, so commands should not hold it up."""
        self._cut = False
        """It cannot wait for the other tools either."""

    def queue(self, entry: Queued) -> None:
        self.queued.append(entry)
        if self._tools and not entry.follow_up:
            self._aside.set()
        self._offer()

    def cut_tools(self) -> None:
        """Interrupts the tools for a message that waits. Commands are left alone: they
        are about to go on in the background, and a double tap must not end one."""
        running = next((call for call in self.chat.pending_calls if call.output is None), None)
        if self._tools and running and running.name not in ("bash", "job"):
            self._cut = True
            self._tools.cancel()

    def _offer(self) -> None:
        """Lets the model have the oldest steer while it still works, where that
        is possible. Otherwise it goes with the next request."""
        i = self.next_steer
        if self._replying is None or i is None or self._offering:
            return
        entry = self.queued[i]
        if entry.delivered or entry is self._offered:
            return
        self._offered = entry
        self._offering = asyncio.create_task(self._deliver(self._replying, entry))

    async def _deliver(self, provider: Provider, entry: Queued) -> None:
        message = UserText(entry.prompt.prompt, entry.prompt.attachments)
        if await self._backends.steer(provider, message):
            for i, other in enumerate(self.queued):
                if other is entry:
                    self.queued[i] = replace(entry, delivered=True)
        self._offering = None
        self._on_event(None)

    async def run(self, input: Input) -> None:
        """Replies to `input`, using tools as needed. The chat gets compacted
        when it is nearly full."""
        self.waiting = input
        await self._drain()

    @property
    def working_label(self) -> str:
        return self.retrying or ("Compacting the chat" if self.compacting else "Working")

    @property
    def next_steer(self) -> int | None:
        """Index of the oldest pending steer, skipping follow-ups."""
        return next((i for i, entry in enumerate(self.queued) if not entry.follow_up), None)

    def _next(self, *, take: bool = False) -> Input | None:
        """Steers go with tool results, follow-ups only after a final answer.
        A prompt already awaiting a reply or retry always goes first."""
        if self.waiting is not None and self.waiting != RESULTS:
            return self.waiting
        i = self.next_steer
        if i is None:
            if self.waiting == RESULTS or not self.queued:
                return self.waiting
            i = 0
        prompt = self.queued[i].prompt
        if take:
            self.queued.pop(i)
        steered = bool(self.chat.turns) and self.chat.turns[-1].phase == Phase.STEERED
        if self.waiting == RESULTS or steered:
            return prompt.model_copy(update={"steering": True})
        return prompt

    async def _drain(self) -> None:
        # The last message no longer fit, and is being sent again.
        resent = False
        while (input := self._next()) is not None:
            if not resent:
                await self._make_room(input)
            # Keep the prompt recoverable on Esc while MCP servers connect.
            extra = await self.mcp.discover() if self.chat.settings.access == "Full" else ()
            # The user can add or take back messages during compaction or discovery.
            input = self._next(take=True)
            if input is None:
                return
            self.waiting = None
            try:
                await self._reply(input, extra)
            except TooLongError as error:
                plan = None if resent else self._plan(too_long=True)
                if plan is None:
                    self._fail(error)
                    return
                self.waiting = self.chat.take_back()
                if not await self._compact(plan):
                    # It is known not to fit.
                    return
                resent = True
                continue
            except FerriteError as error:
                self._fail(error)
                return
            resent = False
            if self.chat.turns[-1].phase == Phase.CUT_OFF:
                phases = [turn.phase for turn in self.chat.turns[-_MOST_CUT_OFF:]]
                if phases == [Phase.CUT_OFF] * _MOST_CUT_OFF:
                    # The task did not finish. Give back the queue as on failure.
                    return
                self.waiting = _CUT_OFF
                continue
            if self.chat.pending_calls:
                await self._call_tools()
                self.waiting = RESULTS
            elif not self.queued and (reminder := self._reminder()):
                self.waiting = reminder
            elif not self.queued:
                # Now rather than when the user is waiting for a reply.
                await self._make_room(RESULTS)

    def _reminder(self) -> Prompt | None:
        """Has the model go on if it ends its reply with work left on its to-do
        list. Once per message from the user, and not when it asks something."""
        chat = self.chat
        usable = tools.allowed(chat.settings, "todo")
        if not usable or not todo.is_open(chat.todo) or self.jobs.running:
            return None
        if chat.turns[-1].phase != Phase.DONE or "?" in chat.turns[-1].answer[-300:]:
            return None
        listed = False
        for turn in reversed(chat.turns):
            listed |= any(call.output and call.output.todo for call in turn.calls)
            if isinstance(turn.input, Prompt) and not turn.input.steering:
                if turn.input.label.endswith(_LEFT):
                    return None
                if not turn.input.label:
                    break
        if not listed:
            return None
        left = [task.text for task in todo.tasks(chat.todo) if task.is_open]
        text = (
            "You ended your reply with this left on your to-do list:\n"
            + "\n".join(f"- {task}" for task in left)
            + "\nGo on with it. If it is done or no longer needed, update the list and say so in "
            "a few words, without repeating your answer. If you need the user for it, ask."
        )
        return Prompt(prompt=text, label=f"{len(left)} {_LEFT}")

    async def compact(self, plan: Plan) -> None:
        """Compacts the chat, then replies to messages left in the meantime."""
        await self._compact(plan)
        await self._drain()

    def stop(self) -> list[Prompt]:
        """Returns unsent user messages, oldest first, with their original files."""
        self.chat.stop()
        self.retrying = None
        self.compacting = False
        waiting, self.waiting = self.waiting, None
        unsent = [entry.prompt for entry in self.queued]
        self.queued.clear()
        if isinstance(waiting, Prompt) and not waiting.label:
            unsent.insert(0, waiting)
        return unsent

    def end(self) -> None:
        """Ends what the tools have left running, for good."""
        self.jobs.clear()
        self.python.stop()
        self.mcp.close()

    async def _reply(self, input: Input, extra: tuple[Tool, ...]) -> None:
        ask = self.chat.ask(input, extra=extra)
        self._on_event(None)
        provider = ask.model.provider
        body, picked = await ask.prepare(self._backends)
        if picked:
            self.chat.receive(picked)
            self._on_event(picked)

        async def send() -> None:
            turn = self.chat.turns[-1]
            # What a lost connection had taken has to go out again.
            self.queued[:] = [replace(entry, delivered=False) for entry in self.queued]
            self._offered = None
            try:
                async with aclosing(self._backends.stream(provider, body)) as events:
                    async for event in events:
                        self.chat.receive(event)
                        self._on_event(event)
                        # Only once a reply is under way can it be steered.
                        self._replying = provider
                        self._offer()
            except retry.TransientError as error:
                if turn.usage is not None:
                    return  # Only closing the connection failed after Done.
                if turn.answer:
                    raise FerriteError(str(error)) from error  # Already shown. Never replay.
                raise
            finally:
                # By now the service has said whether it took a message.
                self._replying = None
                if self._offering:
                    await self._offering

        await retry.run(send, retries=6, notify=self._retry, scope=self._backends.scope(provider))

    def _retry(self, label: str | None) -> None:
        if label and not self.retrying and not self.compacting:
            self.chat.retry()
        self.retrying = label
        self._on_event(None)

    async def _call_tools(self) -> None:
        calls = self.chat.pending_calls
        self._cut = False
        self._aside.clear()
        if any(not entry.follow_up and not entry.delivered for entry in self.queued):
            self._aside.set()
        self._tools = asyncio.create_task(self._run_tools())
        try:
            await self._tools
        except asyncio.CancelledError:
            this = asyncio.current_task()
            if not self._cut or (this and this.cancelling()):
                raise
        finally:
            self._tools = None
        for index, call in enumerate(calls):
            if call.output is None:
                text = (
                    f"{call.live.rstrip()}\n[interrupted or not run, because the user has "
                    "something to say. Call it again if it is still needed]"
                ).lstrip()
                output = Output(text=text, summary="interrupted", failed=True, took=0)
                self.chat.called(index, output)
        self._on_event(None)

    async def _run_tools(self) -> None:
        assert self.chat.model is not None
        calls = self.chat.pending_calls

        def on_output(index: int, text: str) -> None:
            calls[index].live = text
            self._on_event(None)

        remaining = len(calls)
        until = self.chat.compactions[-1].until if self.chat.compactions else 0
        work = tools.Work(
            model=self.chat.model,
            jobs=self.jobs,
            python=self.python,
            settings=self.chat.settings,
            mcp=self.mcp,
            history=self.chat.turns[:until],
            todos=lambda: self.chat.todo,
            ask=self._ask if self._attended else None,
            aside=self._aside,
        )
        running = tools.run(calls, work, on_output)
        async with aclosing(running):
            async for index, output in running:
                # Reads can finish out of order. Attach news only once the whole
                # batch is done. Files go out in place of text, so wait if needed.
                remaining -= 1
                if not remaining and not output.files and (news := self.jobs.news()):
                    output.text += f"\n\nMeanwhile:\n{news.text}"
                    output.full_read = None
                self._nudge(calls[index].name, output)
                self.chat.called(index, output)
                self._on_event(None)

    async def _ask(self, questions: list[Question]) -> list[Answer]:
        self.form = Form(questions)
        self._on_event(None)
        try:
            return await self.form.answers()
        finally:
            self.form = None
            self._on_event(None)

    def _nudge(self, name: str, output: Output) -> None:
        """Reminds the model of its to-do list when it has done a lot without it."""
        if output.todo is not None:
            self._unlisted = 0
        elif name in _CHANGES and not output.failed:
            self._unlisted += 1
            left = sum(task.is_open for task in todo.tasks(self.chat.todo))
            if left and self._unlisted in _NUDGES and not output.files:
                output.text += f"\n\n[{left} {_LEFT}. Mark what is done with your next call.]"

    async def _make_room(self, input: Input) -> None:
        """Compacts the chat if it is too full to go on with `input`."""
        if self.chat.is_full(input) and (plan := self._plan()):
            await self._compact(plan)

    def _plan(self, *, too_long: bool = False) -> Plan | None:
        """`None` if there is nothing to shorten."""
        try:
            return self.chat.plan_compaction(too_long=too_long, extra=self.mcp.available)
        except FerriteError:
            return None

    async def _compact(self, plan: Plan) -> bool:
        """Returns whether it worked."""
        self.compacting = True
        self._on_event(None)
        try:
            note = await plan.write_note(self._backends, notify=self._retry)
        except FerriteError as error:
            self._on_problem(f"Could not compact the chat: {error}")
            worked = False
        else:
            self.chat.compacted(note, plan.until)
            worked = True
        # Not when cancelled: `stop` has done it, and by the time this hears
        # of it something else may be running.
        self.compacting = False
        self._on_event(None)
        return worked

    def _fail(self, error: FerriteError) -> None:
        self.chat.fail(str(error))
        self._on_event(None)
