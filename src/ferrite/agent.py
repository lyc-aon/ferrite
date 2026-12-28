"""The agent loop: ask the model, run the tools it calls, and go on until it is done."""

from collections.abc import Callable
from contextlib import aclosing

from ferrite import tools
from ferrite.backends import Backends
from ferrite.chat import RESULTS, Chat, Input, Prompt
from ferrite.compact import Plan
from ferrite.errors import FerriteError, TooLongError
from ferrite.jobs import Jobs
from ferrite.models import Event
from ferrite.python import Python


def _ignore(_: object) -> None:
    pass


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
    ) -> None:
        self.chat = chat
        self.jobs = Jobs(on_job_end)
        self.python = Python()
        self.waiting: Input | None = None
        """What to send next. A prompt can be left here during a compaction."""
        self.compacting = False
        self._backends = backends
        self._on_event = on_event
        """Hears of every event of a reply, and with `None` of other changes."""
        self._on_problem = on_problem
        """Hears of what went wrong outside of a reply."""

    async def run(self, input: Input) -> None:
        """Replies to `input`, using tools as needed. The chat gets compacted
        when it is nearly full."""
        self.waiting = input
        # The last message no longer fit, and is being sent again.
        resent = False
        while self.waiting is not None:
            if not resent:
                await self._make_room(self.waiting)
            input, self.waiting = self.waiting, None
            try:
                await self._reply(input)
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
            if self.chat.pending_calls:
                await self._call_tools()
                self.waiting = RESULTS
            else:
                # Now rather than when the user is waiting for a reply.
                await self._make_room(RESULTS)

    async def compact(self, plan: Plan) -> None:
        """Compacts the chat, then replies to a prompt left in the meantime."""
        await self._compact(plan)
        if self.waiting is not None:
            await self.run(self.waiting)

    def stop(self) -> str | None:
        """Tidies up after being cancelled. Returns a prompt that was not sent."""
        self.chat.stop()
        self.compacting = False
        unsent, self.waiting = self.waiting, None
        # What ferrite wrote itself is nothing to give back.
        return unsent.prompt if isinstance(unsent, Prompt) and not unsent.label else None

    def end(self) -> None:
        """Ends what the tools have left running, for good."""
        self.jobs.clear()
        self.python.stop()

    async def _reply(self, input: Input) -> None:
        ask = self.chat.ask(input)
        self._on_event(None)
        async with aclosing(ask.reply(self._backends)) as events:
            async for event in events:
                self.chat.receive(event)
                self._on_event(event)

    async def _call_tools(self) -> None:
        assert self.chat.model is not None
        calls = self.chat.pending_calls

        def on_output(index: int, text: str) -> None:
            calls[index].live = text
            self._on_event(None)

        async for index, output in tools.run(
            calls, self.chat.model, self.jobs, self.python, on_output
        ):
            # Files go out in place of the text. The next result will do.
            last = index == len(calls) - 1 and not output.files
            if last and (news := self.jobs.news()):
                output.text += f"\n\nMeanwhile:\n{news.text}"
            self.chat.called(index, output)
            self._on_event(None)

    async def _make_room(self, input: Input) -> None:
        """Compacts the chat if it is too full to go on with `input`."""
        if self.chat.is_full(input) and (plan := self._plan()):
            await self._compact(plan)

    def _plan(self, *, too_long: bool = False) -> Plan | None:
        """`None` if there is nothing to shorten."""
        try:
            return self.chat.plan_compaction(too_long=too_long)
        except FerriteError:
            return None

    async def _compact(self, plan: Plan) -> bool:
        """Returns whether it worked."""
        self.compacting = True
        self._on_event(None)
        try:
            note = await plan.write_note(self._backends)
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
