"""The command line."""

import argparse
import asyncio
import os
import select
import stat
import sys
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing, asynccontextmanager, suppress
from getpass import getpass

from ferrite import __version__, attachments, guidance, naming, preferences, sessions, store
from ferrite.agent import Agent
from ferrite.app import App, Start, open_browser
from ferrite.auth import ANTHROPIC, CHATGPT, Auth
from ferrite.backends import KEYED, Backends, anthropic, http, keyed, responses
from ferrite.chat import Chat, Failed, Phase, Prompt
from ferrite.errors import FerriteError
from ferrite.login import Menu, Operation, choices
from ferrite.models import Answer, Event

DEFAULT_URL = "http://127.0.0.1:30000"
_MOST_PIPED = 4_000_000

_KEYS = [client.service for client in KEYED]
_LOGINS = "|".join(["chatgpt", "anthropic", *(key.provider for key in _KEYS)])
_VARIABLES = "\n".join(
    f"{key.variable} is used for {key.name} unless ferrite login saved a key." for key in _KEYS
)

DESCRIPTION = f"""\
ferrite: chat with a model, in Tern or any other terminal

Uses an Anthropic-compatible server, a ChatGPT or Claude plan, or a service with an API key.
Run ferrite login [{_LOGINS}]
or ferrite logout, or type /login in chat.

Without a prompt, opens a chat. With one, prints the reply and exits. Text piped in goes with
the prompt, or is the prompt."""

EPILOG = f"""\
FERRITE_API_KEY is sent to that server as x-api-key when set.
{_VARIABLES}

To reach a model server on another machine:
  ssh -fN -L 30000:127.0.0.1:30000 HOST"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ferrite",
        description=DESCRIPTION,
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add = parser.add_argument
    # Everything after the first word is the prompt, also if it has dashes.
    add("prompt", nargs=argparse.REMAINDER, help="what to ask")
    add(
        "-c",
        "--continue",
        dest="start",
        action="store_const",
        const=Start.CONTINUE,
        default=Start.NEW,
        help="go on with the last chat in this folder, also with a prompt",
    )
    add(
        "-r",
        "--resume",
        dest="start",
        action="store_const",
        const=Start.RESUME,
        help="pick an earlier chat to go on with",
    )
    add(
        "--url",
        default=os.environ.get("FERRITE_URL") or None,
        help=f"server address [FERRITE_URL, default {DEFAULT_URL}]",
    )
    add(
        "--model",
        metavar="ID",
        default=os.environ.get("FERRITE_MODEL") or None,
        help="model [FERRITE_MODEL, default: the last one picked]",
    )
    add(
        "-a",
        "--attach",
        metavar="FILE",
        action="append",
        default=[],
        help="attach a local file (repeatable)",
    )
    add("--system", metavar="TEXT", help="replace ferrite's own prompt and skip AGENTS.md")
    add(
        "--effort",
        metavar="LEVEL",
        help="how hard to think: auto, off, low, medium, high (default), xhigh or max, as far as "
        "the model has them",
    )
    add(
        "--profile",
        metavar="NAME",
        help="a role with settings and chats of its own, from ~/.config/ferrite/profiles",
    )
    add(
        "--json",
        action="store_true",
        help="no window: take orders and report as lines of JSON, for another program",
    )
    add("--tui", action="store_true", help="draw the chat as text, even in Tern")
    add("--version", action="version", version=f"ferrite {__version__}")
    return parser


def main(args: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if args is None else args)
    try:
        if argv and argv[0] in ("login", "logout"):
            return asyncio.run(_account_command(argv[0], argv[1:]))
        options = _parser().parse_args(argv)
        question = " ".join(options.prompt)
        # Here, as Ctrl+C does not get through to a wait inside of the event loop.
        if not options.json and (piped := _piped()):
            question = f"<stdin>\n{piped}\n</stdin>\n\n{question}" if question else piped
        if question and options.start == Start.RESUME:
            raise FerriteError("--resume opens the chat; use -c to add a message to the last one")
        return asyncio.run(_run(options, question))
    except FerriteError as error:
        print(f"Error: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        print("Error: stopped", file=sys.stderr)
    return 1


def _piped(input: int = 0, patience: float = 2) -> str:
    """What another command or a file hands over on this file descriptor."""
    mode = os.fstat(input).st_mode
    if not (stat.S_ISFIFO(mode) or stat.S_ISREG(mode) or stat.S_ISSOCK(mode)):
        # A terminal, or nothing at all.
        return ""
    if not select.select([input], [], [], patience)[0]:
        # It may be slow, or a script left it open. Skipping it would go unnoticed.
        print("Waiting for piped input (Ctrl+C stops, < /dev/null skips it)", file=sys.stderr)
    data = bytearray()
    while part := os.read(input, 65_536):
        data += part
        if len(data) > _MOST_PIPED:
            raise FerriteError("piped input is over 4 MB; save it to a file and name that instead")
    if b"\0" in data:
        raise FerriteError("piped input is not text; save it to a file and use --attach")
    text = data.decode(errors="replace")
    return text.strip("\r\n") if text.strip() else ""


def _pick(menu: Menu) -> int | None:
    print(menu.title)
    for i, option in enumerate(menu.options, 1):
        print(f"  {i}. {option.label}  {option.detail}")
    try:
        number = input("Choose a number (Enter to cancel): ").strip()
    except EOFError:
        return None
    if not number:
        return None
    if number not in map(str, range(1, len(menu.options) + 1)):
        raise FerriteError("no such choice")
    return int(number) - 1


async def _account_command(command: str, args: list[str]) -> int:
    if args in (["-h"], ["--help"]):
        slot = "NUMBER" if command == "logout" else "NUMBER|new"
        print(f"usage: ferrite {command} [{_LOGINS}] [{slot}]")
        print(f"{slot} chooses among several ChatGPT or Anthropic accounts.")
        return 0

    def launch(url: str) -> None:
        print(f"Continue in your browser: {url}  (Ctrl+C to cancel)", flush=True)
        open_browser(url)

    async with _backends(DEFAULT_URL) as backends:
        selected = choices(backends.accounts, command, args)
        if isinstance(selected, Menu):
            # Nothing is running yet; Ctrl+C must interrupt the terminal read.
            index = _pick(selected)
            if index is None:
                return 0
            selected = selected.options[index]
        key = ""
        if selected.operation == Operation.KEY:
            service = selected.auth.service
            print(f"Get a key at {getattr(service, 'page', '')}")
            key = getpass(f"{service.name} API key (not shown): ")
            if not key:
                return 0
        print(await selected.run(launch, key))
    return 0


async def _run(options: argparse.Namespace, question: str) -> int:
    if options.profile:
        store.use_profile(options.profile)
    settings = preferences.load()
    if options.url:
        # Naming a server means wanting its models, not the last one used.
        settings.model = None
    chat = Chat(system=options.system, settings=settings, wanted=settings.effort)
    files = attachments.prepare(options.attach)
    async with _backends(options.url or DEFAULT_URL) as backends:
        if question:
            session = sessions.Session()
            if options.start == Start.CONTINUE:
                session = _pick_up(chat)
                if not options.url:
                    settings.model = chat.turns[-1].model
            elif question != " ".join(options.prompt):
                # Rather than after what was piped in.
                name = naming.clean(" ".join(options.prompt) or question)
                session.set_name(name or "Piped in", own=False)
            if chat.system is None:
                chat.guidance = guidance.discover()
                if notice := chat.guidance.report(brief=True):
                    print(notice, file=sys.stderr)
            chat.model = backends.cached().startup(
                options.model, settings, explicit_server=bool(options.url)
            )
            refresh = asyncio.create_task(backends.catalog())
            try:
                if chat.model is None:
                    chat.model = (await refresh).choose(options.model, settings)
                if options.effort:
                    chat.set_effort(options.effort)
                await _print_reply(backends, chat, Prompt(prompt=question, attachments=files))
            finally:
                _save(session, chat)
                refresh.cancel()
                with suppress(asyncio.CancelledError):
                    await refresh
            return 0
        if options.effort:
            chat.set_effort(options.effort)
        if options.json:
            settings.suggest = False
        elif not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise FerriteError('the chat needs a terminal; `ferrite "a question"` works anywhere')
        app = App(backends, chat, settings, options.model, explicit_server=bool(options.url))
        app.attachments = files
        try:
            if options.json:
                from ferrite.pipe import Pipe

                await Pipe(app).run(options.start)
            else:
                await _show(app, options.start, tui=options.tui)
        finally:
            await app.agent.mcp.finish()
    return 0


@asynccontextmanager
async def _backends(url: str) -> AsyncGenerator[Backends]:
    async with aclosing(http.LazyClient()) as client:
        auth = Auth(client, CHATGPT, store.path("codex.json"))
        claude = Auth(client, ANTHROPIC, store.path("anthropic.json"))
        chatgpt = responses.Client(client, responses.CHATGPT_URL, auth, responses.LIVE_URL)
        try:
            yield Backends(
                server=anthropic.Client(client, url, os.environ.get("FERRITE_API_KEY")),
                chatgpt=chatgpt,
                claude=anthropic.Subscription(client, claude),
                keyed=keyed(client),
            )
        finally:
            chatgpt.hang_up()


def _pick_up(chat: Chat) -> sessions.Session:
    """Makes `chat` the last one in this folder."""
    if not (path := sessions.last()):
        raise FerriteError("there is no earlier chat in this folder")
    loaded = sessions.load(path)
    chat.turns, chat.compactions, chat.used = loaded.turns, loaded.compactions, loaded.used
    return loaded.session


def _save(session: sessions.Session, chat: Chat) -> None:
    try:
        session.save(chat)
    except (FerriteError, OSError) as error:
        print(f"This chat is not saved: {error}", file=sys.stderr)
    session.close()


async def _show(app: App, start: Start, *, tui: bool) -> None:
    # Only what is used gets loaded, as each takes a while.
    if not tui:
        from ferrite import tern

        if window := tern.Window.open(app):
            await window.run(start)
            return
    from ferrite.tui import Tui

    await Tui(app, start).run_async()


async def _print_reply(backends: Backends, chat: Chat, prompt: Prompt) -> None:
    """Answers one prompt on stdout, using tools as needed."""
    ends_line = True

    def show(event: Event | None) -> None:
        nonlocal ends_line
        if isinstance(event, Answer) and event.text:
            print(event.text, end="", flush=True)
            ends_line = event.text.endswith("\n")
        elif event is None and not ends_line:
            # The next reply, after some tools.
            print(flush=True)
            ends_line = True

    agent = Agent(backends, chat, on_event=show)
    try:
        await agent.run(prompt)
    finally:
        agent.stop()
        agent.end()
        await agent.mcp.finish()
    if not ends_line:
        print()
    match chat.turns[-1].phase:
        case Failed(failed=error):
            raise FerriteError(error)
        case Phase.CUT_OFF:
            raise FerriteError("the reply was cut off at the length limit")
        case _:
            pass
