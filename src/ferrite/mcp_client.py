"""Personal MCP tool servers. No project discovery or implicit tool approvals.

The SDK owns AnyIO task groups. Each connection enters and exits all its contexts
in a single owner task, independent of which model turn is using the session.
"""

import asyncio
import hashlib
import os
import re
import shlex
from collections.abc import Callable
from contextlib import AsyncExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from ferrite import store
from ferrite.errors import FerriteError
from ferrite.models import Call, Json, Tool

if TYPE_CHECKING:
    from mcp import ClientSession
    from mcp.types import CallToolResult

_FILE = "mcp.json"
_CONNECT_TIMEOUT = 15
_CALL_TIMEOUT = 120
_MAX_TOOLS = 100
_NAME = r"^[a-zA-Z][a-zA-Z0-9_-]{0,30}$"
_ENV = r"^[A-Za-z_][A-Za-z0-9_]*$"
type Name = Annotated[str, Field(pattern=_NAME)]
type Variable = Annotated[str, Field(pattern=_ENV)]
_arguments = TypeAdapter(Json)


class Server(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command: str | None = None
    args: list[str] = []
    env: dict[Variable, Variable] = {}
    """Child variable to parent variable name, never the value."""
    url: str | None = None
    tokenEnv: Variable | None = None  # noqa: N815 - JSON configuration spelling
    enabled: bool = False
    tools: list[str] = []

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.url is not None:
            if self.command is not None or self.args or self.env:
                raise ValueError("use either url or command")
            try:
                address = httpx.URL(self.url)
            except httpx.InvalidURL as error:
                raise ValueError("invalid URL") from error
            local = address.host in ("localhost", "127.0.0.1", "::1")
            if not address.host or address.userinfo or address.fragment:
                raise ValueError("use a URL without credentials or fragments")
            if address.scheme != "https" and not (local and address.scheme == "http"):
                raise ValueError("HTTP is only allowed on loopback")
        elif not self.command or self.tokenEnv:
            raise ValueError("expected a command or URL")
        return self


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mcpServers: dict[Name, Server] = {}  # noqa: N815 - conventional MCP configuration key


def client(headers: dict[str, str]) -> httpx.AsyncClient:
    return httpx.AsyncClient(headers=headers, timeout=120)


def _variable(name: str) -> str:
    if not (value := os.environ.get(name)):
        raise FerriteError(f"Set {name} before starting Ferrite")
    return value


def _alias(server: str, name: str) -> str:
    # Keep even the Anthropic subscription's additional mcp__ prefix within 64.
    label = re.sub(r"[^A-Za-z0-9_-]", "_", name)
    prefix = f"ext_{server}__"
    if name != label or len(prefix + label) > 59 or "__" in server + name or name.startswith("_"):
        digest = hashlib.sha256(f"{server}:{name}".encode()).hexdigest()[:12]
        # A distinct prefix prevents a literal tool name impersonating a shortened one.
        return f"ext_0_{server}__{label}"[:46] + "_" + digest
    return prefix + label


class Connection:
    def __init__(self, name: str, server: Server, changed: Callable[[], object]) -> None:
        self.name = name
        self.server = server
        self._changed = changed
        self._session: ClientSession | None = None
        self.tools: dict[str, Tool] = {}
        self.status = "Connecting…"
        self.ready = asyncio.Event()
        self.task = asyncio.create_task(self._run())

    async def _connect(self, stack: AsyncExitStack) -> "ClientSession":
        from mcp import ClientSession, StdioServerParameters, stdio_client
        from mcp.client.streamable_http import streamable_http_client

        spec = self.server
        if spec.url:
            headers: dict[str, str] = {}
            if spec.tokenEnv:
                headers["Authorization"] = "Bearer " + _variable(spec.tokenEnv)
            http = await stack.enter_async_context(client(headers))
            reader, writer, _ = await stack.enter_async_context(
                streamable_http_client(spec.url, http_client=http)
            )
        else:
            assert spec.command
            params = StdioServerParameters(
                command=spec.command,
                args=spec.args,
                env={key: _variable(value) for key, value in spec.env.items()},
                cwd=Path.home(),
            )
            log = stack.enter_context(Path(os.devnull).open("w"))  # noqa: ASYNC230, SIM115
            reader, writer = await stack.enter_async_context(stdio_client(params, errlog=log))
        return await stack.enter_async_context(ClientSession(reader, writer))

    async def _run(self) -> None:
        try:
            async with asyncio.timeout(_CONNECT_TIMEOUT) as timeout, AsyncExitStack() as stack:
                session = await self._connect(stack)
                from mcp.types import PaginatedRequestParams

                await session.initialize()
                cursor = None
                found: dict[str, Tool] = {}
                for _ in range(20):
                    page = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
                    for item in page.tools:
                        if not item.name.isprintable() or len(item.name) > 128:
                            continue
                        if item.name in found or len(found) >= _MAX_TOOLS:
                            raise FerriteError("Duplicate or too many tools")
                        found[item.name] = Tool(
                            _alias(self.name, item.name),
                            f"{self.name}: {item.description or item.name}"[:2000],
                            item.inputSchema,
                        )
                    cursor = page.nextCursor
                    if not cursor:
                        break
                else:
                    raise FerriteError("Too many pages of tools")
                timeout.reschedule(None)
                self._session = session
                self.tools = found
                noun = "tool" if len(found) == 1 else "tools"
                self.status = f"Connected · {len(found)} {noun}"
                self.ready.set()
                self._changed()
                await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.status = "Disconnected · reload"
            raise
        except TimeoutError:
            self.status = "Connection timed out"
        except FileNotFoundError:
            self.status = "Command not found"
        except FerriteError as error:
            self.status = str(error)
        except Exception:
            # SDK errors can contain HTTP headers, server output and private URLs.
            self.status = "Connection failed"
        finally:
            self._session = None
            self.tools = {}
            self.ready.set()
            self._changed()

    def stop(self) -> None:
        # Withdraw the tools before the next model request, even if the SDK
        # still needs time to close a socket or reap the child process.
        self.tools = {}
        self.status = "Disconnected · reload"
        self.ready.set()
        if not self.task.cancelling():
            self.task.cancel()

    async def call(self, name: str, arguments: Json) -> "CallToolResult":
        if self._session is None:
            raise FerriteError("MCP server disconnected")
        try:
            async with asyncio.timeout(_CALL_TIMEOUT):
                return await self._session.call_tool(name, arguments)
        except asyncio.CancelledError:
            self.stop()
            raise
        except Exception as error:
            self.stop()
            reason = "timed out" if isinstance(error, TimeoutError) else "failed"
            raise FerriteError(f"MCP call {reason}; check /mcp before retrying") from None


class Hub:
    """Connections live for one chat. Disabled servers never start."""

    def __init__(self, changed: Callable[[], object]) -> None:
        self._changed = changed
        self.connections: dict[str, Connection] = {}
        self._closing: set[asyncio.Task[None]] = set()
        self.servers: dict[str, Server] = {}
        self.problem = ""
        self.reload()

    def reload(self) -> None:
        self.close()
        self.problem = ""
        try:
            self.servers = store.read(store.path(_FILE), Config).mcpServers
        except FerriteError as error:
            self.servers = {}
            self.problem = str(error)

    def start(self) -> None:
        for name, spec in self.servers.items():
            if spec.enabled and name not in self.connections:
                self.connections[name] = Connection(name, spec, self._changed)

    async def discover(self) -> tuple[Tool, ...]:
        self.start()
        for connection in list(self.connections.values()):
            await connection.ready.wait()
        return self.available

    @property
    def available(self) -> tuple[Tool, ...]:
        """The current definitions, without starting any servers."""
        return tuple(tool for _, _, tool in self._allowed())

    def _allowed(self) -> list[tuple[Connection, str, Tool]]:
        return [
            (connection, name, tool)
            for connection in self.connections.values()
            for name, tool in connection.tools.items()
            if name in connection.server.tools and not connection.task.done()
        ]

    async def call(self, call: Call) -> "CallToolResult":
        for connection, name, tool in self._allowed():
            if tool.name == call.name:
                try:
                    args = _arguments.validate_json(call.arguments)
                except ValidationError:
                    raise FerriteError("Expected a JSON object for MCP arguments") from None
                return await connection.call(name, args)
        raise FerriteError("No connected and approved MCP tool with that name")

    def _stop(self, name: str) -> None:
        if connection := self.connections.pop(name, None):
            task = connection.task
            self._closing.add(task)
            task.add_done_callback(self._closing.discard)
            connection.stop()

    def close(self) -> None:
        for name in list(self.connections):
            self._stop(name)

    async def finish(self) -> None:
        self.close()
        if self._closing:
            await asyncio.gather(*self._closing, return_exceptions=True)

    def change(self, name: str, tool: str | None = None) -> None:
        spec = self.servers[name]
        updated = spec.model_copy(deep=True)
        if tool is None:
            updated.enabled = not spec.enabled
        elif tool in updated.tools:
            updated.tools.remove(tool)
        else:
            updated.tools.append(tool)
        self._save(name, updated)
        if not updated.enabled:
            self._stop(name)
        elif connection := self.connections.get(name):
            connection.server = updated

    def configure(self, argument: str) -> None:
        try:
            action, name, *args = shlex.split(argument)
            if not re.fullmatch(_NAME, name):
                raise ValueError
            if action == "add" and args:
                if name in self.servers:
                    raise FerriteError("That server already exists")
                first, *rest = args
                if "://" in first:
                    if rest:
                        raise ValueError
                    server = Server(url=first)
                else:
                    server = Server(command=first, args=rest)
                self._save(name, server)
            elif action == "remove" and not args and name in self.servers:
                self._save(name, None)
                self._stop(name)
            elif action == "auth" and len(args) == 1 and self.servers[name].url:
                token = None if args[0] == "-" else args[0]
                spec = self.servers[name]
                self._save(name, Server.model_validate(spec.model_dump() | {"tokenEnv": token}))
                self._stop(name)
            else:
                raise ValueError
        except (ValueError, KeyError):
            raise FerriteError(
                "Use /mcp add NAME COMMAND [ARGS…] or /mcp add NAME HTTPS_URL, "
                "/mcp auth NAME ENV_VAR, /mcp remove NAME or /mcp reload."
            ) from None

    def _save(self, name: str, server: Server | None) -> None:
        path = store.path(_FILE)
        with store.locked(path):
            config = store.read(path, Config)
            if config.mcpServers != self.servers:
                raise FerriteError("MCP settings changed elsewhere; use /mcp reload")
            if server:
                config.mcpServers[name] = server
            else:
                del config.mcpServers[name]
            store.write(path, config)
            self.servers = config.mcpServers
