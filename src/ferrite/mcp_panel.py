"""What `/mcp` does, and the panel it opens."""

from collections.abc import Callable
from typing import TYPE_CHECKING

from ferrite.errors import FerriteError
from ferrite.preferences import Panel, Row

if TYPE_CHECKING:
    from ferrite.app import App

_HELP = (
    "**/mcp add NAME COMMAND [ARGS…]** local · **/mcp add NAME HTTPS_URL** remote\n\n"
    "**/mcp auth NAME ENV_VAR** bearer token from environment · **/mcp remove NAME** · "
    "**/mcp reload** reconnect\n\n"
    "Only enable servers you trust. Local commands run as you. "
    "Select a server to turn it on, then allow individual tools. Requires Full access."
)


def run(app: "App", action: str = "") -> None:
    hub = app.agent.mcp
    try:
        if action == "reload":
            hub.reload()
        elif action and action != "help":
            hub.configure(action)
    except (FerriteError, OSError) as error:
        app.tell(str(error))
        return
    if hub.problem and action != "help":
        app.tell(hub.problem)
    elif action == "help" or not hub.servers:
        app.tell(_HELP)
    else:
        _start(app)
        app.view.show_panel(Panel("MCP servers & tools", lambda: _rows(app)))
        app.view.changed()


def _start(app: "App") -> None:
    if app.chat.settings.access == "Full":
        app.agent.mcp.start()


def _rows(app: "App") -> list[Row]:
    hub = app.agent.mcp

    def toggle(name: str, tool: str | None = None) -> Callable[[int], None]:
        def change(step: int) -> None:
            try:
                hub.change(name, tool)
            except (FerriteError, OSError) as error:
                app.tell(str(error))
                return
            _start(app)
            app.view.changed()

        return change

    rows: list[Row] = []
    for name, server in hub.servers.items():
        link = hub.connections.get(name)
        status = link.status if link else "Paused" if server.enabled else "Off"
        rows.append(Row(f"{name} · {'HTTP' if server.url else 'Local'}", status, toggle(name)))
        if link:
            for tool in link.tools:
                state = "Allowed" if tool in server.tools else "Blocked"
                rows.append(Row(f"  ↳ {tool}", state, toggle(name, tool)))
    rows.append(Row("Setup & permissions", "Help", open=lambda: run(app, "help")))
    return rows
