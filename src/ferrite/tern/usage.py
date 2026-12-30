"""The window for `/usage`, in the look Tern has for it."""

import time
from collections.abc import Callable

from tern_sdk import Key, Node, ui
from tern_sdk.ui import span

from ferrite.models import Limit
from ferrite.tern.composer import chord
from ferrite.usage import Level, Plan, Usage, level, resets

_COLORS: dict[Level | None, str] = {"ok": "success", "low": "warning", "out": "error", None: "dim"}
_TITLES: dict[Level | None, str] = {
    "ok": "OK",
    "low": "Running low",
    "out": "Used up",
    None: "Unknown",
}


class UsageWindow:
    def __init__(
        self, usage: Usage, refresh: Callable[[], object], close: Callable[[], None]
    ) -> None:
        self._usage = usage
        self._refresh = refresh
        self._close = close

    def key(self, key: Key) -> None:
        match chord(key):
            case "escape" | "ctrl+c" | "enter":
                self._close()
            case "r":
                self._refresh()
            case _:
                pass

    def view(self) -> Node:
        return ui.overlay(
            ui.col(
                self._head(),
                ui.col(*self._body(), key="body", role="omp.usage.body", gap="lg"),
                ui.row(
                    ui.col(key="space", grow=1),
                    ui.button(
                        "Close",
                        key="close",
                        role="omp.btn",
                        title="Close  esc",
                        keys=["esc"],
                        on_click=lambda _: self._close(),
                    ),
                    key="actions",
                    role="omp.actions",
                    align="center",
                    gap="sm",
                ),
                key="content",
                gap="lg",
            ),
            key="usage",
            role="omp.overlay.usage",
            anchor="center",
            size="lg",
            modal=True,
            head="Usage",
            actions={"outside": "close"},
            on_action={"close": lambda _: self._close()},
        )

    def _head(self) -> Node:
        usage = self._usage
        if usage.busy:
            state = [ui.spinner([span("Checking…", "dim")], key="busy", style="dots")]
        elif usage.checked:
            state = [
                ui.text([span("Updated", "dim")], key="updated"),
                ui.elapsed((time.time() - usage.checked) * 1000, key="age", format="short"),
                ui.text([span("ago", "dim")], key="ago"),
            ]
        else:
            state = []
        return ui.row(
            ui.row(*state, key="state", gap="xs", align="baseline", shrink=1),
            ui.col(key="space", grow=1),
            ui.button(
                "Refresh",
                key="refresh",
                role="omp.btn",
                title="Refresh  r",
                keys=["r"],
                disabled=usage.busy or None,
                on_click=lambda _: self._refresh(),
            ),
            key="head",
            role="omp.usage.head",
            gap="md",
            align="center",
        )

    def _body(self) -> list[Node]:
        usage = self._usage
        if usage.plans:
            plans = (_plan(plan) for plan in usage.plans)
            return [ui.col(*plans, key="quotas", role="omp.usage.quotas")]
        if usage.busy or usage.checked is None:
            return []
        return [
            ui.empty(
                key="empty",
                icon="gauge",
                title="No plan signed in",
                text="Use /login to add your Claude or ChatGPT plan.",
            )
        ]


def _plan(plan: Plan) -> Node:
    worst = plan.level
    meta = "omp.usage.provider.meta"
    problem = plan.problem and ui.text(
        [span(plan.problem, "warning")], key="problem", role=meta, wrap="word"
    )
    return ui.row(
        ui.col(
            ui.row(
                ui.text(
                    [span("●", _COLORS[worst])],
                    key="dot",
                    role="omp.usage.dot",
                    title=_TITLES[worst],
                    aria=_TITLES[worst],
                ),
                ui.text(plan.name, key="name", role="omp.usage.provider.name", truncate="end"),
                key="name",
                gap="sm",
                align="center",
            ),
            ui.text([span("Manage", "dim")], key="manage", role=meta, href=plan.url),
            key="who",
            role="omp.usage.provider.head",
            gap="xs",
        ),
        ui.col(
            *(_limit(limit, index) for index, limit in enumerate(plan.limits)),
            problem or None,
            None
            if plan.limits or problem
            else ui.text([span("No limits", "muted")], key="none", role="omp.usage.none"),
            key="windows",
            role="omp.usage.windows",
            grow=1,
        ),
        key=plan.name,
        role="omp.usage.provider",
        gap="lg",
        align="start",
    )


def _limit(limit: Limit, index: int) -> Node:
    state = level(limit)
    color = "mono" if state == "ok" else f"mono {_COLORS[state]}"
    at = limit.resets_at and time.strftime("%A %-d %B, %H:%M", time.localtime(limit.resets_at))
    return ui.row(
        ui.text(limit.name, key="label", role="omp.usage.label", truncate="end", title=limit.name),
        ui.meter(
            min(limit.used / 100, 1),
            key="bar",
            style="bar",
            size="md",
            tone="accent" if state == "ok" else "warning" if state == "low" else "error",
        ),
        ui.text(
            [span(f"{limit.left}%", color), span(" left", "dim")],
            key="left",
            role="omp.usage.pct",
        ),
        ui.text(
            [span(resets(limit), "dim")],
            key="reset",
            role="omp.usage.reset",
            title=f"Resets {at}" if at else None,
        ),
        key=f"w{index}",
        role="omp.usage.window",
        gap="md",
        align="center",
    )
