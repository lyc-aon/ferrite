"""The to-do list the model keeps while it works, in stages.

It works like the one in Oh My Pi: the model names a task by its text, and the
next open one starts by itself. Each change is saved whole with the call that made
it, so the list follows the chat through resuming, rewinding and compaction.
"""

import json
from collections.abc import Iterable, Iterator, Sequence
from enum import StrEnum
from typing import Any, Literal, cast

from pydantic import BaseModel, Field, model_validator

from ferrite.errors import FerriteError

DEFAULT_STAGE = "Tasks"
_QUOTED = 5
"""How many open tasks an error lists."""


class Status(StrEnum):
    PENDING = "pending"
    ACTIVE = "active"
    DONE = "done"
    DROPPED = "dropped"


class Task(BaseModel, frozen=True):
    text: str
    status: Status = Status.PENDING

    @property
    def is_open(self) -> bool:
        return self.status in (Status.PENDING, Status.ACTIVE)


class Stage(BaseModel, frozen=True):
    name: str
    tasks: tuple[Task, ...]

    @property
    def closed(self) -> int:
        return sum(not task.is_open for task in self.tasks)


type List = tuple[Stage, ...]


class Group(BaseModel, json_schema_extra={"required": ["phase", "items"]}):
    phase: str = ""
    items: list[str]


class Change(BaseModel, defer_build=True):
    """The arguments of a call."""

    op: Literal["init", "append", "start", "done", "drop", "view"]
    groups: list[Group] | None = Field(
        default=None, alias="list", description="For init: the tasks, in phases"
    )
    items: list[str] | None = Field(
        default=None, description="For append, or an init without phases: the tasks"
    )
    task: str | list[str] | None = Field(
        default=None, description="For start, done and drop: the task, or several"
    )
    phase: str | None = Field(
        default=None, description="Where to append; or done and drop for all that is open in it"
    )

    @model_validator(mode="before")
    @classmethod
    def _infer(cls, given: Any) -> Any:
        """Models leave out `op` now and then, and only one takes a `list`."""
        if isinstance(given, dict) and "list" in given:
            return {"op": "init"} | cast(dict[str, Any], given)
        return cast(Any, given)


def tasks(stages: Iterable[Stage]) -> Iterator[Task]:
    return (task for stage in stages for task in stage.tasks)


def is_open(stages: Iterable[Stage]) -> bool:
    return any(task.is_open for task in tasks(stages))


def active(stages: Iterable[Stage]) -> Task | None:
    return next((task for task in tasks(stages) if task.status == Status.ACTIVE), None)


def progress(stages: Sequence[Stage]) -> str:
    return f"{sum(stage.closed for stage in stages)}/{sum(len(stage.tasks) for stage in stages)}"


def apply(stages: List, change: Change) -> List:
    """The list after `change`. A change with a mistake in it changes nothing."""
    match change.op:
        case "view":
            return stages
        case "init":
            groups = change.groups or [Group(phase=change.phase or "", items=change.items or [])]
            stages = ()
            for group in groups:
                stages = _add(stages, group.phase.strip() or DEFAULT_STAGE, group.items)
        case "append":
            stages = _add(stages, _stage_for(stages, change.phase), change.items or [])
        case "start":
            [*others, name] = _targets(stages, change)
            if others:
                raise FerriteError("only one task can be in progress; start just that one")
            stages = _marked(stages, {t.text for t in tasks(stages) if t.status == Status.ACTIVE})
            stages = _marked(stages, {name}, Status.ACTIVE)
        case "done":
            stages = _marked(stages, set(_targets(stages, change)), Status.DONE)
        case "drop":
            stages = _marked(stages, set(_targets(stages, change)), Status.DROPPED)
    if not active(stages) and (following := next((t for t in tasks(stages) if t.is_open), None)):
        stages = _marked(stages, {following.text}, Status.ACTIVE)
    return stages


def _add(stages: List, name: str, items: Sequence[str]) -> List:
    items = [item.strip() for item in items if item.strip()]
    if not items:
        raise FerriteError('no tasks given; use items: ["task", …] or list: [{phase, items}]')
    known = {task.text for task in tasks(stages)}
    for item in items:
        # Its text is all there is to name it by.
        if item in known:
            raise FerriteError(f"there is a task {json.dumps(item, ensure_ascii=False)} already")
        known.add(item)
    added = tuple(Task(text=item) for item in items)
    if any(stage.name == name for stage in stages):
        return tuple(
            Stage(name=name, tasks=stage.tasks + added) if stage.name == name else stage
            for stage in stages
        )
    return (*stages, Stage(name=name, tasks=added))


def _stage_for(stages: List, name: str | None) -> str:
    """Where new tasks go: the stage named, else the one being worked on, else the last."""
    if name and name.strip():
        return name.strip()
    working = next((s.name for s in stages if any(task.is_open for task in s.tasks)), None)
    return working or (stages[-1].name if stages else DEFAULT_STAGE)


def _marked(stages: List, texts: set[str], status: Status = Status.PENDING) -> List:
    return tuple(
        Stage(
            name=stage.name,
            tasks=tuple(
                Task(text=task.text, status=status) if task.text in texts else task
                for task in stage.tasks
            ),
        )
        for stage in stages
    )


def _targets(stages: List, change: Change) -> list[str]:
    """The tasks a change is about, by their text in the list."""
    names = [change.task] if isinstance(change.task, str) else change.task or change.items or []
    if not names and change.phase:
        for stage in stages:
            if stage.name == change.phase:
                return [task.text for task in stage.tasks if task.is_open]
        raise FerriteError(f"there is no phase {change.phase!r}")
    if not names:
        raise FerriteError(f"{change.op} needs a task")
    known = {_plain(task.text): task.text for task in tasks(stages)}
    if missing := [name for name in names if _plain(name) not in known]:
        waiting = [task.text for task in tasks(stages) if task.is_open]
        listed = ", ".join(json.dumps(text, ensure_ascii=False) for text in waiting[:_QUOTED])
        more = f" and {len(waiting) - _QUOTED} more" if len(waiting) > _QUOTED else ""
        raise FerriteError(
            f"no task {json.dumps(missing[0], ensure_ascii=False)}; name tasks by their exact "
            + (f"text. Open: {listed}{more}" if waiting else "text. None are open")
        )
    return [known[_plain(name)] for name in names]


def _plain(text: str) -> str:
    return " ".join(text.split()).rstrip(".").casefold()


_MARKS = {
    Status.PENDING: "[ ]",
    Status.ACTIVE: "[>]",
    Status.DONE: "[x]",
    Status.DROPPED: "[-]",
}


def written(stages: Sequence[Stage]) -> str:
    """The list for the model."""
    if not stages:
        return "The to-do list is empty."
    lines: list[str] = []
    for stage in stages:
        lines.append(f"{stage.name}:")
        lines += [f"{_MARKS[task.status]} {task.text}" for task in stage.tasks]
    now = active(stages)
    state = f"In progress: {now.text}" if now else "Nothing is left to do."
    return "\n".join([*lines, f"{progress(stages)} done. {state}"])


def window(stages: Sequence[Stage], room: int = 5) -> tuple[Stage, list[Task], int]:
    """What shows where there is little space: the stage being worked on, its tasks
    from the last finished one on, and how many of them are left out. Something has to be
    open."""
    stage = next(stage for stage in stages if stage.closed < len(stage.tasks))
    first = next(i for i, task in enumerate(stage.tasks) if task.is_open)
    shown = list(stage.tasks[max(first - 1, 0) :])
    return stage, shown[:room], max(len(shown) - room, 0)
