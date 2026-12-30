"""The to-do list, as Tern's own checklist."""

from collections.abc import Sequence

from tern_sdk import Node, ui

from ferrite.todo import Stage


def checklist(stages: Sequence[Stage], *, hud: bool = False) -> Node:
    """As `hud`, a pill that opens to the whole list."""
    phases: list[ui.Phase] = [
        {
            "id": f"p{i}",
            "title": stage.name,
            "collapsed": hud and stage.closed == len(stage.tasks),
            "items": [
                {"id": f"p{i}.{j}", "text": task.text, "status": task.status.value}
                for j, task in enumerate(stage.tasks)
            ],
        }
        for i, stage in enumerate(stages)
    ]
    return ui.checklist(
        phases, key="todo", mode="hud" if hud else "full", role="omp.hud.todo" if hud else None
    )
