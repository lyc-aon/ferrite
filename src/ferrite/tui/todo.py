"""The to-do list as text."""

from collections.abc import Iterable, Sequence

from textual.content import Content

from ferrite.todo import Stage, Status, Task, is_open, progress, window

_LOOKS = {
    Status.PENDING: ("☐", "dim"),
    Status.ACTIVE: ("☐", "$secondary"),
    Status.DONE: ("☑", "$success"),
    Status.DROPPED: ("☒", "dim strike"),
}


def _lines(tasks: Iterable[Task]) -> list[Content]:
    return [
        Content.styled(f"  {_LOOKS[task.status][0]} {task.text}", _LOOKS[task.status][1])
        for task in tasks
    ]


def _title(stage: Stage) -> Content:
    return Content.assemble((stage.name, "bold"), (f"  {stage.closed}/{len(stage.tasks)}", "dim"))


def full(stages: Sequence[Stage]) -> Content:
    return Content("\n").join(
        line for stage in stages for line in (_title(stage), *_lines(stage.tasks))
    )


def brief(stages: Sequence[Stage]) -> Content:
    """For over the composer: the stage being worked on."""
    head = Content.assemble(("To-do ", "bold $secondary"), (progress(stages), "dim"))
    if not is_open(stages):
        return Content.assemble(head, ("  all done", "$success"))
    stage, shown, more = window(stages)
    if len(stages) > 1:
        head = Content.assemble(head, (f"  {stage.name}", "dim"))
    rest = [Content.styled(f"  … {more} more", "dim")] if more else []
    return Content("\n").join([head, *_lines(shown), *rest])
