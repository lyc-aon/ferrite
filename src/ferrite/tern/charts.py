"""Charts under the tables of a reply. They are drawn from the table itself, so the
numbers cannot differ. Where it is not clear what to draw, there is no chart."""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from itertools import pairwise
from statistics import median
from typing import Literal

from tern_sdk import Node, ui

_BARS = range(3, 21)
"""How many rows make a bar chart."""
_POINTS = range(5, 101)
"""And a line, if they follow each other in time or the like."""
_SERIES = 5

_FENCE = re.compile(r" {0,3}(`{3,}|~{3,}|:{3,})")
_RULE = re.compile(r"\|(\s*:?-+:?\s*\|)+\s*")
_NUMBER = re.compile(
    r"[~≈]?\s*(?P<sign>[-+−]?)\s*(?P<currency>[$€£¥]?)\s*"
    r"(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(?P<unit>[%×°]|°?[^\W\d_]{1,8}(?:/[^\W\d_]{1,8})?)?"
)
_UNIT = re.compile(r"[$€£¥%×°]|°?[^\W\d_]{1,3}(?:/[^\W\d_]{1,4})?")
_SCALES = {
    **{"k": 1e3, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12},
    **{"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12},
}
_MISSING = {"", "-", "–", "—", "n/a", "N/A", "?"}
_RANKS = {"#", "rank", "no", "nr", "id", "pos", "place", "position"}
_TOTALS = {"total", "totals", "sum", "average", "avg", "mean", "median", "overall", "all"}
_CHANGES = {"difference", "diff", "change", "variance", "delta", "growth"}
_MONTHS = "january february march april may june july august september october november december"
_DAYS = "monday tuesday wednesday thursday friday saturday sunday"


@dataclass(frozen=True)
class Chart:
    kind: Literal["bars", "line"]
    labels: tuple[str, ...]
    series: tuple[tuple[str, tuple[float | None, ...]], ...]
    """The name and values of each."""
    unit: str

    def node(self, key: str) -> Node:
        return ui.chart(
            self.kind,
            key=key,
            labels=self.labels,
            series=[{"label": name, "values": values} for name, values in self.series],
            # A heading may have more in brackets than a unit.
            unit=self.unit if _UNIT.fullmatch(self.unit) else None,
        )


def split(markdown: str, *, complete: bool) -> Iterator[tuple[str, Chart | None]]:
    """The text for Tern in parts, each with the chart that goes under it. As
    text is added, only the last part changes."""
    lines = markdown.splitlines(keepends=True)
    start = row = 0
    fence = ""
    while row < len(lines):
        if found := _FENCE.match(lines[row]):
            mark = found[1]
            if not fence:
                fence = mark
            elif mark.startswith(fence) and not lines[row].strip(f" \n{mark[0]}"):
                fence = ""
        end = row
        if not fence and lines[row].startswith("|"):
            while end < len(lines) and lines[end].startswith("|"):
                lines[end] = _with_dollars(lines[end])
                end += 1
            # More of it may be on its way.
            if (end < len(lines) or complete) and (chart := read("".join(lines[row:end]))):
                yield "".join(lines[start:end]), chart
                start = end
        row = max(end, row + 1)
    if rest := "".join(lines[start:]):
        yield rest, None


def _with_dollars(row: str) -> str:
    """Tern takes what is between two dollar signs for math, even if they are in
    different cells, as with prices. In a cell of its own, math comes in pairs."""
    cells = re.split(r"(?<!\\)\|", row)
    return "|".join(
        re.sub(r"(?<!\\)\$", r"\\$", cell) if cell.count("$") % 2 else cell for cell in cells
    )


@lru_cache(256)
def read(table: str) -> Chart | None:
    """What to draw of a Markdown table, if anything."""
    head, rule, *body = table.splitlines() if table.count("\n") > 2 else ("", "")
    if not _RULE.fullmatch(rule):
        return None
    names = _cells(head)
    rows = [cells for cells in map(_cells, body) if len(cells) == len(names)]
    if len(rows) < len(body):
        return None
    # The first column says what each row is about.
    columns = [i for i, name in enumerate(names) if name.casefold().rstrip(".") not in _RANKS]
    if len(columns) < 2:
        return None
    label = columns[0]
    rows = [row for row in rows if row[label].casefold().split(" ")[0] not in _TOTALS]
    if len({row[label] for row in rows}) < len(rows):
        return None

    measures = [
        measure for i in columns[1:] if (measure := _measure(names[i], [row[i] for row in rows]))
    ]
    if len(columns) - 1 - len(measures) > len(measures):
        # These are notes on things.
        return None
    alike = _alike(measures)
    if all(len(set(measure.values)) == 1 for measure in alike):
        # Also if there are none.
        return None
    labels = tuple(row[label] for row in rows)
    series = tuple((measure.name, measure.values) for measure in alike)
    order = _order(labels)
    if order and len(rows) in _POINTS:
        # The latest may come first in a table.
        labels = labels[::order]
        series = tuple((name, values[::order]) for name, values in series)
        return Chart("line", labels, series, alike[0].unit)
    below = any(value < 0 for _, values in series for value in values if value is not None)
    if below or len(rows) not in _BARS:
        return None
    labels = tuple(label if len(label) <= 24 else f"{label[:23]}…" for label in labels)
    return Chart("bars", labels, series, alike[0].unit)


def _cells(line: str) -> list[str]:
    inner = line.strip().removeprefix("|").removesuffix("|")
    return [_plain(cell) for cell in re.split(r"(?<!\\)\|", inner)]


def _plain(text: str) -> str:
    """Without the marks of Markdown."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return re.sub(r"[*`\\]|~~|__", "", text).strip()


@dataclass(frozen=True)
class _Measure:
    """A column of numbers."""

    name: str
    values: tuple[float | None, ...]
    unit: str
    derived: bool
    """Whether these are shares or changes."""

    @property
    def size(self) -> float:
        return median(abs(value) for value in self.values if value is not None)


def _measure(name: str, cells: Sequence[str]) -> _Measure | None:
    values: list[float | None] = []
    units: set[str] = set()
    for cell in cells:
        if cell in _MISSING:
            values.append(None)
            continue
        found = _NUMBER.fullmatch(cell)
        if not found:
            return None
        value = float(found["number"].replace(",", ""))
        unit = found["unit"] or ""
        if unit in _SCALES:
            value *= _SCALES[unit]
            unit = ""
        values.append(-value if found["sign"] in ("-", "−") else value)
        units.add(f"{found['currency']}{unit}")
    known = [value for value in values if value is not None]
    if len(known) < _BARS.start or len(units) > 1:
        return None
    unit = units.pop()
    if not unit and all(value.is_integer() and 1500 <= value <= 2100 for value in known):
        # Years are no amounts.
        return None
    if not unit and (found := re.search(r"\(([^()\d,]+)[^()]*\)$", name)):
        unit = found[1]
    named = not _CHANGES.isdisjoint(re.findall(r"\w+", name.casefold()))
    derived = named or unit == "%" or any(cell.startswith("+") for cell in cells)
    return _Measure(name, tuple(values), unit, derived)


def _alike(measures: Sequence[_Measure]) -> list[_Measure]:
    """Those to draw: all but shares and changes of what comes first. None if
    they are different things, as nothing says which of them matters."""
    main = [m for i, m in enumerate(measures) if not i or not m.derived or measures[0].derived]
    if len({measure.unit for measure in main}) > 1 or len(main) > _SERIES:
        return []
    sizes = [measure.size for measure in main]
    if main and not main[0].unit and max(sizes) > 10 * min(sizes):
        return []
    return main


def _order(labels: Sequence[str]) -> Literal[1, -1] | None:
    """Whether the labels follow each other in even steps, or do so backwards."""
    places = [_place(label) for label in labels]
    steps = [b - a for a, b in pairwise(places) if a is not None and b is not None]
    if len(steps) < max(len(labels) - 1, 1):
        return None
    if steps[0] < 0:
        steps = [-step for step in steps]
        backwards = True
    else:
        backwards = False
    # Months differ in length.
    if min(steps) <= 0 or max(steps) > 1.2 * min(steps):
        return None
    return -1 if backwards else 1


def _place(label: str) -> float | None:
    """Where in time, or on a scale, a label belongs."""
    text = label.casefold()
    try:
        if found := re.fullmatch(r"(\d{4})-(\d\d)(?:-(\d\d))?", text):
            return date(int(found[1]), int(found[2]), int(found[3] or 1)).toordinal()
        if found := re.fullmatch(r"q([1-4])(?: (\d{4}))?", text):
            return date(int(found[2] or 2001), 3 * int(found[1]) - 2, 1).toordinal()
        if found := re.fullmatch(r"(\d\d?):(\d\d)", text):
            return 60 * int(found[1]) + int(found[2])
    except ValueError:
        return None
    if found := re.fullmatch(r"(?:(?:hour|day|week|month|year|round|step|run) )?(\d+)", text):
        return int(found[1])
    if found := re.fullmatch(r"([a-z]{3,9})\.?(?: (\d{4}))?", text):
        for number, month in enumerate(_MONTHS.split(), 1):
            if month.startswith(found[1]):
                return date(int(found[2] or 2001), number, 1).toordinal()
        for number, day in enumerate(_DAYS.split()):
            if day.startswith(found[1]):
                return number
    return None
