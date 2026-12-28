"""Which tables get a chart in Tern, and which."""

import pytest

from ferrite.tern.charts import Chart, read, split


def table(*rows: str) -> str:
    head, *body = rows
    rule = "|" + "---|" * (head.count("|") + 1)
    return "".join(f"{line}\n" for line in (f"| {head} |", rule, *(f"| {row} |" for row in body)))


def chart(*rows: str) -> Chart:
    found = read(table(*rows))
    assert found
    return found


SHOPS = table("Shop | Total", "Oslo | 30,021", "Lima | 26,074", "Kyoto | 27,664")


def test_rows_to_compare_become_bars():
    assert read(SHOPS) == Chart(
        "bars", ("Oslo", "Lima", "Kyoto"), (("Total", (30021, 26074, 27664)),), ""
    )
    # Ranks, notes, marks and totals do not get in the way.
    ranked = chart(
        "Rank | Shop | Sales | Share | Note",
        "1 | **Oslo** | **$1.2M** | 50% | best",
        "2 | [Lima](https://lima.example) | $950K | 40% | fine",
        "3 | `Kyoto` | — | 5% | new",
        "4 | Rome | $240K | 5% | far",
        "| **Total** | $2.39M | 100% |",
    )
    assert ranked.labels == ("Oslo", "Lima", "Kyoto", "Rome")
    assert ranked.series == (("Sales", (1_200_000, 950_000, None, 240_000)),)
    assert ranked.unit == "$"


def test_a_league_table():
    league = chart(
        "Pos. | Team | Played | Won | Lost",
        *("1 | Reds | 9 | 7 | 2", "2 | Blues | 9 | 5 | 4", "3 | Greens | 9 | 3 | 6"),
    )
    assert league.labels == ("Reds", "Blues", "Greens")
    assert [name for name, _ in league.series] == ["Played", "Won", "Lost"]


def test_columns_that_belong_together_share_a_chart():
    both = chart("Shop | Before (ms) | After (ms)", "A | 12 | 9", "B | 800 | 7", "C | 11 | 10")
    assert [name for name, _ in both.series] == ["Before (ms)", "After (ms)"]
    assert both.unit == "ms"
    years = chart("Shop | Sales (2025) | Sales (2026)", "A | 12 | 9", "B | 8 | 7", "C | 11 | 10")
    assert len(years.series) == 2
    # Shares and changes are left to the table.
    budget = chart(
        "For | Planned ($) | Actual ($) | Difference ($, actual − planned) | Share",
        *(
            "Rent | 900 | 900 | 0 | 50%",
            "Food | 400 | 450 | +50 | 30%",
            "Fun | 90 | 60 | −30 | 20%",
        ),
    )
    assert [name for name, _ in budget.series] == ["Planned ($)", "Actual ($)"]
    unsigned = chart(
        "For | Planned | Actual | Difference", "A | 9 | 8 | 1", "B | 7 | 9 | -2", "C | 5 | 5 | 0"
    )
    assert [name for name, _ in unsigned.series] == ["Planned", "Actual"]
    assert (
        chart("Shop | Share | Last year", "A | 5% | 9%", "B | 8% | 7%", "C | 9% | 1%").unit == "%"
    )


@pytest.mark.parametrize(
    "labels",
    [
        "2019 2020 2021 2022 2023",
        "Jan Feb Mar Apr May",
        "January 2026,February 2026,March 2026,April 2026,May 2026",
        "2026-01 2026-02 2026-03 2026-04 2026-05",
        "2026-02-27 2026-02-28 2026-03-01 2026-03-02 2026-03-03",
        "Q3 2025,Q4 2025,Q1 2026,Q2 2026,Q3 2026",
        "Mon Tue Wed Thu Fri",
        "09:00 10:00 11:00 12:00 13:00",
        "Week 1,Week 2,Week 3,Week 4,Week 5",
    ],
)
def test_what_follows_in_time_becomes_a_line(labels: str):
    names = labels.split("," if "," in labels else " ")
    rows = [f"{name} | {value}" for name, value in zip(names, (3, -5, 4, 8, 6), strict=True)]
    line = chart("When | Sales", *rows)
    assert (line.kind, line.labels) == ("line", tuple(names))
    # Time runs to the right, also if the latest comes first.
    assert chart("When | Sales", *rows[::-1]) == line


def test_uneven_or_mixed_steps_are_no_line():
    values = "Users | Time", "1 | 3 s", "10 | 4 s", "100 | 9 s", "1000 | 40 s", "10000 | 90 s"
    assert chart(*values).kind == "bars"
    months = "Month | Sales", "Feb | 9", "Apr | 8", "Mar | 7", "Jun | 6", "May | 5"
    assert chart(*months).kind == "bars"


@pytest.mark.parametrize(
    "rows",
    [
        ("Shop | Total", "Oslo | 3", "Lima | 4"),
        ("Shop | City", "A | Oslo", "B | Lima", "C | Kyoto"),
        ("Shop | Total", "A | 3", "A | 4", "B | 5"),
        ("Shop | Total", "A | 3", "B | 3", "C | 3"),
        ("Shop | Change", "A | +3%", "B | -4%", "C | +5%"),
        ("Drink | Cup (ml) | Caffeine (mg)", "A | 30 | 63", "B | 60 | 126", "C | 240 | 90"),
        ("Shop | Visits | Staff", "A | 1200 | 3", "B | 900 | 4", "C | 1500 | 5"),
        ("Shop | Size", "A | 3 MB", "B | 4 GB", "C | 5 MB"),
        ("Shop | Score", "A | 3/5", "B | 4/5", "C | 5/5"),
        ("Language | Year", "Python | 1991", "Rust | 2015", "Go | 2009"),
        ("Name | Role | City | Age", "A | x | y | 30", "B | x | y | 40", "C | x | y | 50"),
        (
            "Planet | Moons | Day (h) | Width (km)",
            "A | 1 | 24 | 9",
            "B | 2 | 25 | 8",
            "C | 0 | 9 | 7",
        ),
        (
            "Planet | Moons | Day (Earth hours) | Width (km)",
            *("Mars | 2 | 24.6 | 6,779", "Saturn | 293 | 10.7 | 116,460", "Uranus | 29 | 17 | 9"),
        ),
        ("Shop | Total", *(f"{i}a | {i}" for i in range(30))),
        ("Shop | Total", "A | 3", "B", "C | 5"),
        ("Total", "3", "4", "5"),
    ],
)
def test_other_tables_stay_tables(rows: tuple[str, ...]):
    assert read(table(*rows)) is None


def test_a_chart_goes_under_its_table():
    text = f"See:\n\n{SHOPS}\nAnd so on.\n\n{SHOPS}"
    parts = list(split(text, complete=True))
    assert "".join(part for part, _ in parts) == text
    assert [bool(found) for _, found in parts] == [True, True]
    assert parts[0][0].endswith("27,664 |\n")
    # While it is being written, what is there already stays as it is.
    seen: list[tuple[str, Chart | None]] = []
    for end in range(len(text)):
        now = list(split(text[:end], complete=False))
        assert "".join(part for part, _ in now) == text[:end]
        assert [part for part in seen if part[1]] == now[: len([p for p in seen if p[1]])]
        seen = now
    assert [bool(found) for _, found in seen] == [True, False]


def test_dollars_in_a_table_are_no_math():
    prices = table("Shop | Before ($) | After ($)", "A | $5 | 6", "B | \\$5 | $x^2$", "C | 1 | 2")
    [(text, _)] = split(f"{prices}\nIt was $5.", complete=True)
    assert "| Before (\\$) | After (\\$) |" in text
    assert "| A | \\$5 | 6 |" in text
    assert "| B | \\$5 | $x^2$ |" in text
    assert text.endswith("It was $5.")


def test_only_tables_of_the_text_itself_count():
    for before, after in (
        ("```\n", "```\n"),
        ("````md\n```\n", "```\n````\n"),
        (":::tip\n", ":::\n"),
    ):
        text = f"{before}{SHOPS}{after}"
        assert list(split(text, complete=True)) == [(text, None)]
        [(_, found)] = split(f"{text}\n{SHOPS}", complete=True)
        assert found
    assert not list(split("", complete=True))
