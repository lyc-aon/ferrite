"""Numbers and paths in few characters, as both interfaces show them."""

from pathlib import Path


def tokens(count: int) -> str:
    if count < 1000:
        return str(count)
    return f"{count / 1000:.1f}k" if count < 10_000 else f"{count // 1000}k"


def short_age(seconds: float) -> str:
    minutes = int(seconds) // 60
    if minutes < 1:
        return "now"
    if minutes < 60:
        return f"{minutes}m"
    return f"{minutes // 60}h" if minutes < 1440 else f"{minutes // 1440}d"


def short_size(size: int) -> str:
    return f"{size / 1e3:.1f}KB" if size < 1_000_000 else f"{size / 1e6:.1f}MB"


def short_path(path: Path) -> str:
    """The path with `~` for the home folder."""
    try:
        rest = path.relative_to(Path.home())
    except ValueError:
        return str(path)
    return "~" if rest == Path() else f"~/{rest}"
