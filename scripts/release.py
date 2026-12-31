"""Makes what is on main the version that users get.

    uv run python scripts/release.py 0.4.0

The install command in the README follows the branch `stable`. This moves it to main, after
it checked everything once more, also on the oldest Python, and with the oldest and the
newest dependencies, as installing ferrite does not go by uv.lock. What is new has to be under
"Unreleased" in CHANGELOG.md. It pushes, so only run it when a release is wanted.
"""

import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).parent.parent
CHANGES = ROOT / "CHANGELOG.md"
VERSION = ROOT / "src/ferrite/__init__.py"
OLDEST = "3.12"
TOOLS = "pytest>=8.4,pytest-asyncio>=1.0,pytest-xdist>=3.8"


def run(*command: str) -> str:
    done = subprocess.run(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
    )
    if done.returncode:
        sys.exit(f"{done.stdout}\nFailed: {' '.join(command)}")
    return done.stdout.strip()


def numbers(version: str) -> tuple[int, ...]:
    return tuple(map(int, version.split(".")))


def main() -> None:
    if len(sys.argv) != 2 or not re.fullmatch(r"\d+\.\d+\.\d+", sys.argv[1]):
        sys.exit("Say which version, as in: uv run python scripts/release.py 0.4.0")
    new = sys.argv[1]
    source, changes = VERSION.read_text(), CHANGES.read_text()
    [old] = re.findall(r'__version__ = "(.+)"', source)
    if numbers(new) <= numbers(old):
        sys.exit(f"{new} is not newer than {old}.")
    if not re.search(r"^## Unreleased\n+- ", changes, re.MULTILINE):
        sys.exit("Say what is new under Unreleased in CHANGELOG.md first.")

    run("git", "fetch", "--tags", "origin")
    if run("git", "branch", "--show-current") != "main" or run("git", "status", "--porcelain"):
        sys.exit("This has to start on main, with everything committed.")
    if run("git", "rev-parse", "HEAD") != run("git", "rev-parse", "origin/main"):
        sys.exit("Here and on GitHub, main is not the same. Pull or push first.")

    print("Checking…")
    run(sys.executable, "scripts/check.py")
    for which in ("lowest-direct", "highest"):
        alone = ("--isolated", "--no-project", "--python", OLDEST, "--resolution", which)
        packages = ("--with-editable", ".", "--with", TOOLS)
        run("uv", "run", *alone, *packages, "pytest", "--quiet", "--tb=short")
    # As a user gets it: from git, with nothing that only lies around here.
    run("uvx", "--python", OLDEST, "--from", f"git+{ROOT.as_uri()}@main", "ferrite", "--version")

    VERSION.write_text(source.replace(f'"{old}"', f'"{new}"'))
    heading = f"## Unreleased\n\n## {new} · {date.today():%Y-%m-%d}"
    CHANGES.write_text(changes.replace("## Unreleased", heading, 1))
    run("git", "commit", "--quiet", "-m", f"Release {new}", str(VERSION), str(CHANGES))
    run("git", "tag", "-a", f"v{new}", "-m", f"ferrite {new}")
    run("git", "push", "--atomic", "origin", "main", f"v{new}", "main:stable")
    print(f"Released {new}.")


if __name__ == "__main__":
    main()
