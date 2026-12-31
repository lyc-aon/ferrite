"""Everything that has to pass before a change goes out, in about ten seconds.

uv run python scripts/check.py        # says only what is wrong
uv run python scripts/check.py --fix  # tidies imports and layout first
"""

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent.parent
CHECKS = {
    "lint": ["ruff", "check", "--quiet"],
    "format": ["ruff", "format", "--check", "--quiet"],
    "types": ["pyright"],
    "tests": ["pytest", "--quiet", "--tb=short"],
}
FIXES = (["ruff", "check", "--fix-only", "--quiet"], ["ruff", "format", "--quiet"])


def run(command: list[str]) -> tuple[bool, str, float]:
    """Whether it passed, what it said, and how many seconds it took."""
    began = time.monotonic()
    done = subprocess.run(
        [sys.executable, "-m", *command],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return done.returncode == 0, done.stdout.strip(), time.monotonic() - began


def main() -> int:
    if "--fix" in sys.argv[1:]:
        for command in FIXES:
            run(command)
    with ThreadPoolExecutor() as pool:
        results = dict(zip(CHECKS, pool.map(run, CHECKS.values()), strict=True))
    for name, (passed, output, _) in results.items():
        if not passed:
            print(f"── {name}\n{output or 'Run it with --fix.'}\n")
    for name, (passed, _, seconds) in results.items():
        print(f"{'ok    ' if passed else 'FAILED'} {name:7}{seconds:5.1f} s")
    return 0 if all(passed for passed, _, _ in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
