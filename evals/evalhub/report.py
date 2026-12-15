"""Generate the EvalHub card and comparison from downloaded run directories."""

import os
import shlex
import subprocess
from pathlib import Path


def main() -> int:
    skill = os.environ["SKILL"]
    prefixes = {"navigator": "navigator", "navigator-deploy": "deployment"}
    if skill not in prefixes:
        raise SystemExit(f"Unsupported SKILL: {skill}")
    try:
        args = shlex.split(os.environ["REPORT_ARGS"])
    except ValueError as exc:
        raise SystemExit(f"Invalid REPORT_ARGS: {exc}") from None
    if not args:
        raise SystemExit("Set REPORT_ARGS to the selected --download-root arguments.")
    if os.environ.get("CONCURRENT") == "1":
        args.append("--concurrent")

    directory = Path(os.environ["REPORT_DIR"])
    prefix = prefixes[skill]
    card = str(directory / f"{prefix}-card.json")
    cli = ["uv", "run", "--group", "eval", "python", "-m", "evals.reporting.cli"]
    compare = [*cli, "compare", "--skill", skill, *args]
    extra = ["--include-deepseek"] if os.environ.get("INCLUDE_DEEPSEEK") == "1" else []
    commands = (
        [*compare, "--card", *extra, "--format", "json", "--output", card],
        [*cli, "render-card", card, "--output", str(directory / f"{prefix}-card.md")],
        [
            *compare,
            "--format",
            "markdown",
            "--output",
            str(directory / f"{prefix}-comparison.md"),
        ],
    )
    repo = Path(__file__).resolve().parents[2]
    for command in commands:
        result = subprocess.run(command, check=False, cwd=repo)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
