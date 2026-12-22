"""CLI for eval result reporting.

Provides summary, compare, and trend subcommands for viewing eval results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

from evals.reporting.comparison import provider_comparison_report
from evals.reporting.formatting import format_summary
from evals.reporting.reader import load_records
from evals.reporting.trending import score_trend_report

if TYPE_CHECKING:
    from collections.abc import Iterable


def _write_output(path: Path, output: str, inputs: Iterable[Path]) -> None:
    resolved = path.resolve()
    if any(resolved == source.resolve() for source in inputs):
        raise ValueError("Output must not overwrite comparison inputs")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output + "\n", encoding="utf-8")


def _add_common_args(parser: argparse.ArgumentParser, *, json_output: bool = False) -> None:
    """Add common arguments to a subparser."""
    parser.add_argument(
        "--format",
        choices=["terminal", "markdown", "json"] if json_output else ["terminal", "markdown"],
        default="terminal",
        help="Output format (default: terminal)",
    )
    parser.add_argument(
        "--file",
        default=None,
        help="Path to eval_history.jsonl (default: evals/results/eval_history.jsonl)",
    )


def main(argv: list[str] | None = None) -> None:
    """Entry point for eval reporting CLI."""
    parser = argparse.ArgumentParser(
        prog="evals.reporting",
        description="RHOAI MCP eval result reporting",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # summary subcommand
    summary_parser = subparsers.add_parser(
        "summary",
        help="Show latest eval run summary",
    )
    summary_parser.add_argument("--run-id", default=None, help="Specific run ID to show")
    _add_common_args(summary_parser)

    # compare subcommand
    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare eval scores across providers/models",
    )
    compare_parser.add_argument("--scenario", default=None, help="Filter by scenario name")
    compare_parser.add_argument(
        "--skill",
        choices=["navigator", "navigator-deploy"],
        default="navigator",
        help="Skill to compare (default: navigator)",
    )
    compare_parser.add_argument(
        "--last",
        type=int,
        default=10,
        help="Use last N attempts per model/golden for skill comparisons (default: 10)",
    )
    selection = compare_parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--cohort", type=Path, help="Frozen sweep JSON containing records and frozen_configuration"
    )
    selection.add_argument(
        "--run-id",
        action="append",
        dest="run_ids",
        help="Original run ID; repeat for all models in the selected sweep",
    )
    selection.add_argument(
        "--download-root",
        action="append",
        type=Path,
        help="A downloaded EvalHub MLflow run directory; repeat for all selected jobs. "
        "Mutually exclusive with --run-id and --cohort.",
    )
    compare_parser.add_argument(
        "--artifacts-root",
        type=Path,
        help="Portable artifact root containing original run/attempt directories",
    )
    compare_parser.add_argument(
        "--scoring",
        choices=["original", "latest"],
        default="original",
        help="Choose the original or latest scoring for each attempt (default: original)",
    )
    compare_parser.add_argument(
        "--concurrent",
        action="store_true",
        help="Record that attempts ran concurrently, so timing is descriptive",
    )
    compare_parser.add_argument("--output", type=Path, help="Write the comparison to this path")
    compare_parser.add_argument(
        "--card", action="store_true", help="Build the selected Skill's evaluation card"
    )
    compare_parser.add_argument(
        "--include-deepseek",
        action="store_true",
        help="Expect a DeepSeek row in the evaluation card",
    )
    compare_parser.add_argument(
        "--readback",
        type=Path,
        help="EnMaaS owner read-back YAML for the card (payload processor, "
        "translation setting, per-model provider/served model/apiFormat)",
    )
    _add_common_args(compare_parser, json_output=True)

    render_parser = subparsers.add_parser(
        "render-card", help="Render Markdown from saved card JSON"
    )
    render_parser.add_argument("card", type=Path)
    render_parser.add_argument("--output", type=Path)

    # trend subcommand
    trend_parser = subparsers.add_parser(
        "trend",
        help="Show eval score trends over time",
    )
    trend_parser.add_argument("--scenario", default=None, help="Filter by scenario name")
    trend_parser.add_argument(
        "--provider",
        default=None,
        help="Filter by provider/model (e.g. 'openai/gpt-4o')",
    )
    trend_parser.add_argument(
        "--last",
        type=int,
        default=20,
        help="Show last N records (default: 20)",
    )
    _add_common_args(trend_parser)

    args = parser.parse_args(argv)
    if args.command == "render-card":
        from evals.reporting.deployment_card import DeploymentCard, render_deployment_card
        from evals.reporting.recommendation_card import (
            RecommendationCard,
            render_recommendation_card,
        )

        try:
            payload = args.card.read_bytes()
            data = json.loads(payload)
            if not isinstance(data, dict):
                raise ValueError("Card JSON must be an object")
            skill = data.get("skill")
            if skill == "navigator-deploy":
                output = render_deployment_card(DeploymentCard.model_validate_json(payload))
            elif skill == "navigator":
                output = render_recommendation_card(RecommendationCard.model_validate_json(payload))
            else:
                raise ValueError(f"Unsupported card skill: {skill!r}")
            if args.output:
                _write_output(args.output, output, [args.card])
            else:
                print(output)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    if args.command == "compare" and args.file and (args.cohort or args.download_root):
        parser.error("Choose --file, --cohort, or --download-root")
    if args.command == "compare" and args.download_root and args.artifacts_root:
        parser.error("--download-root already resolves local artifact paths")
    records = (
        []
        if args.command == "compare" and (args.cohort or args.download_root)
        else load_records(args.file)
    )

    if args.command == "summary":
        output = format_summary(records, run_id=args.run_id, fmt=args.format)
    elif args.command == "compare":
        try:
            inputs = {
                path for path in (args.cohort, Path(args.file) if args.file else None) if path
            }
            if args.download_root:
                from evals.reporting.evalhub_downloads import load_downloaded_records

                records = load_downloaded_records(args.download_root, input_paths=inputs)
                args.run_ids = sorted({r.run_id for r in records if r.skill == args.skill})
            comparison_options = {
                "scenario": args.scenario,
                "last_n": args.last,
                "run_ids": args.run_ids,
                "artifacts_root": args.artifacts_root,
                "scoring": args.scoring,
                "concurrent": args.concurrent,
                "skill": args.skill,
            }
            if args.card:
                from evals.reporting.deployment_card import (
                    build_deployment_card,
                    render_deployment_card,
                )
                from evals.reporting.recommendation_card import (
                    build_recommendation_card,
                    render_recommendation_card,
                )
                from evals.reporting.skill_comparison import build_skill_comparison, load_cohort

                if args.scenario:
                    raise ValueError("A Skill card requires both scenarios")
                report = build_skill_comparison(
                    records,
                    cohort=load_cohort(args.cohort) if args.cohort else None,
                    require_balance=False,
                    include_checks_only=True,
                    input_paths=inputs,
                    **comparison_options,
                )
                build_card, render_card = (
                    (build_deployment_card, render_deployment_card)
                    if args.skill == "navigator-deploy"
                    else (build_recommendation_card, render_recommendation_card)
                )
                readback = None
                if args.readback:
                    import yaml
                    from pydantic import ValidationError

                    from evals.reporting.gateway_readback import load_readback

                    try:
                        readback = load_readback(args.readback)
                        inputs.add(args.readback)
                    except (ValidationError, yaml.YAMLError) as exc:
                        raise ValueError(str(exc)) from exc
                card = build_card(
                    report,
                    harness="evalhub" if args.download_root else "standalone",
                    include_deepseek=args.include_deepseek,
                    readback=readback,
                )
                output = (
                    card.model_dump_json(indent=2) if args.format == "json" else render_card(card)
                )
            else:
                output = provider_comparison_report(
                    records,
                    fmt=args.format,
                    cohort_path=args.cohort,
                    input_paths=inputs,
                    **comparison_options,
                )
            if args.output:
                from evals.reporting.reader import DEFAULT_RESULTS_PATH

                if args.output.resolve() == DEFAULT_RESULTS_PATH.resolve():
                    parser.error("Output must not overwrite eval history")
                _write_output(args.output, output, inputs)
                return
        except (ValueError, OSError, KeyError, TypeError) as exc:
            parser.error(str(exc))
    else:  # trend
        output = score_trend_report(
            records,
            scenario=args.scenario,
            provider=args.provider,
            last_n=args.last,
            fmt=args.format,
        )

    print(output)


if __name__ == "__main__":
    main()
