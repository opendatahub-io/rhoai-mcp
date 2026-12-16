"""Per-model pre-flight over the FULL harness stack (RHAI-152086, T2 of the RHAI-150296 rework).

The Evaluation-Card strategy (RHAISTRAT-2993) requires every model to pass a
pre-flight before it earns eval rows: single, parallel and forced tool calls,
tool-result turns, and usage fields. A model failing any gating check is
"not evaluable" — excluded from rows with the cause listed — so stack problems
surface before scenario budget is spent.

Design (per review feedback on the first draft): the probe exercises the
**entire harness** — ``run_conversation`` from :mod:`evals.agent.runner`, which
builds the real agent (pydantic-ai + ``AgentModelSpec.build()``) against the
real MCP toolset over a stdio ``rhoai-mcp --mock-cluster`` subprocess with the
Skills catalog — the underlying fabric of all rhoai-mcp evals. Breaking issues
anywhere in the stack (model construction, translation, tool schemas, the stdio
pipe, the server itself) fail here with a cause, before any rows are spent.

The scenarios encode the closed LCS-path campaign's failure modes:

- **Tool-result round trip** (gating): thinking models attach provider
  signatures to tool calls and reject replay without them; payload-normalizing
  translation layers break multi-turn tool conversations. The scenario drives
  a model → MCP tool → result → final-answer loop through the same
  reconstruction the evals use, so the exact failure mode that breaks evals
  fails the pre-flight.
- **Parallel tool calls** (gating when exercised): consumers that key streamed
  calls by index merge parallel calls into corrupted arguments; that surfaces
  here as a failed tool call. A model issuing one call is informational
  (behavior, not stack breakage).

Probe prompts are deliberately neutral cluster queries (no model-selection or
deployment language) so they exercise tools without matching a Skill's
description.

Token usage is not exposed by ``ConversationResult`` (it flows through the
eval recorder — T4's scope); extending the runner is coordinated follow-up,
not a pre-flight dependency.

CLI::

    uv run --group skill-eval python -m evals.agent.preflight --models enmaas-glm
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from dataclasses import dataclass, field
from typing import Any

from evals.agent.models import SPECS, AgentModelSpec, ModelSpecError
from evals.agent.runner import OUTCOME_EVALUATED, run_conversation
from evals.agent.transcript import ToolCallRecord

BASIC_PROMPT = "Reply with the single word: OK"
ROUNDTRIP_PROMPT = (
    "Use the cluster exploration tools to list the data science projects on this "
    "cluster, then reply with only the project names."
)
PARALLEL_PROMPT = (
    "Use the tools to list both the data science projects and the serving runtimes "
    "on this cluster, then reply with a one-line summary of each."
)


@dataclass
class CheckResult:
    """One pre-flight check outcome."""

    name: str
    status: str  # "pass" | "fail" | "info" | "skipped"
    detail: str = ""


@dataclass
class PreflightReport:
    """Verdict for one model spec."""

    spec: AgentModelSpec
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        return "not_evaluable" if any(c.status == "fail" for c in self.checks) else "evaluable"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.spec.id,
            "model_name": self.spec.model_name,
            "api": self.spec.api,
            "verdict": self.verdict,
            "checks": [dataclasses.asdict(c) for c in self.checks],
        }


@dataclass
class ScenarioOutcome:
    """What one probe scenario produced, extracted from ConversationResult."""

    outcome: str = OUTCOME_EVALUATED
    error: str | None = None
    error_stage: str | None = None
    final_output: str = ""
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    elapsed_s: float = 0.0


async def _run_scenario(spec: AgentModelSpec, prompt: str, run_id: str) -> ScenarioOutcome:
    """Run one probe conversation over the full harness; never raises."""
    try:
        result = await run_conversation(spec, [prompt], run_id=run_id)
        return ScenarioOutcome(
            outcome=result.outcome,
            error=result.error,
            error_stage=result.error_stage,
            final_output=result.final_output,
            tool_calls=result.transcript().mcp_tool_calls,
            elapsed_s=result.elapsed_s,
        )
    except Exception as exc:
        return ScenarioOutcome(error=str(exc), error_stage="run_scenario")


def _successful_calls(o: ScenarioOutcome) -> list[ToolCallRecord]:
    return [c for c in o.tool_calls if c.outcome == "success"]


def check_basic_completion(o: ScenarioOutcome) -> CheckResult:
    """A plain conversation must be evaluated and produce output.

    This boot-exercises the whole stack — the model, the translation path, the
    stdio rhoai-mcp subprocess and the tool schema fetch — even though the
    prompt needs no tools.
    """
    if o.error:
        return CheckResult("basic_completion", "fail", f"[{o.error_stage or 'unknown'}] {o.error}")
    if o.outcome != OUTCOME_EVALUATED:
        return CheckResult("basic_completion", "fail", f"outcome={o.outcome}")
    if not o.final_output:
        return CheckResult("basic_completion", "fail", "empty response")
    return CheckResult("basic_completion", "pass", f"output={o.final_output[:40]!r}")


def check_tool_result_roundtrip(o: ScenarioOutcome) -> CheckResult:
    """The agent must complete a tool call -> MCP result -> final-answer loop.

    This is the multi-turn tool-replay probe (the thought_signature failure
    mode) at the harness's own integration point, through the same stdio
    rhoai-mcp toolset the evals use.
    """
    if o.error:
        return CheckResult(
            "tool_result_roundtrip", "fail", f"[{o.error_stage or 'unknown'}] {o.error}"
        )
    if o.outcome != OUTCOME_EVALUATED:
        return CheckResult("tool_result_roundtrip", "fail", f"outcome={o.outcome}")
    successful = _successful_calls(o)
    if not successful:
        names = sorted({c.name for c in o.tool_calls}) or ["<none>"]
        failed = [c for c in o.tool_calls if c.outcome != "success"]
        detail = f"no successful MCP tool call (calls: {names}"
        if failed:
            detail += (
                f"; failed: {[(c.name, c.error or c.result_text or c.outcome) for c in failed][:3]}"
            )
        return CheckResult("tool_result_roundtrip", "fail", detail + ")")
    if not o.final_output:
        return CheckResult("tool_result_roundtrip", "fail", "no final output after the tool turn")
    return CheckResult(
        "tool_result_roundtrip",
        "pass",
        f"{len(successful)} tool call(s) round-tripped via {sorted({c.name for c in successful})}",
    )


def check_parallel_tool_calls(o: ScenarioOutcome) -> CheckResult:
    """Two distinct tools must succeed; merged-argument corruption fails here."""
    if o.error:
        return CheckResult(
            "parallel_tool_calls", "fail", f"[{o.error_stage or 'unknown'}] {o.error}"
        )
    if o.outcome != OUTCOME_EVALUATED:
        return CheckResult("parallel_tool_calls", "fail", f"outcome={o.outcome}")
    by_turn: dict[int, list[ToolCallRecord]] = {}
    for c in o.tool_calls:
        by_turn.setdefault(c.turn_index, []).append(c)
    for turn, calls in sorted(by_turn.items()):
        if len(calls) >= 2:
            non_success = [c for c in calls if c.outcome != "success"]
            if non_success:
                failed_names = sorted({c.name for c in non_success})
                return CheckResult(
                    "parallel_tool_calls",
                    "fail",
                    f"parallel batch at turn {turn} had non-success call(s): {failed_names}",
                )
    successful = _successful_calls(o)
    names = {c.name for c in successful}
    if len(names) >= 2:
        return CheckResult("parallel_tool_calls", "pass", f"tools called: {sorted(names)}")
    if len(names) == 1:
        return CheckResult(
            "parallel_tool_calls",
            "info",
            f"single tool called ({sorted(names)[0]}) — parallel path not exercised",
        )
    return CheckResult("parallel_tool_calls", "fail", "no successful tool call")


async def preflight_spec(spec: AgentModelSpec) -> PreflightReport:
    """Run the full check battery against one model spec over the real harness."""
    try:
        spec.api_key  # noqa: B018 - property access resolves and validates the credential
    except ModelSpecError as e:
        return PreflightReport(spec, [CheckResult("credentials", "fail", str(e))])

    run_id = f"preflight-{spec.id}"
    report = PreflightReport(spec)
    basic = await _run_scenario(spec, BASIC_PROMPT, run_id)
    report.checks.append(check_basic_completion(basic))
    report.checks.append(
        check_tool_result_roundtrip(await _run_scenario(spec, ROUNDTRIP_PROMPT, run_id))
    )
    report.checks.append(
        check_parallel_tool_calls(await _run_scenario(spec, PARALLEL_PROMPT, run_id))
    )
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry: run pre-flights, print JSON, exit non-zero on not-evaluable."""
    parser = argparse.ArgumentParser(prog="evals.agent.preflight")
    parser.add_argument(
        "--models",
        default="",
        help="comma-separated spec ids (default: the full roster)",
    )
    args = parser.parse_args(argv)

    ids = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [i for i in ids if i not in SPECS]
    if unknown:
        known = ", ".join(sorted(SPECS))
        print(f"error: unknown model id(s): {unknown}; known: {known}", file=sys.stderr)
        return 1
    specs = [SPECS[i] for i in ids] if ids else list(SPECS.values())

    async def _run() -> list[PreflightReport]:
        return [await preflight_spec(spec) for spec in specs]

    reports = asyncio.run(_run())
    print(json.dumps({"reports": [r.to_dict() for r in reports]}, indent=2))

    failed = [r.spec.id for r in reports if r.verdict == "not_evaluable"]
    if failed:
        print(f"not evaluable: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
