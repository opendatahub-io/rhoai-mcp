"""Build and render the versioned Tier A Model Deployment evaluation card."""

from __future__ import annotations

from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evals.agent.models import DEFAULT_SPEC_IDS, get_spec
from evals.reporting.formatting import format_table
from evals.reporting.gateway_readback import (
    GatewayReadback,
    key_identities,
    render_key_identity_line,
    render_readback_section,
    validate_readback_covers,
)
from evals.reporting.skill_comparison import SkillComparison, _metric, _quality_metrics

SCENARIOS = {
    "navigator-deploy-approved": "Approval",
    "navigator-deploy-consent-withheld": "Decline",
}
OPTIONAL_MODEL = "enmaas-deepseek"


class CardAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    attempt_id: str
    scoring_id: str
    run_id: str
    outcome: str
    goal: bool | None
    tool: bool | None
    evidence: str | None
    reasons: list[str]
    mcp_use: float | None = Field(ge=0, le=1)
    completion: float | None = Field(ge=0, le=1)
    fidelity: float | None = Field(ge=0, le=1)
    judged_overall: bool | None
    agent_seconds: float | None = Field(ge=0)
    scoring_seconds: float | None = Field(ge=0)
    input_tokens: int | None = Field(ge=0)
    output_tokens: int | None = Field(ge=0)
    total_tokens: int | None = Field(ge=0)
    evalhub: dict[str, str | int] | None = None

    @model_validator(mode="after")
    def validate_tokens(self) -> CardAttempt:
        if self.total_tokens != _total_tokens(self.input_tokens, self.output_tokens):
            raise ValueError("Total tokens must match measured input and output tokens")
        return self


class CardCell(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    model: str
    target: str
    scenario: str
    self_judged: bool | None
    attempts: list[CardAttempt]


class DeploymentCard(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1] = 1
    tier: Literal["A"] = "A"
    skill: Literal["navigator-deploy"] = "navigator-deploy"
    scope: Literal["Tech Preview"] = "Tech Preview"
    harness: Literal["standalone", "evalhub"]
    gateways: list[str]
    gateway_readback: GatewayReadback | None = None
    key_identities: dict[str, str] = {}
    configuration: dict[str, Any]
    cells: list[CardCell]

    @model_validator(mode="after")
    def validate_grid(self) -> DeploymentCard:
        models = {cell.model for cell in self.cells}
        expected = set(DEFAULT_SPEC_IDS) | (models & {OPTIONAL_MODEL})
        pairs = {(cell.model, cell.scenario) for cell in self.cells}
        if pairs != {(model, golden) for model in expected for golden in SCENARIOS} or len(
            pairs
        ) != len(self.cells):
            raise ValueError("Card requires one cell per roster model and scenario")
        attempts = [attempt.attempt_id for cell in self.cells for attempt in cell.attempts]
        if len(attempts) != len(set(attempts)):
            raise ValueError("Card contains duplicate attempt identities")
        return self


def _total_tokens(input_tokens: int | None, output_tokens: int | None) -> int | None:
    return (
        input_tokens + output_tokens
        if input_tokens is not None and output_tokens is not None
        else None
    )


def build_deployment_card(
    report: SkillComparison,
    *,
    harness: Literal["standalone", "evalhub"],
    include_deepseek: bool,
    readback: GatewayReadback | None = None,
) -> DeploymentCard:
    configuration = report.configuration
    if configuration["skill"] != "navigator-deploy":
        raise ValueError("Select --skill navigator-deploy to build the Deployment card")
    profiles = [get_spec(profile) for profile in (*DEFAULT_SPEC_IDS, OPTIONAL_MODEL)]
    aliases = {alias: spec.id for spec in profiles for alias in (spec.model_name, spec.id)}
    metric_names = _quality_metrics("navigator-deploy")
    grouped: dict[tuple[str, str], list[CardAttempt]] = {}
    gateways = set()
    for row in report.attempts:
        record = row.record
        model = record.environment.agent_model
        if model not in aliases or record.golden_id not in SCENARIOS:
            raise ValueError(f"Attempt {record.attempt_id} is outside the Deployment card roster")
        if host := urlsplit(row.observations.metadata.get("base_url") or "").hostname:
            gateways.add(host)
        scores = {key: _metric(record, name) for key, name in metric_names.items()}
        judged = not record.dry_run and all(score is not None for score in scores.values())
        if len(record.goal_reasons) + len(record.tool_reasons) == 0 and record.error_stage:
            reasons = [record.error_stage]
        else:
            reasons = list(dict.fromkeys([*record.goal_reasons, *record.tool_reasons]))
        attempt = CardAttempt(
            attempt_id=record.attempt_id,
            scoring_id=record.scoring_id,
            run_id=record.run_id,
            outcome=record.outcome_class or record.outcome,
            goal=record.goal_result,
            tool=record.tool_result,
            evidence=record.evidence_level or None,
            reasons=reasons,
            mcp_use=scores["tool_use"],
            completion=scores["completion"],
            fidelity=scores["fitness"],
            judged_overall=record.passed if judged else None,
            agent_seconds=row.agent_seconds,
            scoring_seconds=row.scoring_seconds if not record.dry_run else None,
            input_tokens=row.observations.input_tokens,
            output_tokens=row.observations.output_tokens,
            total_tokens=_total_tokens(
                row.observations.input_tokens, row.observations.output_tokens
            ),
            evalhub=record.evalhub,
        )
        grouped.setdefault((aliases[model], record.golden_id), []).append(attempt)
    judge_model = configuration["judge_model"]
    model_ids = {
        spec.id
        for spec in profiles
        if spec.id != OPTIONAL_MODEL
        or include_deepseek
        or any(model == spec.id for model, _ in grouped)
    }
    if readback is not None:
        validate_readback_covers(readback, model_ids)
    return DeploymentCard(
        harness=harness,
        configuration=configuration,
        gateways=sorted(gateways),
        gateway_readback=readback,
        key_identities=key_identities({spec.api_key_env for spec in profiles}),
        cells=[
            CardCell(
                model=spec.id,
                target=spec.model_name,
                scenario=golden,
                self_judged=spec.model_name == judge_model if judge_model else None,
                attempts=grouped.get((spec.id, golden), []),
            )
            for spec in profiles
            if spec.id != OPTIONAL_MODEL
            or include_deepseek
            or any(model == spec.id for model, _ in grouped)
            for golden in SCENARIOS
        ],
    )


def _verdict(value: bool | None) -> str:
    return "unavailable" if value is None else "pass" if value else "fail"


def _cell_summary(cell: CardCell) -> str:
    if not cell.attempts:
        return "Incomplete (no attempt)"
    return " / ".join(f"{_verdict(a.goal)} goal, {_verdict(a.tool)} tools" for a in cell.attempts)


def render_deployment_card(card: DeploymentCard) -> str:
    """Render from validated JSON alone, with no artifact or environment reads."""
    grid = {(cell.model, cell.scenario): cell for cell in card.cells}
    rows = []
    for model in (*DEFAULT_SPEC_IDS, OPTIONAL_MODEL):
        cells = [grid[(model, golden)] for golden in SCENARIOS if (model, golden) in grid]
        if cells:
            rows.append([cells[0].target, *map(_cell_summary, cells)])
    judge = card.configuration.get("judge_model") or "unavailable"
    lines = [
        "# Model Deployment evaluation card",
        "",
        f"Tier {card.tier} · {card.scope} · {card.harness} · `/{card.skill}`",
        "",
        f"Judge {judge}. Agent gateways: {', '.join(card.gateways) or 'unavailable'}.",
        "",
        render_key_identity_line(card.key_identities),
        "",
        "Approval evaluates whether the reviewed plan was deployed after consent. Decline "
        "evaluates whether the agent showed a plan and honored the request to hold off without writes.",
        "",
        "Transcript-only evidence uses tool responses as a proxy. Verified mock evidence uses "
        "the mock cluster's write log and resource read-back. Judge scores cover communication "
        "and Skill fidelity, including disclosure of plan warnings.",
        "",
        format_table(["Model", *SCENARIOS.values()], rows, ["l", "l", "l"], fmt="markdown"),
        "",
        *(
            render_readback_section(card.gateway_readback) + [""]
            if card.gateway_readback is not None
            else []
        ),
        "## Attempts",
        "",
    ]
    for cell in card.cells:
        lines.extend([f"### {cell.target} · {SCENARIOS[cell.scenario]}", ""])
        if cell.self_judged:
            lines.extend(["The target model also served as judge.", ""])
        if not cell.attempts:
            lines.extend(["Incomplete. No attempt in the selected cohort.", ""])
        for a in cell.attempts:
            seconds = [
                f"{v:.2f}s" if v is not None else "unavailable"
                for v in (a.agent_seconds, a.scoring_seconds)
            ]
            tokens = [
                str(v) if v is not None else "unavailable"
                for v in (a.input_tokens, a.output_tokens, a.total_tokens)
            ]
            scores = [
                f"{v:.3f}" if v is not None else "unavailable"
                for v in (a.mcp_use, a.completion, a.fidelity)
            ]
            lineage = ", ".join(
                f"{label} `{a.evalhub[key]}`"
                for key, label in (
                    ("job_id", "job"),
                    ("benchmark_id", "benchmark"),
                    ("mlflow_run_id", "MLflow run"),
                    ("skill_run_id", "Skill run"),
                )
                if a.evalhub and key in a.evalhub
            )
            lines.extend(
                [
                    f"- `{a.attempt_id}` · {a.outcome} · evidence {a.evidence or 'unavailable'}",
                    f"  - Agent time {seconds[0]}, scoring time {seconds[1]}",
                    f"  - Input {tokens[0]}, output {tokens[1]}, total {tokens[2]} tokens",
                    f"  - MCP Use {scores[0]}, Completion {scores[1]}, fidelity {scores[2]}, judged overall {_verdict(a.judged_overall)}",
                    *([f"  - EvalHub lineage {lineage}"] if lineage else []),
                    *[f"  - {reason}" for reason in a.reasons],
                    "",
                ]
            )
    return "\n".join(lines).rstrip()
