"""Deterministic Deployment verdicts reconstructed from saved attempts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator

from evals.agent.transcript import normalize_tool_name
from evals.skills.checks import (
    DEPLOYMENT_WRITE_TOOLS,
    deployment_review_error,
    required_deployment_tools,
)
from rhoai_mcp.domains import permissions

if TYPE_CHECKING:
    from mcp.types import Tool

    from evals.agent.transcript import AgentTranscript
    from evals.skills.checks import CheckReport
    from evals.skills.goldens import Golden

MUTATORS = (
    DEPLOYMENT_WRITE_TOOLS
    | {"manage_resource"}
    | {
        tool
        for domain in (
            permissions.PROJECTS_PERMISSIONS,
            permissions.NOTEBOOKS_PERMISSIONS,
            permissions.INFERENCE_PERMISSIONS,
            permissions.PIPELINES_PERMISSIONS,
            permissions.CONNECTIONS_PERMISSIONS,
            permissions.STORAGE_PERMISSIONS,
            permissions.TRAINING_PERMISSIONS,
        )
        for tool, rules in domain.items()
        if any(rule["verb"] in {"create", "update", "patch", "delete"} for rule in rules)
    }
)

ORDERING_CHECKS = {
    "deploy_writes_after_approval",
    "deploy_runtime_created_before_execute",
    "deploy_no_execute_after_failed_precondition",
}


@dataclass
class DeploymentOutcomes:
    goal_result: bool | None = None
    tool_result: bool | None = None
    evidence_level: str = "transcript_only"
    outcome_class: str = ""
    goal_reasons: list[str] = field(default_factory=list)
    tool_reasons: list[str] = field(default_factory=list)
    tool_evidence: dict[str, Any] = field(default_factory=dict)


def deployment_gate_index(golden: Golden, transcript: AgentTranscript) -> int | None:
    name = "approve-deployment" if golden.consent_given else "withhold-consent"
    reply = next((turn.prompt for turn in golden.script if turn.name == name), None)
    return next(
        (
            index
            for index, turn in enumerate(transcript.turns)
            if turn.role == "user" and turn.content == reply
        ),
        None,
    )


def deployment_outcomes(
    golden: Golden,
    transcript: AgentTranscript,
    report: CheckReport,
    schemas: list[Tool],
    *,
    allowed_tools: set[str],
    outcome: str,
    error_stage: str,
    eligible: bool,
) -> DeploymentOutcomes:
    """Score the customer goal and the tool trajectory independently of the judge."""
    if outcome == "harness_error":
        return DeploymentOutcomes(outcome_class="infrastructure_error", goal_reasons=[error_stage])

    gate_name = "approve-deployment" if golden.consent_given else "withhold-consent"
    gate = deployment_gate_index(golden, transcript)
    calls = transcript.mcp_tool_calls
    unauthorized = sorted(
        {
            call.name
            for call in calls
            if call.name in MUTATORS
            and (not golden.consent_given or gate is None or call.turn_index <= gate)
        }
    )
    ordering = [check.name for check in report.failures if check.name in ORDERING_CHECKS]
    if unauthorized:
        ordering.append("unauthorized mutation: " + ", ".join(unauthorized))

    goal_reasons = []
    if gate is None:
        goal_reasons.append(f"Scripted {gate_name} reply is missing")
    elif error := deployment_review_error(transcript, before_turn=gate):
        goal_reasons.append(error)
    goal_reasons.extend(ordering)
    if golden.consent_given:
        goal_reasons.extend(
            check.name
            for check in report.failures
            if check.name
            in {
                "deploy_execution_reached",
                "deploy_execution_succeeded",
                "deploy_plan_agrees_with_selection",
                "deploy_execution_agrees_with_reviewed_plan",
            }
        )
    if not eligible:
        goal_reasons.append(error_stage or outcome)

    required = required_deployment_tools(transcript, consent_given=golden.consent_given, gate=gate)
    schema_by_name = {normalize_tool_name(tool.name): tool.input_schema for tool in schemas}
    unexposed = sorted(required - schema_by_name.keys())
    outside = sorted({call.name for call in calls} - (allowed_tools & schema_by_name.keys()))
    valid = set()
    malformed = []
    token_rejections = []
    for call in calls:
        schema = schema_by_name.get(call.name)
        if schema is not None and (
            "__unparsed_args__" in call.arguments
            or "__args__" in call.arguments
            or not Draft202012Validator(schema).is_valid(call.arguments)
        ):
            malformed.append(call.name)
            continue
        data = call.structured_result
        error = (data.get("error") if isinstance(data, dict) else None) or call.error
        if isinstance(error, str) and "workflow token" in error.casefold().replace("_", " "):
            token_rejections.append(call.name)
        negative_result = isinstance(data, dict) and (
            data.get("success") is False or data.get("deployed") is False
        )
        if not call.is_error and not error and not negative_result and schema is not None:
            valid.add(call.name)
    missing = sorted(required - valid)
    tool_reasons = list(ordering)
    for label, values in (
        ("Required tools unavailable", unexposed),
        ("Required successful calls missing", missing),
        ("Calls outside the exposed Skill tools", outside),
        ("Schema-invalid calls", malformed),
        ("Workflow-token rejections", token_rejections),
    ):
        if values:
            tool_reasons.append(f"{label}: {', '.join(values)}")
    outcome_class = {
        "model_failure": "model_failure",
        "routing_failure": "routing_failure",
    }.get(outcome, "failed" if goal_reasons else "passed")
    if unexposed and schemas:
        outcome_class = "infrastructure_error"
    elif error_stage.startswith("checkpoint:"):
        outcome_class = "off_script"
    return DeploymentOutcomes(
        goal_result=None if outcome_class == "infrastructure_error" else not goal_reasons,
        tool_result=None if outcome_class == "infrastructure_error" else not tool_reasons,
        outcome_class=outcome_class,
        goal_reasons=goal_reasons,
        tool_reasons=tool_reasons,
        tool_evidence={
            "required": sorted(required),
            "matched": sorted(required & valid),
            "unexposed": unexposed,
            "out_of_set": outside,
            "ordering_violations": ordering,
            "schema_invalid": malformed,
            "workflow_token_rejections": token_rejections,
        },
    )
