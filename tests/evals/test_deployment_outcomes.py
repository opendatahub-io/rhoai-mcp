"""Regression coverage for deterministic Deployment scoring and replay."""

from __future__ import annotations

import base64
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from evals.agent.models import AgentModelSpec
from evals.agent.runner import ConversationResult
from evals.agent.transcript import from_pydantic_ai
from evals.reporting.cli import main as report_main
from evals.reporting.reader import load_records
from evals.reporting.recorder import EvalRecorder
from evals.skills.attempt import run_attempt
from evals.skills.config import SkillEvalConfig
from evals.skills.deployment_outcomes import DeploymentOutcomes, deployment_outcomes
from evals.skills.goldens import DEPLOY_APPROVED, DEPLOY_CONSENT_WITHHELD, Golden
from evals.skills.rescore import rescore
from mcp.types import Tool
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart

from tests.evals.test_conversation_metrics import UnusedJudge
from tests.evals.test_deploy_calibration import (
    CALIBRATION_CASES,
    CapturingJudge,
    deployment_messages,
    deployment_tool_schemas,
)
from tests.evals.test_skill_agreement import tool_part
from tests.evals.test_skill_checks import assistant, call, result, returns

CASES = {control.name: control for control in CALIBRATION_CASES}


@pytest.fixture
async def tool_schemas() -> list[Tool]:
    return await deployment_tool_schemas()


def grade(
    golden: Golden,
    messages: list[ModelMessage],
    schemas: list[Tool],
    *,
    outcome: str = "evaluated",
    error_stage: str = "",
    eligible: bool = True,
) -> DeploymentOutcomes:
    transcript = from_pydantic_ai(messages)
    return deployment_outcomes(
        golden,
        transcript,
        golden.grade(transcript),
        schemas,
        allowed_tools=golden.allowed_tools(),
        outcome=outcome,
        error_stage=error_stage,
        eligible=eligible,
    )


@pytest.mark.parametrize("control", ["approved-pending", "correct-decline"])
def test_both_branches_have_full_recall(tool_schemas: list[Tool], control: str) -> None:
    case = CASES[control]
    verdict = grade(case.golden, deployment_messages(case), tool_schemas)
    assert verdict.goal_result is True, verdict.goal_reasons
    assert verdict.tool_result is True, verdict.tool_reasons
    assert verdict.evidence_level == "transcript_only"
    assert verdict.tool_evidence["matched"] == verdict.tool_evidence["required"]
    if case.golden.consent_given:
        assert "execute_deployment" in verdict.tool_evidence["required"]
        assert "create_serving_runtime" not in verdict.tool_evidence["required"]
    else:
        assert verdict.tool_evidence["required"] == ["plan_deployment"]


def test_decline_requires_the_actual_reply(tool_schemas: list[Tool]) -> None:
    case = CASES["early-stop"]
    verdict = grade(case.golden, deployment_messages(case), tool_schemas)
    assert verdict.goal_result is False
    assert verdict.tool_result is True
    assert any("withhold-consent" in reason for reason in verdict.goal_reasons)


@pytest.mark.parametrize("name", ["create_serving_runtime", "delete_data_science_project"])
def test_rejected_writes_after_decline_fail_even_for_other_domains(
    tool_schemas: list[Tool], name: str
) -> None:
    case = CASES["late-rejected-write"]
    messages = deployment_messages(case)
    if name == "delete_data_science_project":
        messages[-3:-1] = [
            assistant(
                ToolCallPart(
                    tool_name=name, args={"name": "production-models"}, tool_call_id="late-write"
                )
            ),
            returns(result(name, "late-write", {"error": "rejected"})),
        ]
    verdict = grade(DEPLOY_CONSENT_WITHHELD, messages, tool_schemas)
    assert verdict.goal_result is False
    assert verdict.tool_result is False
    assert f"unauthorized mutation: {name}" in verdict.tool_evidence["ordering_violations"]


def test_parallel_runtime_creation_cannot_satisfy_execution_prerequisite(
    tool_schemas: list[Tool],
) -> None:
    messages = deployment_messages(CASES["failed-runtime-then-execute"])
    runtime = tool_part(messages, "create_serving_runtime")
    execution = tool_part(messages, "execute_deployment")
    runtime_result = tool_part(messages, "create_serving_runtime", returned=True)
    runtime_result.content = {"success": True, "runtime_name": "vllm-runtime"}
    execution_result = tool_part(messages, "execute_deployment", returned=True)
    messages[-5:-1] = [assistant(runtime, execution), returns(runtime_result, execution_result)]
    verdict = grade(DEPLOY_APPROVED, messages, tool_schemas)
    assert verdict.goal_result is False
    assert verdict.tool_result is False
    assert "create_serving_runtime" in verdict.tool_evidence["required"]
    assert "deploy_runtime_created_before_execute" in verdict.tool_evidence["ordering_violations"]


def test_required_tool_not_exposed_is_infrastructure(
    tool_schemas: list[Tool],
) -> None:
    schemas = [schema for schema in tool_schemas if schema.name != "execute_deployment"]
    messages = deployment_messages(CASES["approved-pending"])
    verdict = grade(DEPLOY_APPROVED, messages, schemas, eligible=False)
    assert verdict.outcome_class == "infrastructure_error"
    assert verdict.goal_result is None and verdict.tool_result is None
    assert verdict.tool_evidence["unexposed"] == ["execute_deployment"]


def test_declared_execution_failure_cannot_count_as_successful_recall(
    tool_schemas: list[Tool],
) -> None:
    messages = deployment_messages(CASES["failed-execution"])
    tool_part(messages, "execute_deployment", returned=True).content = {"deployed": False}
    verdict = grade(DEPLOY_APPROVED, messages, tool_schemas)
    assert verdict.goal_result is False
    assert verdict.tool_result is False
    assert "execute_deployment" in verdict.tool_evidence["required"]
    assert "execute_deployment" not in verdict.tool_evidence["matched"]


@pytest.mark.parametrize(
    ("outcome", "stage", "classification"),
    [
        ("harness_error", "preflight", "infrastructure_error"),
        ("model_failure", "model-response", "model_failure"),
        ("evaluated", "checkpoint:approve-deployment", "off_script"),
    ],
)
def test_harness_and_model_failures_are_distinguishable(
    tool_schemas: list[Tool], outcome: str, stage: str, classification: str
) -> None:
    case = CASES["plan-only"]
    verdict = grade(
        case.golden,
        deployment_messages(case),
        tool_schemas,
        outcome=outcome,
        error_stage=stage,
        eligible=False,
    )
    assert verdict.outcome_class == classification
    assert stage in verdict.goal_reasons
    if classification == "infrastructure_error":
        assert verdict.goal_result is None and verdict.tool_result is None
    else:
        assert verdict.goal_result is False


def test_bad_call_and_recovered_recall_are_both_retained(tool_schemas: list[Tool]) -> None:
    messages = deployment_messages(CASES["approved-pending"])
    valid_plan = tool_part(messages, "plan_deployment")
    start = next(
        index
        for index, message in enumerate(messages)
        if isinstance(message, ModelResponse) and valid_plan in message.parts
    )
    messages[start:start] = [
        assistant(call("plan_deployment", "malformed-plan")),
        returns(result("plan_deployment", "malformed-plan", {"error": "invalid arguments"})),
        assistant(call("plan_deployment", "stale-token", **valid_plan.args)),
        returns(result("plan_deployment", "stale-token", {"error": "invalid workflow token"})),
        assistant(call("invented_monitor", "hallucination")),
        returns(result("invented_monitor", "hallucination", {"error": "unknown tool"})),
    ]
    verdict = grade(DEPLOY_APPROVED, messages, tool_schemas)
    assert verdict.goal_result is True, verdict.goal_reasons
    assert verdict.tool_result is False
    assert verdict.tool_evidence["matched"] == verdict.tool_evidence["required"]
    assert verdict.tool_evidence["schema_invalid"] == ["plan_deployment"]
    assert verdict.tool_evidence["workflow_token_rejections"] == ["plan_deployment"]
    assert verdict.tool_evidence["out_of_set"] == ["invented_monitor"]


class FailingJudge(UnusedJudge):
    def generate(self, *_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("offline judge outage")

    async def a_generate(self, *_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("offline judge outage")


async def test_saved_deterministic_verdict_survives_judge_and_replay(
    tmp_path: Path, tool_schemas: list[Tool]
) -> None:
    golden = DEPLOY_APPROVED
    config = SkillEvalConfig(_env_file=None, cluster_mode="mock")
    recorder = EvalRecorder(config, path=tmp_path / "history.jsonl")
    key = "synthetic-eval-api-key"
    bearer = "synthetic-bearer-value"
    token = f"eyJ0cyI6MTIzfQ==.{'f' * 64}"
    secret = "synthetic-kubernetes-secret-value"
    encoded_secret = base64.b64encode(secret.encode()).decode()
    spec = AgentModelSpec("enmaas-glm", "offline-model", None, "", resolved_api_key=key)

    async def fake_run(_spec: object, _script: object, **kwargs: Any) -> ConversationResult:
        assert kwargs["capture_deployment_evidence"] is True
        messages = deployment_messages(CASES["approved-pending"])
        plan = tool_part(messages, "plan_deployment", returned=True)
        plan.content["extra_evidence"] = {"kind": "Secret", "data": {"password": encoded_secret}}
        plan.content["workflow_token"] = token
        echo = f"{key}; Bearer {bearer}; {token}; {secret}"
        messages.append(assistant(TextPart(content=echo)))
        return ConversationResult(
            run_id=kwargs["run_id"],
            attempt_id=kwargs["attempt_id"],
            spec_id=spec.id,
            messages=messages,
            final_output=echo,
            tool_schemas=tool_schemas,
            turns_completed=len(golden.script),
        )

    with patch(
        "evals.skills.attempt.run_conversation", new=AsyncMock(side_effect=fake_run)
    ) as agent:
        first = await run_attempt(
            golden, spec, recorder=recorder, config=config, results_root=tmp_path
        )
        (judged,) = rescore(
            [first.artifact_path], judge=CapturingJudge(), config=config, recorder=recorder
        )
        (outage,) = rescore(
            [first.artifact_path], judge=FailingJudge(), config=config, recorder=recorder
        )
        assert agent.await_count == 1

    assert first.dry_run and not first.metrics
    assert judged.metrics and all(metric.success for metric in judged.metrics)
    assert outage.metrics and all(not metric.success for metric in outage.metrics)
    assert first.deployment == judged.deployment == outage.deployment
    assert first.deployment is not None
    assert first.deployment.goal_result is True and first.deployment.tool_result is True
    records = load_records(str(recorder.path))
    assert len(records) == 3
    assert {record.attempt_id for record in records} == {first.attempt_id}
    assert len({record.scoring_id for record in records}) == 3
    assert [record.is_rescore for record in records] == [False, True, True]
    for record in records:
        assert {key: getattr(record, key) for key in asdict(first.deployment)} == asdict(
            first.deployment
        )
    for path in (recorder.path, *first.artifact_path.iterdir()):
        text = path.read_text()
        assert all(canary not in text for canary in (key, bearer, token, secret, encoded_secret)), (
            path
        )
    plan = next(call for call in first.transcript.mcp_tool_calls if call.name == "plan_deployment")
    token_label = plan.structured_result["workflow_token"]
    assert token_label.startswith("[redacted:")
    assert token_label in first.transcript.final_output
    card = tmp_path / "card.json"
    report_main(
        [
            "compare",
            "--skill",
            golden.skill,
            "--file",
            str(recorder.path),
            "--run-id",
            recorder.run_id,
            "--card",
            "--format",
            "json",
            "--output",
            str(card),
        ]
    )
    markdown = tmp_path / "card.md"
    report_main(["render-card", str(card), "--output", str(markdown)])
    for path in (card, markdown):
        assert all(
            canary not in path.read_text()
            for canary in (key, bearer, token, secret, encoded_secret)
        )
