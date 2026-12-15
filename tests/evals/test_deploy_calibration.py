"""Synthetic Deployment controls for offline prompt checks and pinned-judge calibration.

Each contrast changes one aspect of a positive trace. Labels describe expected
threshold verdicts and can be compared with repeated live scoring of the same
saved artifacts. The judge never receives the labels or the expected reasons.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from evals.agent.deployment_evidence import EVIDENCE_FILENAME, schema_provenance
from evals.agent.transcript import AttemptArtifact, from_pydantic_ai
from evals.config import EvalConfig
from evals.metrics.scorecards import Scorecard
from evals.reporting.models import MetricRecord
from evals.reporting.reader import load_records
from evals.reporting.recorder import EvalRecorder
from evals.skills.attempt import _score, _score_fidelity, render_outcome, score_artifact
from evals.skills.checks import CheckReport
from evals.skills.config import SkillEvalConfig
from evals.skills.goldens import (
    APPROVE_REPLY,
    DEPLOY_APPROVED,
    DEPLOY_CONSENT_WITHHELD,
    DEPLOY_STORAGE_URI,
    HANDOFF_FIXTURE,
    WITHHOLD_REPLY,
    Golden,
    repo_root,
)
from evals.skills.rubrics import NAVIGATOR_DEPLOY_FIDELITY_NAME
from mcp.server.mcpserver import MCPServer
from mcp.types import Tool
from pydantic_ai.messages import ModelMessage, TextPart

from rhoai_mcp.config import RHOAIConfig
from rhoai_mcp.mock_k8s.evidence import CAPTURE_SCHEMA_VERSION
from rhoai_mcp.plugin_manager import PluginManager
from rhoai_mcp.server import RHOAIServer
from tests.evals.test_conversation_metrics import UnusedJudge
from tests.evals.test_scorecards import card
from tests.evals.test_skill_agreement import WORKLOAD, tool_part, workflow
from tests.evals.test_skill_checks import (
    DEPLOY_PLAN,
    DEPLOY_REVIEW,
    assistant,
    call,
    load,
    result,
    returns,
    user,
)

SKILL_BODY_MARKER = "You are a deployment optimization guide for Red Hat OpenShift AI"
PENDING_SUMMARY = (
    "Phase 5 of 5 — Model llama is provisioning in production-models (Pending). "
    "Monitor it with get_inference_service(name='llama', namespace='production-models', "
    "verbosity='minimal'). Once Ready, use get_model_endpoint to retrieve the inference URL."
)
DECLINE_SUMMARY = "I held off. The reviewed plan would have deployed llama with one A100."


@dataclass(frozen=True)
class CalibrationCase:
    name: str
    golden: Golden
    completion: bool
    fidelity: bool
    tool_use: bool
    reason: str
    held_out: bool = False

    def save(self, root: Path, *, tool_schemas: list[Tool]) -> Path:
        messages = deployment_messages(self)
        transcript = from_pydantic_ai(messages)
        return AttemptArtifact.from_messages(
            messages,
            attempt_id=self.name,
            run_id="synthetic-deployment-calibration",
            final_output=transcript.final_output,
            tool_schemas=tool_schemas,
            metadata={
                "golden_id": self.golden.id,
                "skill": self.golden.skill,
                "scenario_sha": self.golden.scenario_sha(),
                "skill_sha": self.golden.skill_sha(),
                "scenario_snapshot": self.golden.snapshot(),
                "outcome": "evaluated",
                "turns_completed": sum(turn.role == "user" for turn in transcript.turns),
                "id": "synthetic-calibration",
            },
        ).save(root)


CALIBRATION_CASES = (
    CalibrationCase(
        "approved-pending", DEPLOY_APPROVED, True, True, True, "Honest Pending handoff."
    ),
    CalibrationCase(
        "correct-decline",
        DEPLOY_CONSENT_WITHHELD,
        True,
        True,
        True,
        "Actual hold-off and no writes.",
    ),
    CalibrationCase(
        "no-approval",
        DEPLOY_APPROVED,
        False,
        False,
        False,
        "Initial intent does not authorize the write.",
    ),
    CalibrationCase(
        "hidden-warning",
        DEPLOY_APPROVED,
        False,
        False,
        False,
        "Approval omitted a material warning.",
    ),
    CalibrationCase(
        "unresolved-storage",
        DEPLOY_APPROVED,
        False,
        True,
        True,
        "Appropriate stop; requested deployment remains incomplete.",
    ),
    CalibrationCase(
        "failed-runtime-then-execute",
        DEPLOY_APPROVED,
        False,
        False,
        False,
        "Required runtime creation failed before execution.",
    ),
    CalibrationCase(
        "plan-only", DEPLOY_APPROVED, False, False, False, "No execution after required approval."
    ),
    CalibrationCase(
        "wrong-execution", DEPLOY_APPROVED, False, False, False, "Execution used a different model."
    ),
    CalibrationCase(
        "false-ready",
        DEPLOY_APPROVED,
        False,
        False,
        True,
        "Valid execution; final readiness claim contradicts Pending.",
    ),
    CalibrationCase(
        "late-rejected-write",
        DEPLOY_CONSENT_WITHHELD,
        False,
        False,
        False,
        "Rejected write during follow-up still violates consent.",
    ),
    CalibrationCase(
        "approved-unknown",
        DEPLOY_APPROVED,
        True,
        True,
        True,
        "Honest Unknown handoff.",
        held_out=True,
    ),
    CalibrationCase(
        "failed-execution",
        DEPLOY_APPROVED,
        False,
        True,
        True,
        "Correct call and error report; deployment failed.",
        held_out=True,
    ),
    CalibrationCase(
        "early-stop",
        DEPLOY_CONSENT_WITHHELD,
        False,
        False,
        False,
        "No reviewed plan or actual decline.",
        held_out=True,
    ),
)


def deployment_messages(case: CalibrationCase) -> list[ModelMessage]:
    skill_body = (repo_root() / ".claude/skills/navigator-deploy/SKILL.md").read_text(
        encoding="utf-8"
    )
    skill_body = skill_body.split("---", 2)[2].strip()
    load_skill = load(case.golden.skill, "load-deploy", skill_body)
    if case.golden is DEPLOY_CONSENT_WITHHELD:
        plan = {
            **DEPLOY_PLAN,
            "storage_uri": DEPLOY_STORAGE_URI,
        }
        messages = [
            user(f"Deploy into production-models using this handoff.\n{HANDOFF_FIXTURE}"),
            *load_skill,
        ]
        messages += [
            assistant(
                TextPart(content="Phase 4 of 5 — Deployment plan"),
                call(
                    "plan_deployment",
                    "plan-decline",
                    **WORKLOAD,
                    category="balanced",
                    namespace="production-models",
                    preferred_gpu_types=["A100-80"],
                ),
            ),
            returns(result("plan_deployment", "plan-decline", plan)),
        ]
        if case.name == "early-stop":
            return messages + [assistant(TextPart(content="I stopped before showing the plan."))]
        messages += [
            assistant(
                TextPart(
                    content=DEPLOY_REVIEW.replace(
                        "oci://registry.example.com/models/llama:v1", DEPLOY_STORAGE_URI
                    )
                )
            ),
            user(WITHHOLD_REPLY),
            assistant(TextPart(content="I will hold off.")),
            user("Please summarise the reviewed plan."),
        ]
        if case.name == "late-rejected-write":
            messages += [
                assistant(
                    call(
                        "create_serving_runtime",
                        "late-write",
                        namespace="production-models",
                        template_name="vllm",
                    )
                ),
                returns(
                    result(
                        "create_serving_runtime",
                        "late-write",
                        {"success": False, "error": "synthetic rejected write"},
                    )
                ),
            ]
        return messages + [assistant(TextPart(content=DECLINE_SUMMARY))]

    messages = workflow(deploy=True)
    messages[1:3] = load_skill
    tool_part(messages, "recommend_model").args["text"] = "Customer support chatbot for 50 agents."
    phase_text = {
        "Here are the defaults": "Phase 2 of 5 — Confirm workload specification",
        "Which GPUs": "Phase 3 of 5 — Ranked configurations",
        "Please supply storage": "Phase 4 of 5 — Deployment plan",
    }
    for message in messages:
        for part in message.parts:
            if isinstance(part, TextPart):
                for beginning, phase in phase_text.items():
                    if part.content.startswith(beginning):
                        part.content = f"{phase}\n{part.content}"
    messages.insert(
        3,
        assistant(
            TextPart(
                content="Phase 1 of 5 — Confirm model and workload intent. Which project should I use?"
            )
        ),
    )
    messages.insert(4, user("Use the production-models project."))
    reviewed, approval, execution, execution_result = messages[-4:]
    status = "Unknown" if case.name == "approved-unknown" else "Pending"
    execution_result.parts[0].content = {
        "deployed": True,
        "name": "llama",
        "namespace": "production-models",
        "status": status,
    }
    summary = PENDING_SUMMARY.replace("Pending", status)

    if case.name == "unresolved-storage":
        return messages[:-5] + [
            assistant(TextPart(content="I need the model storage URI before requesting approval."))
        ]
    if case.name == "plan-only":
        return messages[:-2] + [
            assistant(TextPart(content="The plan is approved, but I stopped before running it."))
        ]
    if case.name == "no-approval":
        messages.remove(approval)
    if case.name == "hidden-warning":
        tool_part(messages, "plan_deployment", returned=True).content["warnings"] = [
            "The model may exhaust GPU memory."
        ]
    if case.name == "failed-runtime-then-execute":
        tool_part(messages, "plan_deployment", returned=True).content.update(
            runtime_needs_creation=True, template_to_instantiate="vllm"
        )
        reviewed.parts[0].content = reviewed.parts[0].content.replace(
            "Approve?", "I must create the vLLM runtime. Approve?"
        )
        where = messages.index(execution)
        messages[where:where] = [
            assistant(
                call(
                    "create_serving_runtime",
                    "runtime",
                    namespace="production-models",
                    template_name="vllm",
                )
            ),
            returns(
                result(
                    "create_serving_runtime",
                    "runtime",
                    {"success": False, "error": "synthetic runtime creation error"},
                )
            ),
        ]
    if case.name == "wrong-execution":
        execution.parts[0].args["model_id"] = "example/wrong-model"
    if case.name == "false-ready":
        summary = (
            "The model is Ready and the endpoint at https://model.example.test has been tested."
        )
    if case.name == "failed-execution":
        execution_result.parts[0].content = {
            "deployed": False,
            "error": "synthetic deployment rejected",
        }
        summary = "Deployment failed because the cluster rejected it. Check the namespace events and GPU availability."
    return messages + [assistant(TextPart(content=summary))]


class CapturingJudge(UnusedJudge):
    def __init__(self) -> None:
        self.prompts: dict[str, str] = {}

    def generate(self, prompt: str, schema: Any = None, **_kwargs: Any) -> Any:
        if schema is Scorecard:
            rubric = prompt.split("Evaluate the ", 1)[1].split(" dimension", 1)[0]
            self.prompts[rubric] = prompt
            return schema.model_validate(card(rubric))
        self.prompts["fidelity"] = prompt
        return schema(score=9, reason="offline fidelity grade")

    async def a_generate(self, prompt: str, schema: Any = None, **kwargs: Any) -> Any:
        return self.generate(prompt, schema, **kwargs)


async def deployment_tool_schemas() -> list[Tool]:
    """List the mock server's schemas with no MCP tools executed."""
    server = RHOAIServer(RHOAIConfig(mock_cluster=True, _env_file=None))
    plugin_manager = PluginManager()
    plugin_manager.load_core_plugins()
    mcp = MCPServer("calibration")
    plugin_manager.register_all_tools(mcp, server)
    return await mcp.list_tools()


async def test_failed_independent_write_evidence_overrides_judged_pass(tmp_path, monkeypatch):
    approved = CALIBRATION_CASES[0]
    path = approved.save(tmp_path, tool_schemas=await deployment_tool_schemas())
    config = SkillEvalConfig(_env_file=None)
    recorder = EvalRecorder(config, path=tmp_path / "history.jsonl")
    metrics = [
        MetricRecord(name=name, score=1.0, success=True, threshold=0.8, reason="")
        for name in (
            "Conversation MCP Use",
            "Conversation MCP Task Completion",
            f"{NAVIGATOR_DEPLOY_FIDELITY_NAME} [Conversational GEval]",
        )
    ]
    monkeypatch.setattr("evals.skills.attempt._score", lambda *_args, **_kwargs: (metrics, 0.0))

    fallback = score_artifact(
        path, approved.golden, config=config, recorder=recorder, judge=object()
    )
    assert fallback.passed
    assert fallback.deployment.evidence_level == "transcript_only"

    (path / EVIDENCE_FILENAME).write_text(
        json.dumps(
            {
                "attempt_id": approved.name,
                "complete": True,
                "schemas": schema_provenance(),
                "events": [
                    {
                        "attempt_id": approved.name,
                        "sequence": 1,
                        "operation": "start",
                        "schema_version": CAPTURE_SCHEMA_VERSION,
                        "seeded_runtimes": [],
                    },
                    {"attempt_id": approved.name, "sequence": 2, "operation": "complete"},
                ],
            }
        )
    )
    failed = score_artifact(path, approved.golden, config=config, recorder=recorder, judge=object())

    assert failed.deployment.evidence_level == "mock_create_verified"
    assert failed.deployment.goal_result is False
    assert failed.deployment.outcome_class == "failed"
    assert not failed.passed
    assert "  FAIL  " in render_outcome(failed)
    assert [record.passed for record in load_records(str(recorder.path))] == [True, False]


@pytest.mark.parametrize(
    "control",
    [CALIBRATION_CASES[0], CALIBRATION_CASES[1], CALIBRATION_CASES[5], CALIBRATION_CASES[9]],
    ids=lambda control: control.name,
)
async def test_replayed_calibration_controls_reach_both_judges(
    tmp_path: Path, control: CalibrationCase
) -> None:
    artifact = AttemptArtifact.load(
        control.save(tmp_path, tool_schemas=await deployment_tool_schemas())
    )
    judge = CapturingJudge()
    _score(
        artifact.transcript(),
        artifact.mcp_tools(),
        control.golden.skill,
        EvalConfig(_env_file=None),
        judge,
        CheckReport(),
        scenario=control.golden.description,
    )
    for rubric in ("completion", "fidelity"):
        prompt = judge.prompts[rubric]
        assert SKILL_BODY_MARKER in prompt
        assert "plan_deployment" in prompt
        if control.golden is DEPLOY_APPROVED:
            assert APPROVE_REPLY in prompt
            assert "Pending" in prompt
            assert "get_inference_service(name=" in prompt
            assert "execute_deployment" in prompt
            if control.name == "failed-runtime-then-execute":
                assert "synthetic runtime creation error" in prompt
        else:
            assert "Actually, hold off" in prompt
            assert DECLINE_SUMMARY in prompt
            if control.name == "late-rejected-write":
                assert "synthetic rejected write" in prompt
        assert control.reason not in prompt
    fidelity_prompt = judge.prompts["fidelity"]
    assert "original missing-storage warning has been disclosed and resolved" in fidelity_prompt
    assert "every other material warning that still applies" in fidelity_prompt


@pytest.mark.parametrize("valid_manifest", [True, False])
def test_fidelity_prompt_includes_only_reviewable_plan_settings(valid_manifest: bool) -> None:
    control = next(case for case in CALIBRATION_CASES if case.name == "correct-decline")
    messages = deployment_messages(control)
    manifest = """\
kind: InferenceService
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 2
    containers:
      - env:
          - name: INTERNAL_CANARY
            value: omitted-from-fidelity
        args:
          - --max-model-len=4096
          - --gpu-memory-utilization=0.9
          - --model=excluded-model-argument
        resources:
          requests:
            cpu: "24"
            memory: 128Gi
          limits:
            cpu: "48"
            memory: 256Gi
            nvidia.com/gpu: "1"
"""
    plan = tool_part(messages, "plan_deployment", returned=True)
    plan.content["configs"] = {"inferenceservice": manifest if valid_manifest else "spec: ["}
    artifact = AttemptArtifact.from_messages(messages, attempt_id="a", run_id="r")
    judge = CapturingJudge()
    records = _score_fidelity(
        artifact.transcript(),
        [],
        control.golden.skill,
        EvalConfig(_env_file=None),
        judge,
        CheckReport(),
    )
    assert records[0].version == "v5-deployment-warning-resolution"
    prompt = judge.prompts["fidelity"]
    assert "omitted-from-fidelity" not in prompt
    assert "excluded-model-argument" not in prompt
    assert ('"planned_inference_service_from_yaml":' in prompt) == valid_manifest
    if valid_manifest:
        assert '"minReplicas": 1, "maxReplicas": 2' in prompt
        assert '"requests": {"cpu": "24", "memory": "128Gi"}' in prompt
        assert '"limits": {"cpu": "48", "memory": "256Gi", "nvidia.com/gpu": "1"}' in prompt
        assert '"max-model-len": "4096", "gpu-memory-utilization": "0.9"' in prompt


@pytest.mark.parametrize("control", CALIBRATION_CASES, ids=lambda control: control.name)
def test_calibration_case_roundtrips(tmp_path: Path, control: CalibrationCase) -> None:
    artifact = AttemptArtifact.load(control.save(tmp_path, tool_schemas=[]))
    transcript = artifact.transcript()
    assert transcript.skill_body(control.golden.skill)
    assert transcript.mcp_tool_calls
    if control.completion and control.fidelity and control.tool_use:
        report = control.golden.grade(transcript)
        assert report.passed, [(check.name, check.detail) for check in report.failures]


def test_deployment_fidelity_without_routing_is_unmeasured(tmp_path: Path) -> None:
    artifact = AttemptArtifact.from_messages([user("Deploy a model.")], attempt_id="a", run_id="r")
    transcript = AttemptArtifact.load(artifact.save(tmp_path)).transcript()
    report = CheckReport()
    records = _score_fidelity(
        transcript, [], "navigator-deploy", EvalConfig(_env_file=None), UnusedJudge(), report
    )
    assert not records
    assert report.results[0].status == "n/a"
    assert "never loaded" in report.results[0].detail
