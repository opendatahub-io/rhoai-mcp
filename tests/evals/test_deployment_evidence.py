"""Mock write capture and replay validation for Deployment evidence."""

from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace

import pytest
from evals.agent.deployment_evidence import schema_provenance, validate_deployment_evidence
from evals.agent.runner import OUTCOME_EVALUATED, run_conversation
from evals.agent.transcript import AgentTranscript, ToolCallRecord, TranscriptTurn

from rhoai_mcp.domains.inference.client import InferenceClient
from rhoai_mcp.domains.inference.crds import InferenceCRDs
from rhoai_mcp.domains.inference.models import InferenceServiceCreate
from rhoai_mcp.mock_k8s.cluster_state import create_default_cluster_state
from rhoai_mcp.mock_k8s.evidence import (
    CALL_METADATA_KEY,
    CAPTURE_ATTEMPT_ENV,
    CAPTURE_PATH_ENV,
    correlate_mock_write,
    digest,
)
from rhoai_mcp.mock_k8s.mock_client import MockK8sClient

pytest.importorskip("pydantic_ai", reason="requires the skill-eval dependency group")
from pydantic_ai.messages import (  # noqa: E402
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import FunctionModel  # noqa: E402

ATTEMPT = "independent"
NAMESPACE = "production-models"
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
SERVICE = "llama-3-1-8b-instruct"
RUNTIME = "vllm-runtime"
TEMPLATE = "vllm-runtime-template"
STORAGE = "s3://models/sk-storage-canary"
PLAN = {
    "model_id": MODEL,
    "namespace": NAMESPACE,
    "runtime": RUNTIME,
    "storage_uri": None,
    "gpu_count": 2,
    "gpu_type": "A100-80",
    "replicas": 3,
    "tensor_parallel": 2,
    "memory_per_replica": "160Gi",
}
EXECUTION = {"deployed": True, "name": SERVICE, "namespace": NAMESPACE, "status": "Pending"}


def _call(name, turn, result, *, args=None):
    return ToolCallRecord(
        call_id=name,
        name=name,
        raw_name=name,
        arguments=args or {},
        kind="mcp",
        turn_index=turn,
        structured_result=result,
    )


def _transcript(*, runtime_required=False):
    plan = dict(PLAN)
    calls = [_call("plan_deployment", 0, plan)]
    if runtime_required:
        plan.update(runtime_needs_creation=True, template_to_instantiate=TEMPLATE)
        calls.append(
            _call("create_serving_runtime", 2, {"created": True}, args={"template_name": TEMPLATE})
        )
    calls.append(_call("execute_deployment", 3, EXECUTION))
    return AgentTranscript(
        task="",
        final_output="Pending",
        tool_calls=calls,
        turns=[TranscriptTurn("assistant", ""), TranscriptTurn("user", "Deploy")],
    )


async def _with_call(name, effect):
    context = SimpleNamespace(
        method="tools/call",
        params={
            "name": name,
            "_meta": {CALL_METADATA_KEY: digest(name)},
        },
    )

    async def dispatch(_):
        return effect()

    return await correlate_mock_write(context, dispatch)


async def _record_capture(path, monkeypatch, *, runtime_required=False, deploy=True):
    monkeypatch.setenv(CAPTURE_PATH_ENV, str(path))
    monkeypatch.setenv(CAPTURE_ATTEMPT_ENV, ATTEMPT)
    state = create_default_cluster_state()
    if runtime_required:
        seeded = state.resources.pop("serving.kserve.io/v1alpha1/servingruntimes")[0]
        template = state.resources["template.openshift.io/v1/templates"][0]
        template.extra["objects"] = [
            {
                "kind": "ServingRuntime",
                "apiVersion": "serving.kserve.io/v1alpha1",
                "metadata": {"name": RUNTIME},
                "spec": seeded.spec,
            }
        ]
    client = MockK8sClient(state=state)
    client.connect()
    inference = InferenceClient(client)
    if runtime_required:
        await _with_call(
            "create_serving_runtime",
            lambda: inference.instantiate_serving_runtime_template(TEMPLATE, NAMESPACE),
        )
    if deploy:
        await _with_call(
            "execute_deployment",
            lambda: inference.deploy_model(
                InferenceServiceCreate(
                    name=SERVICE,
                    namespace=NAMESPACE,
                    runtime=RUNTIME,
                    model_format="pytorch",
                    storage_uri=STORAGE,
                    gpu_count=2,
                    min_replicas=3,
                    max_replicas=3,
                    tensor_parallel=2,
                    display_name="Bearer display-canary",
                    memory_request="160Gi",
                    memory_limit="160Gi",
                )
            ),
        )
        actual = client.get(InferenceCRDs.INFERENCE_SERVICE, SERVICE, NAMESPACE)
        assert actual["spec"]["predictor"]["model"]["storageUri"] == STORAGE
    assert client.write_capture is not None
    client.write_capture.append("complete")
    text = path.read_text()
    assert "storage-canary" not in text and "display-canary" not in text
    return {
        "complete": True,
        "events": [json.loads(line) for line in text.splitlines()],
        "schemas": schema_provenance(),
    }


def _validate(evidence, *, runtime_required=False, consent=True, attempt_id=ATTEMPT):
    return validate_deployment_evidence(
        evidence,
        attempt_id=attempt_id,
        transcript=_transcript(runtime_required=runtime_required),
        consent_given=consent,
        approval_turn_index=1 if consent else None,
        expected_storage_uri=STORAGE,
    )


@pytest.mark.parametrize("runtime_required", [False, True])
async def test_pending_deployment_read_back_from_mock(tmp_path, monkeypatch, runtime_required):
    evidence = await _record_capture(
        tmp_path / "capture", monkeypatch, runtime_required=runtime_required
    )
    verdict = _validate(evidence, runtime_required=runtime_required)
    assert verdict.passed is True, verdict.reasons
    assert verdict.level == "mock_create_verified"


async def test_schema_provenance_checks_release_and_crd_versions(tmp_path, monkeypatch):
    evidence = await _record_capture(tmp_path / "capture", monkeypatch)
    schemas = evidence["schemas"]
    assert {kind: (data["release"], data["api_version"]) for kind, data in schemas.items()} == {
        "InferenceService": ("v0.15.2", "serving.kserve.io/v1beta1"),
        "ServingRuntime": ("v0.15.2", "serving.kserve.io/v1alpha1"),
    }
    assert all(
        set(data) == {"kind", "source", "release", "api_version"} for data in schemas.values()
    )
    schemas["InferenceService"].update(schema_sha256="legacy", source_sha256="legacy")
    assert _validate(evidence).passed is True

    for key, value in (("release", "v0.15.1"), ("api_version", "serving.kserve.io/v1alpha1")):
        different = copy.deepcopy(evidence)
        different["schemas"]["InferenceService"][key] = value
        assert _validate(different).passed is None


async def test_unavailable_capture_missing_creation_and_decline(tmp_path, monkeypatch):
    evidence = await _record_capture(tmp_path / "capture", monkeypatch, deploy=False)
    assert _validate(evidence).passed is False
    assert _validate(evidence, consent=False).passed is True
    assert _validate({**evidence, "complete": False}, consent=False).passed is None
    assert _validate(evidence, attempt_id="different").passed is None
    assert _validate(None).passed is None


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("runtime", "wrong-runtime", "runtime reference"),
        ("storageUri", "wrong-storage", "storage"),
        ("resources", {"requests": {"nvidia.com/gpu": "1"}}, "GPU count"),
        ("modelFormat", 2, "structural schema"),
    ],
)
async def test_invalid_inference_service(tmp_path, monkeypatch, field, value, reason):
    evidence = await _record_capture(tmp_path / "capture", monkeypatch)
    evidence = copy.deepcopy(evidence)
    record = next(event for event in evidence["events"] if event["operation"] == "create")
    record["object"]["spec"]["predictor"]["model"][field] = value
    verdict = _validate(evidence)
    assert verdict.passed is False
    assert any(reason in item for item in verdict.reasons)


async def test_decline_late_write_and_wrong_model_identity(tmp_path, monkeypatch):
    evidence = await _record_capture(tmp_path / "capture", monkeypatch)
    assert _validate(evidence, consent=False).passed is False
    record = next(event for event in evidence["events"] if event["operation"] == "create")
    record["name_digest"] = record["object"]["metadata"]["name"] = digest("wrong-model")
    verdict = _validate(evidence)
    assert verdict.passed is False
    assert any("planned model" in item for item in verdict.reasons)


async def test_missing_required_runtime_and_wrong_source_template(tmp_path, monkeypatch):
    evidence = await _record_capture(tmp_path / "existing", monkeypatch)
    verdict = _validate(evidence, runtime_required=True)
    assert verdict.passed is False
    assert any("required ServingRuntime" in reason for reason in verdict.reasons)

    evidence = await _record_capture(tmp_path / "created", monkeypatch, runtime_required=True)
    runtime = next(
        event
        for event in evidence["events"]
        if event["operation"] == "create" and event["kind"] == "ServingRuntime"
    )
    runtime["spec_digest"] = digest("wrong template spec")
    verdict = _validate(evidence, runtime_required=True)
    assert verdict.passed is False
    assert any("source template" in reason for reason in verdict.reasons)


@pytest.mark.asyncio
async def test_concurrent_stdio_sessions_have_distinct_evidence(monkeypatch):
    monkeypatch.setenv("UV_NO_SYNC", "1")

    async def run(label):
        def model(messages, _):
            last = messages[-1]
            if isinstance(last, ModelRequest) and any(
                isinstance(part, ToolReturnPart) for part in last.parts
            ):
                return ModelResponse(parts=[TextPart("Submitted.")])
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "deploy_model",
                        {
                            "name": label,
                            "namespace": NAMESPACE,
                            "runtime": RUNTIME,
                            "model_format": "pytorch",
                            "storage_uri": STORAGE,
                        },
                        tool_call_id=label,
                    )
                ]
            )

        spec = SimpleNamespace(
            id="offline",
            model_name="offline",
            resolved_api_key=None,
            api_key_env="",
            build=lambda: FunctionModel(model),
        )
        result = await run_conversation(
            spec,
            ["Deploy this model."],
            run_id="independent",
            attempt_id=label,
            capture_deployment_evidence=True,
            required_tools={"deploy_model"},
            turn_timeout_s=20,
        )
        assert result.outcome == OUTCOME_EVALUATED, result.error
        assert result.deployment_evidence is not None
        assert result.deployment_evidence["complete"] is True
        writes = [
            event
            for event in result.deployment_evidence["events"]
            if event["operation"] == "create"
        ]
        assert len(writes) == 1, result.transcript().to_dict()
        assert writes[0]["attempt_id"] == label
        assert writes[0]["call_digest"] == digest(label)
        assert writes[0]["name_digest"] == digest(label)
        assert "storage-canary" not in json.dumps(result.deployment_evidence)

    await asyncio.gather(run("mock-one"), run("mock-two"))
