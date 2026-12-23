"""Exercise the EvalHub boundary with the real skill recorder and scorer."""

import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

import httpx2
import pytest
import requests

pytest.importorskip("evalhub.adapter", reason="requires the evalhub dependency group")

from evalhub.adapter import JobPhase, JobSpec, JobStatus  # noqa: E402
from evalhub.adapter.auth import ModelCredentials  # noqa: E402
from evalhub.models.api import PrimaryScore  # noqa: E402
from evals.agent import runner  # noqa: E402
from evals.agent.runner import OUTCOME_HARNESS_ERROR, ConversationResult  # noqa: E402
from evals.agent.transcript import AttemptArtifact  # noqa: E402
from evals.evalhub import adapter as impl  # noqa: E402
from evals.reporting.models import MetricRecord  # noqa: E402
from evals.reporting.reader import load_records  # noqa: E402
from evals.reporting.recorder import EvalRecorder  # noqa: E402
from evals.skills import attempt  # noqa: E402
from evals.skills.config import SkillEvalConfig  # noqa: E402
from evals.skills.goldens import NAVIGATOR_HAPPY_PATH  # noqa: E402
from evals.skills.rescore import rescore  # noqa: E402
from evals.skills.scoring import SKILL_SCORE_V1, quality_metric_names, score_judged_attempts  # noqa: E402
from pydantic_ai.messages import TextPart  # noqa: E402

from tests.evals.test_deploy_calibration import (  # noqa: E402
    CALIBRATION_CASES,
    deployment_messages,
    deployment_tool_schemas,
)
from tests.evals.test_skill_agreement import tool_part, workflow  # noqa: E402
from tests.evals.test_skill_checks import HANDOFF, assistant, call, result, returns  # noqa: E402


@pytest.fixture
def invocation(tmp_path, monkeypatch):
    path = tmp_path / "meta" / "job.json"
    path.parent.mkdir()
    path.write_text(
        JobSpec(
            id="job-id",
            benchmark_id="navigator",
            benchmark_index=1,
            provider_id="provider-id",
            model={"name": "target", "url": "http://localhost:8080/prefix/v1"},
            parameters={},
            callback_url="http://localhost:8080",
            experiment_name="skills",
        ).model_dump_json()
    )
    monkeypatch.setenv("EVALHUB_MODE", "local")
    monkeypatch.setenv("EVALHUB_JOB_SPEC_PATH", str(path))
    callbacks = Mock()
    callbacks.mlflow.save.return_value = "mlflow-id"
    return impl.SkillAdapter(), callbacks


@pytest.mark.parametrize("judged", [False, True])
def test_records_drive_evalhub_scores(invocation, monkeypatch, judged):
    adapter, callbacks = invocation
    spec = adapter.job_spec
    monkeypatch.setattr(
        impl, "resolve_model_credentials", lambda: ModelCredentials(api_key="target-test-key")
    )
    if judged:
        spec.parameters = {"judge": True, "judge_model": "judge", "turn_timeout_s": 450}
        judge_auth = {
            "judge_api-key": "judge-test-key",
            "judge_url": "http://localhost:8080/judge-prefix/v1",
        }
        monkeypatch.setattr(impl, "read_model_auth_key", judge_auth.get)
        factory = Mock()
        monkeypatch.setattr(impl, "create_judge_llm", factory)
        monkeypatch.setattr(attempt, "_score", lambda *_args, **_kwargs: ([], 0.0))

    seen = []

    async def conversation(
        model, script, *, run_id, attempt_id, mock_cluster, golden_id, turn_timeout_s, **_kwargs
    ):
        seen.append(golden_id)
        assert model.base_url == spec.model.url
        assert model.api_key == "target-test-key"
        assert mock_cluster
        assert turn_timeout_s == (450 if judged else 600)
        return ConversationResult(
            attempt_id=attempt_id,
            run_id=run_id,
            spec_id=model.id,
            messages=workflow(deploy=golden_id != NAVIGATOR_HAPPY_PATH.id),
            turns_completed=len(script),
        )

    monkeypatch.setattr(attempt, "run_conversation", conversation)
    results = adapter.run_benchmark_job(spec, callbacks)
    assert seen == [golden.id for golden in impl.goldens_for("navigator")]
    assert results.num_examples_evaluated == 2
    assert [call.args[0].phase for call in callbacks.report_status.call_args_list] == [
        JobPhase.INITIALIZING,
        JobPhase.RUNNING_EVALUATION,
        JobPhase.POST_PROCESSING,
    ]
    artifacts = callbacks.mlflow.save.call_args.kwargs["artifacts"]
    history = next(a for a in artifacts if a.path == "skill_history.jsonl")
    records = load_records(str(history.local_path))
    assert [r.outcome for r in records] == ["evaluated", "routing_failure"]
    assert len(artifacts) == 5
    for artifact in artifacts:
        assert "-test-key" not in Path(artifact.local_path).read_text()
    expected = {"checks_pass_rate": 0.5, "goal_pass_rate": 0.5, "tool_pass_rate": 0.0}
    assert results.additional_info["tool_result_n"] == 1
    if judged:
        judge_config = factory.call_args.args[0]
        assert judge_config.eval_api_key == judge_auth["judge_api-key"]
        assert judge_config.eval_model_base_url == judge_auth["judge_url"]
        assert records[0].metrics == []
        expected["judged_pass_rate"] = 0.0
    assert {m.metric_name: m.metric_value for m in results.results} == expected
    assert results.primary_score.metric == ("judged_pass_rate" if judged else "checks_pass_rate")
    assert results.overall_score == (0.0 if judged else 0.5)
    assert results.mlflow_run_id == "mlflow-id"
    callbacks.report_results.assert_not_called()


def _rubric_scores(skill, values):
    return [
        MetricRecord(name=name, score=value, success=value >= 0.8, threshold=0.8, reason="")
        for name, value in zip(quality_metric_names(skill).values(), values, strict=True)
    ]


def _recommendation_messages(*, wrong_handoff=False, malformed_retry=False):
    messages = workflow()
    args = tool_part(messages, "recommend_model").args
    args["text"] = "Recommend a support chatbot for 50 users"
    if wrong_handoff:
        messages[-1] = assistant(
            TextPart(content=HANDOFF.replace("expected_qps: 0.13", "expected_qps: 9"))
        )
    if malformed_retry:
        messages[4:4] = [
            assistant(call("get_expected_rps", "malformed", user_count="fifty")),
            returns(result("get_expected_rps", "malformed", {"error": "invalid user count"})),
        ]
    return messages


def _enable_judge(spec, monkeypatch):
    spec.parameters = {"judge": True, "judge_model": "judge"}
    judge_auth = {
        "judge_api-key": "judge-test-key",
        "judge_url": "http://localhost:8080/judge/v1",
    }
    monkeypatch.setattr(impl, "read_model_auth_key", judge_auth.get)
    monkeypatch.setattr(impl, "create_judge_llm", Mock())


@pytest.mark.parametrize("benchmark", ["navigator", "navigator-deploy"])
@pytest.mark.parametrize("mode", ["complete", "missing", "one_zero", "unjudged"])
def test_graded_primary(invocation, monkeypatch, benchmark, mode):
    adapter, callbacks = invocation
    spec = adapter.job_spec
    spec.benchmark_id = benchmark
    spec.primary_score = PrimaryScore(metric=SKILL_SCORE_V1)
    if mode != "unjudged":
        _enable_judge(spec, monkeypatch)
    else:
        with pytest.raises(ValueError, match="unavailable in this mode"):
            adapter.run_benchmark_job(spec, callbacks)
        callbacks.mlflow.save.assert_not_called()
        return

    if mode == "one_zero":
        spec.num_examples = 1
    cases = {
        case.golden.id: case
        for case in CALIBRATION_CASES
        if case.name in {"approved-pending", "late-rejected-write"}
    }
    schemas = asyncio.run(deployment_tool_schemas())

    async def conversation(model, script, *, run_id, attempt_id, golden_id, **_kwargs):
        if benchmark == "navigator":
            first_scenario = golden_id == NAVIGATOR_HAPPY_PATH.id
            messages = _recommendation_messages(
                wrong_handoff=first_scenario, malformed_retry=not first_scenario
            )
        else:
            messages = deployment_messages(cases[golden_id])
        return ConversationResult(
            attempt_id=attempt_id,
            run_id=run_id,
            spec_id=model.id,
            messages=messages,
            tool_schemas=schemas,
            turns_completed=len(script),
        )

    second = [1, 1, 1] if benchmark == "navigator" else [1, 0.6, 1]
    first = [1, 0.6, 1] if benchmark == "navigator" else [1, 1, 1]
    metric_rows = iter(
        [_rubric_scores(benchmark, [0, 0, 0])]
        if mode == "one_zero"
        else [
            _rubric_scores(benchmark, first),
            [] if mode == "missing" else _rubric_scores(benchmark, second),
        ]
    )
    monkeypatch.setattr(attempt, "run_conversation", conversation)
    monkeypatch.setattr(attempt, "_score", lambda *_a, **_kw: (next(metric_rows), 0.0))
    if mode == "missing":
        with pytest.raises(ValueError, match="requires complete rubric scores"):
            adapter.run_benchmark_job(spec, callbacks)
    else:
        adapter.run_benchmark_job(spec, callbacks)
    save = callbacks.mlflow.save.call_args
    outcome = save.args[0]
    scores = {metric.metric_name: metric.metric_value for metric in outcome.results}
    (history,) = [a for a in save.kwargs["artifacts"] if a.path == "skill_history.jsonl"]
    records = load_records(str(history.local_path))
    assert outcome.additional_info["selected_example_n"] == len(records)
    assert outcome.additional_info[SKILL_SCORE_V1]["complete_attempt_n"] == (
        len(records) - (mode == "missing")
    )
    if mode == "missing":
        assert outcome.primary_score is outcome.overall_score is None
        assert SKILL_SCORE_V1 not in scores
        assert callbacks.report_status.call_args.args[0].error_message.message_code == (
            "skill_eval_scoring_failed"
        )
        assert "judged_pass_rate" in scores
        (coverage,) = [a for a in save.kwargs["artifacts"] if a.path == "skill_scoring.json"]
        assert (
            json.loads(coverage.local_path.read_text()) == outcome.additional_info[SKILL_SCORE_V1]
        )
    else:
        expected = 0.0 if mode == "one_zero" else ((2.6 / 3) * 0.5 + 1) / 2
        assert scores[SKILL_SCORE_V1] == outcome.overall_score == pytest.approx(expected)
        assert outcome.primary_score.metric == SKILL_SCORE_V1
        assert scores["judged_pass_rate"] == (0 if mode == "one_zero" else 0.5)
        assert scores["checks_pass_rate"] == sum(
            all(check.status != "fail" for check in r.checks) for r in records
        ) / len(records)
    if mode == "complete" and benchmark == "navigator":
        assert [(r.goal_result, r.tool_result) for r in records] == [(False, True), (True, False)]
        assert {r.checks_version for r in records} == {attempt.RECOMMENDATION_CHECKS_VERSION}
        assert scores["goal_pass_rate"] == scores["tool_pass_rate"] == 0.5

        paths = [Path(r.artifact_path) for r in records]
        config = SkillEvalConfig(_env_file=None)
        recorder = EvalRecorder(config, path=paths[0].parents[1] / "replay.jsonl")
        replay = rescore(paths, config=config, recorder=recorder)
        assert [(a.verdict.goal_result, a.verdict.tool_result) for a in replay] == [
            (False, True),
            (True, False),
        ]
        assert [a.attempt_id for a in replay] == [r.attempt_id for r in records]
        assert all(a.scoring_id != r.scoring_id for a, r in zip(replay, records, strict=True))

        saved = AttemptArtifact.load(paths[0])
        saved.metadata.pop("allowed_tools")
        saved.save(paths[0].parents[1])
        assert rescore(paths[:1], config=config, recorder=recorder)[0].verdict.tool_result is True
        saved.metadata["skill_sha"] = "different"
        saved.save(paths[0].parents[1])
        unknown = rescore(paths[:1], config=config, recorder=recorder)[0].verdict
        assert unknown.goal_result is False and unknown.tool_result is None


@pytest.mark.parametrize(
    "problem", ["missing", "duplicate", True, "1", -0.1, 1.1, float("nan"), float("inf")]
)
def test_incomplete_rubric_suppresses_composite(problem):
    skill = "navigator"
    records = _rubric_scores(skill, [0.9, 0.8, 0.7])
    invalid = _rubric_scores(skill, [0.9, 0.8, 0.7])
    if problem == "missing":
        invalid.pop()
    elif problem == "duplicate":
        invalid.append(invalid[0])
    else:
        invalid[0].score = problem
    scores, issues = score_judged_attempts(skill, [(records, True), (invalid, False)])
    assert not scores
    assert list(issues) == [1]


def test_graded_score_uses_named_components_and_final_verdict():
    skill = "navigator-deploy"
    records = _rubric_scores(skill, [0.9, 0.8, 1.0])
    extra = MetricRecord(name="Unrelated", score=1, success=True, threshold=0, reason="")
    scores, issues = score_judged_attempts(
        skill, [(records, True), ([extra, *reversed(records)], False)]
    )
    assert not issues
    assert scores == pytest.approx(
        {
            SKILL_SCORE_V1: 0.675,
            "judge_quality_mean": 0.9,
            "mcp_use_mean": 0.9,
            "mcp_task_completion_mean": 0.8,
            "skill_fidelity_mean": 1.0,
        }
    )


def _job_spec(parameters):
    return JobSpec(
        id="job-id",
        benchmark_id="navigator",
        benchmark_index=1,
        provider_id="provider-id",
        model={"name": "claude-opus-4-6", "url": "https://api.enmaas.devshift.net"},
        parameters=parameters,
        callback_url="http://localhost:8080",
        experiment_name="skills",
    )


def _agent_for(parameters, monkeypatch):
    spec = _job_spec(parameters)
    monkeypatch.setattr(
        impl, "resolve_model_credentials", lambda: ModelCredentials(api_key="target-test-key")
    )
    agent, _config, _judge = impl._connections(
        spec, impl.Parameters.model_validate(spec.parameters)
    )
    return agent


@pytest.mark.parametrize("parameters", [{}, {"agent_api": "responses"}])
def test_extra_settings_default_to_empty(parameters, monkeypatch):
    agent = _agent_for(parameters, monkeypatch)
    assert agent.extra_settings == {}


def test_extra_settings_pass_through_verbatim(monkeypatch):
    settings = {"anthropic_thinking": {"type": "adaptive"}}
    agent = _agent_for({"agent_api": "messages", "extra_settings": settings}, monkeypatch)
    assert agent.extra_settings == settings


def test_anthropic_thinking_requires_messages_api(monkeypatch):
    with pytest.raises(ValueError, match="only supported with agent_api"):
        _agent_for(
            {
                "agent_api": "responses",
                "extra_settings": {"anthropic_thinking": {"type": "adaptive"}},
            },
            monkeypatch,
        )


def test_deployment_extra_settings_override_roster_defaults(monkeypatch):
    def agent_for(settings):
        spec = _job_spec({"agent_api": "messages", "extra_settings": settings})
        spec.benchmark_id = "navigator-deploy"
        return impl._connections(spec, impl.Parameters.model_validate(spec.parameters))[0]

    monkeypatch.setattr(
        impl, "resolve_model_credentials", lambda: ModelCredentials(api_key="target-test-key")
    )
    assert agent_for({}).extra_settings["anthropic_thinking"] == {"type": "adaptive"}
    settings = {"anthropic_thinking": {"type": "disabled"}}
    assert (
        agent_for(settings).extra_settings["anthropic_thinking"] == settings["anthropic_thinking"]
    )


@pytest.mark.parametrize("first_fails", [False, True])
def test_deployment_branches_share_one_sdk_save(invocation, monkeypatch, first_fails):
    adapter, callbacks = invocation
    spec = adapter.job_spec
    spec.benchmark_id = "navigator-deploy"
    cases = {
        case.golden.id: case
        for case in CALIBRATION_CASES
        if case.name in {"approved-pending", "late-rejected-write"}
    }
    schemas = asyncio.run(deployment_tool_schemas())
    seen = []

    async def conversation(model, script, *, run_id, attempt_id, golden_id, **_kwargs):
        seen.append(golden_id)
        failure = first_fails and cases[golden_id].golden.consent_given
        return ConversationResult(
            attempt_id=attempt_id,
            run_id=run_id,
            spec_id=model.id,
            outcome=OUTCOME_HARNESS_ERROR if failure else "evaluated",
            error_stage="agent_build" if failure else None,
            messages=deployment_messages(cases[golden_id]),
            tool_schemas=schemas,
            turns_completed=len(script),
        )

    monkeypatch.setattr(attempt, "run_conversation", conversation)
    if first_fails:
        with pytest.raises(RuntimeError, match="agent_build"):
            adapter.run_benchmark_job(spec, callbacks)
    else:
        adapter.run_benchmark_job(spec, callbacks)

    callbacks.mlflow.save.assert_called_once()
    callbacks.report_results.assert_not_called()
    assert seen == [golden.id for golden in impl.goldens_for(spec.benchmark_id)]
    save = callbacks.mlflow.save.call_args
    result = save.args[0]
    (history,) = [a for a in save.kwargs["artifacts"] if a.path == "skill_history.jsonl"]
    records = load_records(str(history.local_path))
    scenarios = result.additional_info["scenarios"]
    assert [r.run_id for r in records] == [result.additional_info["skill_run_id"]] * 2
    assert [r.golden_id for r in records] == [r["golden_id"] for r in scenarios] == seen
    assert [r.attempt_id for r in records] == [r["attempt_id"] for r in scenarios]
    assert [r.scoring_id for r in records] == [r["scoring_id"] for r in scenarios]
    assert [r.goal_result for r in records] == [None if first_fails else True, False]
    assert [r.tool_result for r in records] == [None if first_fails else True, False]
    assert result.num_examples_evaluated == 2
    if first_fails:
        assert result.results == []
        assert scenarios[0]["outcome_class"] == "infrastructure_error"
        assert callbacks.report_status.call_args.args[0].status == JobStatus.FAILED
    else:
        scores = {metric.metric_name: metric.metric_value for metric in result.results}
        assert scores["goal_pass_rate"] == scores["tool_pass_rate"] == 0.5
        assert "checks_pass_rate" in scores
        assert "judged_pass_rate" not in scores


@pytest.mark.parametrize("failure", ["setup", "harness", "export"])
def test_failure_retains_available_evidence(invocation, monkeypatch, failure):
    adapter, callbacks = invocation
    spec = adapter.job_spec
    spec.num_examples = 1
    if failure == "setup":
        spec.parameters = {"judge": True}
    if failure == "export":
        callbacks.mlflow.save.side_effect = RuntimeError("MLflow save failed")

    async def conversation(model, script, *, run_id, attempt_id, **_kwargs):
        return ConversationResult(
            attempt_id=attempt_id,
            run_id=run_id,
            spec_id=model.id,
            outcome=OUTCOME_HARNESS_ERROR if failure == "harness" else "evaluated",
            error_stage="agent_build" if failure == "harness" else None,
            messages=workflow(),
            turns_completed=len(script),
        )

    monkeypatch.setattr(attempt, "run_conversation", conversation)
    with pytest.raises(
        (ValueError, RuntimeError),
        match={
            "setup": "judge_model is required",
            "harness": "agent_build",
            "export": "MLflow save failed",
        }[failure],
    ):
        adapter.run_benchmark_job(spec, callbacks)
    if failure != "export":
        assert callbacks.report_status.call_args.args[0].status == JobStatus.FAILED
    if failure != "setup":
        root = adapter.local_jobs_base_path
        assert root is not None
        (history,) = root.glob("*/skill_history.jsonl")
        assert len(load_records(str(history))) == 1
    callbacks.report_results.assert_not_called()


def test_evalhub_failure_callback_masks_bearer_value():
    callbacks = Mock()
    token = "synthetic-callback-bearer"
    error = impl._failed(callbacks, "failure", RuntimeError(f"Request failed with Bearer {token}"))
    status = callbacks.report_status.call_args.args[0]
    assert status.status == JobStatus.FAILED
    assert str(error) == status.error_message.message
    assert token not in str(error)
    assert "Bearer [redacted:" in str(error)


def test_judge_setup_error_drops_unredacted_exception_chain(invocation, monkeypatch):
    adapter, callbacks = invocation
    spec = adapter.job_spec
    spec.parameters = {"judge": True, "judge_model": "judge"}
    target_key, judge_key = "synthetic-target-key", "synthetic-judge-key"
    monkeypatch.setattr(
        impl, "resolve_model_credentials", lambda: ModelCredentials(api_key=target_key)
    )
    monkeypatch.setattr(impl, "read_model_auth_key", {"judge_api-key": judge_key}.get)
    monkeypatch.setattr(
        impl,
        "create_judge_llm",
        Mock(side_effect=ValueError(f"Judge setup failed for {target_key} and {judge_key}")),
    )

    with pytest.raises(RuntimeError, match=r"Judge setup failed for \[redacted:") as captured:
        adapter.run_benchmark_job(spec, callbacks)
    assert captured.value.__context__ is None
    assert captured.value.__cause__ is None
    assert target_key not in str(captured.value)
    assert judge_key not in str(captured.value)
    assert callbacks.report_status.call_args.args[0].error_message.message == str(captured.value)


@pytest.mark.parametrize(
    ("case", "methods"),
    [
        ("sidecar", ["GET", "POST", "PUT", "PUT"]),
        ("persistent_error", ["GET", "POST", "PUT", "PUT", "PUT"]),
        ("foreign_artifact", ["GET", "POST"]),
        ("harness_error", ["GET", "POST", "PUT"]),
        ("sidecar_otlp", []),
        ("local_otlp", []),
        ("local_disabled", []),
        ("untracked", []),
        ("remote_tracking_uri", []),
    ],
)
def test_evalhub_trace_delivery(invocation, monkeypatch, case, methods):
    trace_service_pb2 = pytest.importorskip(
        "opentelemetry.proto.collector.trace.v1.trace_service_pb2"
    )
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    _adapter, callbacks = invocation
    monkeypatch.setenv("EVALHUB_MODE", "local" if case.startswith("local") else "k8s")
    monkeypatch.setenv("MLFLOW_WORKSPACE", "job-ns")
    tracking_uri = (
        "https://mlflow.example.com" if case == "remote_tracking_uri" else "http://127.0.0.1:8080"
    )
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    endpoint = "http://localhost:5000/v1/traces"
    monkeypatch.delenv("RHOAI_EVAL_OTLP_ENDPOINT", raising=False)
    if case.endswith("_otlp"):
        monkeypatch.setenv("RHOAI_EVAL_OTLP_ENDPOINT", endpoint)

    adapter = impl.SkillAdapter()
    spec = adapter.job_spec
    spec.num_examples = 1
    if case == "untracked":
        spec.experiment_name = None
        callbacks.mlflow.save.return_value = None

    async def conversation(model, script, *, run_id, attempt_id, tracing, **_kwargs):
        with tracing.span(
            attempt_id=attempt_id,
            name="eval.turn[0] test",
            attributes={
                "rhoai.turn_index": 0,
                "rhoai.skill": "navigator",
                "mlflow.spanInputs": '{"user": "prompt"}',
                "mlflow.spanOutputs": '{"assistant": "answer"}',
            },
        ) as root:
            if root is not None:
                trace = tracing.provider.get_tracer("test")
                with trace.start_as_current_span("invoke_agent test"):
                    pass
        return ConversationResult(
            attempt_id=attempt_id,
            run_id=run_id,
            spec_id=model.id,
            trace_session_id=attempt_id if root is not None else "",
            messages=workflow(),
            turns_completed=len(script),
        )

    if case == "harness_error":
        monkeypatch.setattr(runner, "build_agent", Mock(side_effect=RuntimeError("setup failed")))
    else:
        monkeypatch.setattr(attempt, "run_conversation", conversation)

    otlp = []

    def request_otlp(_session, method, url, *, data, **_kwargs):
        assert method == "POST"
        assert url == endpoint
        trace_request = trace_service_pb2.ExportTraceServiceRequest.FromString(data)
        otlp.extend(
            span
            for resource in trace_request.resource_spans
            for scope in resource.scope_spans
            for span in scope.spans
        )
        response = requests.Response()
        response.status_code = 200
        return response

    monkeypatch.setattr(requests.Session, "request", request_otlp)

    seen = []
    uploads = []
    info = {}

    def handle(request):
        callbacks.mlflow.save.assert_called_once()
        assert request.headers["X-MLFLOW-WORKSPACE"] == "job-ns"
        assert "Authorization" not in request.headers
        assert request.url.host == "127.0.0.1"
        seen.append(request.method)
        if request.method == "GET":
            assert request.url.path == "/api/2.0/mlflow/runs/get"
            assert request.url.params["run_id"] == "mlflow-id"
            return httpx2.Response(200, json={"run": {"info": {"experiment_id": "42"}}})
        if request.method == "POST":
            assert request.url.path == "/api/3.0/mlflow/traces"
            info.update(json.loads(request.content)["trace"]["trace_info"])
            assert info["trace_location"]["mlflow_experiment"]["experiment_id"] == "42"
            assert info["trace_metadata"]["mlflow.sourceRun"] == "mlflow-id"
            assert info["state"] == ("ERROR" if case == "harness_error" else "OK")
            scheme = (
                "https://other.example.com" if case == "foreign_artifact" else "mlflow-artifacts:"
            )
            location = f"{scheme}/workspaces/job-ns/42/traces/{info['trace_id']}/artifacts"
            tags = {**info["tags"], "mlflow.artifactLocation": location}
            return httpx2.Response(200, json={"trace": {"trace_info": {**info, "tags": tags}}})
        assert request.method == "PUT"
        assert request.url.path == (
            "/api/2.0/mlflow-artifacts/artifacts/workspaces/job-ns/"
            f"42/traces/{info['trace_id']}/artifacts/traces.json"
        )
        uploads.append(request.content)
        if case == "persistent_error" or (case == "sidecar" and len(uploads) == 1):
            return httpx2.Response(503)
        return httpx2.Response(200)

    if methods:
        from evals.evalhub import mlflow_traces

        monkeypatch.setattr(mlflow_traces, "sleep", Mock())
    client = httpx2.Client
    monkeypatch.setattr(
        httpx2, "Client", lambda **kwargs: client(transport=httpx2.MockTransport(handle), **kwargs)
    )
    if case == "harness_error":
        with pytest.raises(RuntimeError, match="Skill harness failed during agent_build"):
            adapter.run_benchmark_job(spec, callbacks)
        assert callbacks.report_status.call_args.args[0].status == JobStatus.FAILED
    else:
        results = adapter.run_benchmark_job(spec, callbacks)
        assert results.overall_score == 1
        failures = results.additional_info.get("mlflow_trace_export_errors", [])
        if case in {"persistent_error", "foreign_artifact"}:
            assert len(failures) == 1
            assert failures[0]["trace_id"] == info["trace_id"]
            assert failures[0]["operation"] == "upload trace artifact"
            assert failures[0]["error"]
        else:
            assert failures == []

    callbacks.mlflow.save.assert_called_once()
    artifacts = callbacks.mlflow.save.call_args.kwargs["artifacts"]
    assert {Path(artifact.path).name for artifact in artifacts} == {
        "skill_history.jsonl",
        "artifact.json",
        "messages.json",
    }
    history = next(artifact for artifact in artifacts if artifact.path == "skill_history.jsonl")
    (record,) = load_records(str(history.local_path))
    assert seen == methods
    if methods:
        assert (
            info["trace_metadata"]["mlflow.trace.session"] == record.trace_id == record.attempt_id
        )
        assert info["tags"]["rhoai.skill"] == "navigator"
        assert info["request_time"].endswith("Z")
        assert info["execution_duration"].endswith("s")
    if uploads:
        assert len(set(uploads)) == 1
        root, *children = json.loads(uploads[0])["spans"]
        assert root["parent_span_id"] is None
        if case == "harness_error":
            assert root["name"] == "eval.setup"
            assert not children
        else:
            assert info["tags"]["rhoai.turn_index"] == "0"
            assert json.loads(info["request_preview"]) == {"user": "prompt"}
            assert json.loads(root["attributes"]["mlflow.spanOutputs"]) == {"assistant": "answer"}
            assert [span["parent_span_id"] for span in children] == [root["span_id"]]
    if case.endswith("_otlp"):
        assert {span.name for span in otlp} == {"eval.turn[0] test", "invoke_agent test"}
        assert record.trace_id == record.attempt_id
    else:
        assert otlp == []
        if not methods:
            assert record.trace_id == ""
