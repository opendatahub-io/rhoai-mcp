"""Exercise the EvalHub boundary with the real skill recorder and scorer."""

from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("evalhub.adapter", reason="requires the evalhub dependency group")

from evalhub.adapter import JobPhase, JobSpec, JobStatus  # noqa: E402
from evalhub.adapter.auth import ModelCredentials  # noqa: E402
from evals.agent.runner import OUTCOME_HARNESS_ERROR, ConversationResult  # noqa: E402
from evals.evalhub import adapter as impl  # noqa: E402
from evals.reporting.reader import load_records  # noqa: E402
from evals.skills import attempt  # noqa: E402
from evals.skills.goldens import NAVIGATOR_HAPPY_PATH  # noqa: E402

from tests.evals.test_skill_agreement import workflow  # noqa: E402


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
    expected = {"checks_pass_rate": 0.5}
    if judged:
        judge_config = factory.call_args.args[0]
        assert judge_config.eval_api_key == judge_auth["judge_api-key"]
        assert judge_config.eval_model_base_url == judge_auth["judge_url"]
        assert records[0].metrics == []
        expected["judged_pass_rate"] = 0.0
    assert {m.metric_name: m.metric_value for m in results.results} == expected
    assert results.mlflow_run_id == "mlflow-id"
    callbacks.report_results.assert_not_called()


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
