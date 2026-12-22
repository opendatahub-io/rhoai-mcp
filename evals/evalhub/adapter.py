"""Run the skill evaluation harness as an EvalHub benchmark."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from evalhub.adapter import (
    EvaluationResult,
    FrameworkAdapter,
    JobCallbacks,
    JobPhase,
    JobResults,
    JobSpec,
    JobStatus,
    JobStatusUpdate,
    MessageInfo,
    OCIArtifactSpec,
)
from evalhub.adapter.auth import read_model_auth_key, resolve_model_credentials
from evalhub.adapter.config import EvalHubMode
from evalhub.adapter.mlflow import MlflowFileArtifact
from evalhub.models.api import PrimaryScore
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from evals.agent.models import SPECS, AgentModelSpec
from evals.agent.redaction import EvalRedactor
from evals.agent.runner import OUTCOME_HARNESS_ERROR
from evals.agent.tracing import otlp_endpoint, setup_tracing
from evals.config import ClusterMode, LLMProvider
from evals.deepeval_defaults import configure_deepeval
from evals.providers.factory import create_judge_llm
from evals.reporting.models import GitRecord
from evals.reporting.recorder import EvalRecorder
from evals.skills.attempt import AttemptOutcome, run_attempt
from evals.skills.config import SkillEvalConfig
from evals.skills.goldens import Golden, goldens_for, skill_files_exist
from evals.skills.scoring import SKILL_SCORE_V1, score_judged_attempts

if TYPE_CHECKING:
    from evals.evalhub.mlflow_traces import MlflowTraceExporter

logger = logging.getLogger(__name__)

CHECKS_PASS_RATE = "checks_pass_rate"
JUDGED_PASS_RATE = "judged_pass_rate"
GOAL_PASS_RATE = "goal_pass_rate"
TOOL_PASS_RATE = "tool_pass_rate"


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    agent_api: Literal["responses", "chat", "messages"] = "responses"
    extra_settings: dict[str, Any] = Field(default_factory=dict)
    judge: StrictBool = False
    judge_model: str = ""
    turn_timeout_s: int = Field(default=600, gt=0, strict=True)


def _connections(spec: JobSpec, params: Parameters) -> tuple[AgentModelSpec, SkillEvalConfig, Any]:
    if params.judge and not params.judge_model.strip():
        raise ValueError("judge_model is required when judge is true")
    url = urlsplit(spec.model.url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None:
        raise ValueError("model.url must be an HTTP(S) base URL without user credentials")
    if url.query or url.fragment or not spec.model.name.strip():
        raise ValueError("Supply a model name and a base URL without a query or fragment")

    # Provider-specific ModelSettings keys are silently ignored by the wrong
    # wire API, so reject the known Anthropic key up front; everything else is
    # recorded verbatim with the results.
    if "anthropic_thinking" in params.extra_settings and params.agent_api != "messages":
        raise ValueError(
            "extra_settings.anthropic_thinking is only supported with agent_api 'messages'"
        )

    target_key = resolve_model_credentials().api_key
    profile = (
        next(
            (
                profile
                for profile in SPECS.values()
                if (profile.model_name, profile.base_url, profile.api)
                == (spec.model.name, spec.model.url, params.agent_api)
            ),
            None,
        )
        if spec.benchmark_id == "navigator-deploy"
        else None
    )
    agent = AgentModelSpec(
        id=spec.model.name,
        model_name=spec.model.name,
        base_url=spec.model.url,
        api_key_env="",
        api=params.agent_api,
        temperature=profile.temperature if profile else None,
        extra_settings={**(profile.extra_settings if profile else {}), **params.extra_settings},
        resolved_api_key=target_key or "local",
        anthropic_bearer_auth=bool(target_key and target_key.endswith(":ref")),
    )
    config = SkillEvalConfig(
        _env_file=None, cluster_mode=ClusterMode.MOCK, eval_provider=LLMProvider.OPENAI
    )
    if not params.judge:
        return agent, config, None

    judge_key = read_model_auth_key("judge_api-key")
    judge_url = read_model_auth_key("judge_url")
    if judge_url and not judge_key:
        raise ValueError("judge_url in the model auth Secret requires judge_api-key")
    config.eval_model = params.judge_model.strip()
    config.eval_model_base_url = judge_url or spec.model.url
    config.eval_api_key = judge_key or target_key or "local"
    try:
        judge = create_judge_llm(config)
    except Exception as exc:
        error = _safe_error(exc, EvalRedactor(target_key, judge_key))
    else:
        return agent, config, judge
    raise error


async def _attempts(
    goldens: tuple[Golden, ...],
    model: AgentModelSpec,
    config: SkillEvalConfig,
    judge: Any,
    root: Path,
    recorder: EvalRecorder,
    attempts: list[AttemptOutcome],
    *,
    turn_timeout_s: int,
    trace_exporter: MlflowTraceExporter | None,
) -> None:
    tracing = setup_tracing(exporter=trace_exporter)
    first_error = None
    try:
        for golden in goldens:
            try:
                outcome = await run_attempt(
                    golden,
                    model,
                    config=config,
                    recorder=recorder,
                    judge=judge,
                    results_root=root,
                    tracing=tracing,
                    turn_timeout_s=turn_timeout_s,
                )
                attempts.append(outcome)
                if outcome.outcome == OUTCOME_HARNESS_ERROR:
                    raise RuntimeError(f"Skill harness failed during {outcome.error_stage}")
            except Exception as exc:
                if golden.skill != "navigator-deploy":
                    raise
                # Keep the approved and decline branches independently reportable.
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
    finally:
        tracing.shutdown()


def _phase(callbacks: JobCallbacks, phase: JobPhase) -> None:
    callbacks.report_status(JobStatusUpdate(status=JobStatus.RUNNING, phase=phase))


def _safe_error(error: Exception, redactor: EvalRedactor) -> Exception:
    original = str(error)
    message = redactor.text(original)
    return error if message == original else RuntimeError(message)


def _failed(
    callbacks: JobCallbacks, code: str, error: Exception, redactor: EvalRedactor | None = None
) -> Exception:
    redactor = redactor or EvalRedactor(
        os.environ.get("ENMAAS_KEY"), os.environ.get("MLFLOW_TRACKING_TOKEN")
    )
    safe_error = _safe_error(error, redactor)
    callbacks.report_status(
        JobStatusUpdate(
            status=JobStatus.FAILED,
            error_message=MessageInfo(message=str(safe_error), message_code=code),
        )
    )
    return safe_error


def _persist(
    callbacks: JobCallbacks,
    results: JobResults,
    spec: JobSpec,
    root: Path,
    trace_exporter: MlflowTraceExporter | None,
) -> None:
    artifacts = [
        MlflowFileArtifact(
            path=file.relative_to(root).as_posix(),
            local_path=file,
            content_type="application/jsonl" if file.suffix == ".jsonl" else "application/json",
        )
        for file in sorted(root.rglob("*"))
        if file.is_file()
    ]
    # The SDK reports a failed status itself if save raises.
    results.mlflow_run_id = callbacks.mlflow.save(results, spec, artifacts=artifacts)
    if spec.experiment_name and not results.mlflow_run_id:
        error = RuntimeError("MLflow did not return a run ID for the requested experiment")
        _failed(callbacks, "mlflow_save_failed", error)
        raise error
    if (
        trace_exporter is not None
        and results.mlflow_run_id
        and (failures := trace_exporter.publish(results.mlflow_run_id))
    ):
        results.additional_info = {
            **(results.additional_info or {}),
            "mlflow_trace_export_errors": failures,
        }
    if spec.exports and spec.exports.oci:
        _phase(callbacks, JobPhase.PERSISTING_ARTIFACTS)
        try:
            results.oci_artifact = callbacks.create_oci_artifact(
                OCIArtifactSpec(files_path=root, coordinates=spec.exports.oci.coordinates)
            )
        except Exception as exc:
            raise _failed(callbacks, "skill_eval_oci_export_failed", exc) from None


class SkillAdapter(FrameworkAdapter):
    def run_benchmark_job(self, spec: JobSpec, callbacks: JobCallbacks) -> JobResults:
        # Keep the optional trace spool open until the job exits.
        with ExitStack() as resources:
            trace_exporter = None
            if (
                self.settings.mode == EvalHubMode.K8S
                and spec.experiment_name
                and not otlp_endpoint()
            ):
                try:
                    uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
                    url = urlsplit(uri)
                    if (
                        url.scheme in {"http", "https"}
                        and url.hostname in {"localhost", "127.0.0.1", "::1"}
                        and url.port != 0
                        and url.username is None
                        and url.path in {"", "/"}
                        and not (url.query or url.fragment)
                    ):
                        from evals.evalhub.mlflow_traces import MlflowTraceExporter

                        spool = resources.enter_context(tempfile.TemporaryFile(buffering=0))
                        trace_exporter = MlflowTraceExporter(
                            spool, uri, os.environ.get("MLFLOW_WORKSPACE", "")
                        )
                except (ImportError, OSError, ValueError) as exc:
                    logger.warning("Could not configure MLflow trace export: %s", exc)
            return self._run_job(spec, callbacks, trace_exporter)

    def _run_job(
        self,
        spec: JobSpec,
        callbacks: JobCallbacks,
        trace_exporter: MlflowTraceExporter | None,
    ) -> JobResults:
        started = time.monotonic()
        _phase(callbacks, JobPhase.INITIALIZING)
        setup_error = None
        try:
            os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
            configure_deepeval()
            goldens = goldens_for(spec.benchmark_id)
            if not goldens:
                raise ValueError("Unknown benchmark ID. Use navigator or navigator-deploy")
            if spec.num_examples is not None and spec.num_examples > 0:
                goldens = goldens[: spec.num_examples]
            if missing := skill_files_exist():
                raise RuntimeError(f"Missing skill files: {', '.join(sorted(set(missing)))}")

            params = Parameters.model_validate(spec.parameters)
            primary = spec.primary_score or PrimaryScore(
                metric=JUDGED_PASS_RATE if params.judge else CHECKS_PASS_RATE
            )
            if primary.metric != CHECKS_PASS_RATE and (
                not params.judge or primary.metric not in (JUDGED_PASS_RATE, SKILL_SCORE_V1)
            ):
                raise ValueError("The requested primary metric is unavailable in this mode")
            model, config, judge = _connections(spec, params)
            job_path = self.settings.resolved_job_spec_path
            local_dir = (
                self.local_jobs_base_path if job_path.parts[-2:] == ("meta", "job.json") else None
            )
            root = Path(tempfile.mkdtemp(prefix="rhoai-skills-", dir=local_dir))
            revision = os.environ.get("RHOAI_EVAL_SOURCE_REVISION")
            recorder = EvalRecorder(
                config,
                path=root / "skill_history.jsonl",
                git=GitRecord(commit=revision, branch="unknown") if revision else None,
            )
            logger.info(
                "Results directory for job %s benchmark %d, run %s: %s",
                spec.id,
                spec.benchmark_index,
                recorder.run_id,
                root,
            )
        except Exception as exc:
            setup_error = _failed(callbacks, "skill_eval_setup_failed", exc)
        if setup_error is not None:
            raise setup_error

        _phase(callbacks, JobPhase.RUNNING_EVALUATION)
        attempts: list[AttemptOutcome] = []
        harness_error: Exception | None = None
        try:
            asyncio.run(
                _attempts(
                    goldens,
                    model,
                    config,
                    judge,
                    root,
                    recorder,
                    attempts,
                    turn_timeout_s=params.turn_timeout_s,
                    trace_exporter=trace_exporter,
                )
            )
        except Exception as exc:
            harness_error = exc
            logger.error(
                "Skill harness failed (%s); retaining attempt files in %s", type(exc).__name__, root
            )

        _phase(callbacks, JobPhase.POST_PROCESSING)
        count = len(attempts)
        scores: dict[str, float] = {}
        if harness_error is None:
            scores[CHECKS_PASS_RATE] = (
                sum(a.eligible and a.routing_ok and a.report.passed for a in attempts) / count
            )
            if params.judge:
                scores[JUDGED_PASS_RATE] = sum(a.passed for a in attempts) / count
        additional_info: dict[str, Any] = {
            "skill_run_id": recorder.run_id,
            "selected_example_n": len(goldens),
        }
        by_golden = {a.golden.id: a for a in attempts}
        scenarios = []
        for golden in goldens:
            attempt = by_golden.get(golden.id)
            verdict = attempt.verdict if attempt is not None else None
            scenarios.append(
                {
                    "golden_id": golden.id,
                    "attempt_id": attempt.attempt_id if attempt is not None else None,
                    "scoring_id": attempt.scoring_id if attempt is not None else None,
                    "goal_result": verdict.goal_result if verdict is not None else None,
                    "tool_result": verdict.tool_result if verdict is not None else None,
                    "evidence_level": verdict.evidence_level if verdict is not None else None,
                    "outcome_class": verdict.outcome_class if verdict is not None else None,
                }
            )
        additional_info["scenarios"] = scenarios
        for name, attribute in (
            (GOAL_PASS_RATE, "goal_result"),
            (TOOL_PASS_RATE, "tool_result"),
        ):
            values = [scenario[attribute] for scenario in scenarios]
            known = [value for value in values if isinstance(value, bool)]
            additional_info[f"{attribute}_n"] = len(known)
            if harness_error is None and known:
                scores[name] = sum(known) / len(known)
        scoring_error = None
        if params.judge and harness_error is None:
            graded, issues = score_judged_attempts(
                spec.benchmark_id, ((a.metrics, a.passed) for a in attempts)
            )
            grading_info = {
                "version": SKILL_SCORE_V1,
                "complete_attempt_n": count - len(issues),
                "selected_attempt_n": len(goldens),
                "issues": {attempts[i].golden.id: reason for i, reason in issues.items()},
            }
            additional_info[SKILL_SCORE_V1] = grading_info
            if graded and count == len(goldens):
                scores.update(graded)
            else:
                grading_info["reason"] = "Incomplete rubric score coverage"
                if primary.metric == SKILL_SCORE_V1:
                    scoring_error = ValueError("skill_score_v1 requires complete rubric scores")
                    # Failed jobs do not publish result metadata through the SDK.
                    (root / "skill_scoring.json").write_text(
                        json.dumps(grading_info, indent=2), encoding="utf-8"
                    )
        results = JobResults(
            id=spec.id,
            benchmark_id=spec.benchmark_id,
            benchmark_index=spec.benchmark_index,
            model_name=spec.model.name,
            results=[
                EvaluationResult(metric_name=name, metric_value=score)
                for name, score in scores.items()
            ],
            num_examples_evaluated=count,
            duration_seconds=time.monotonic() - started,
            primary_score=primary if primary.metric in scores else None,
            overall_score=scores.get(primary.metric),
            additional_info=additional_info,
        )
        if harness_error is None or any(root.iterdir()):
            _persist(callbacks, results, spec, root, trace_exporter)
        if harness_error is not None:
            raise _failed(
                callbacks,
                "skill_eval_harness_failed",
                harness_error,
                EvalRedactor(model.resolved_api_key, config.eval_api_key),
            ) from None
        if scoring_error is not None:
            raise _failed(callbacks, "skill_eval_scoring_failed", scoring_error) from None
        return results
