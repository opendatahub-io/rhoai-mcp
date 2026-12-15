"""Tests for the harness-stack pre-flight (RHAI-152086).

The pre-flight gates models before they earn eval rows, exercising the full
harness (pydantic-ai agent + stdio rhoai-mcp + Skills). These tests cover the
pure check logic over crafted scenario outcomes; the live harness run is the
integration seam, verified separately with a real EnMaaS key.
"""

from __future__ import annotations

from typing import Any

import pytest
from evals.agent import preflight as pf
from evals.agent.models import AgentModelSpec
from evals.agent.transcript import ToolCallRecord


def _spec(**overrides: Any) -> AgentModelSpec:
    base: dict[str, Any] = {
        "id": "test-model",
        "model_name": "test-model-v1",
        "base_url": "https://example.test/v1",
        "api_key_env": "TEST_MODEL_KEY",
        "api": "responses",
    }
    base.update(overrides)
    return AgentModelSpec(**base)


def _call(
    name: str = "list_projects",
    *,
    outcome: str = "success",
    error: str | None = None,
    call_id: str = "call_1",
) -> ToolCallRecord:
    return ToolCallRecord(
        call_id=call_id,
        name=name,
        raw_name=name,
        arguments={},
        kind="mcp",
        turn_index=0,
        result_text="ok",
        structured_result={},
        outcome=outcome,
        error=error,
    )


def _outcome(
    *,
    tool_calls: list[ToolCallRecord] | None = None,
    final_output: str = "OK",
    error: str | None = None,
    error_stage: str | None = None,
    outcome: str = "evaluated",
) -> pf.ScenarioOutcome:
    return pf.ScenarioOutcome(
        outcome=outcome,
        error=error,
        error_stage=error_stage,
        final_output=final_output,
        tool_calls=tool_calls or [],
        elapsed_s=1.0,
    )


class TestCheckBasicCompletion:
    def test_evaluated_with_output_passes(self) -> None:
        r = pf.check_basic_completion(_outcome())
        assert r.status == "pass"

    def test_error_fails_with_stage_and_cause(self) -> None:
        r = pf.check_basic_completion(
            _outcome(error="ModelHTTPError: 401", error_stage="agent_run")
        )
        assert r.status == "fail"
        assert "agent_run" in r.detail
        assert "401" in r.detail

    def test_non_evaluated_outcome_fails(self) -> None:
        r = pf.check_basic_completion(_outcome(outcome="model_failure"))
        assert r.status == "fail"
        assert "model_failure" in r.detail

    def test_empty_output_fails(self) -> None:
        r = pf.check_basic_completion(_outcome(final_output=""))
        assert r.status == "fail"


class TestCheckToolResultRoundtrip:
    def test_successful_call_with_output_passes(self) -> None:
        r = pf.check_tool_result_roundtrip(
            _outcome(tool_calls=[_call()], final_output="projects: a, b")
        )
        assert r.status == "pass"
        assert "list_projects" in r.detail

    def test_failed_tool_call_fails_with_names_and_errors(self) -> None:
        """Simulates merged-argument corruption: the tool call fails."""
        r = pf.check_tool_result_roundtrip(
            _outcome(
                tool_calls=[_call(outcome="failed", error="arguments are not a JSON object")],
                final_output="",
            )
        )
        assert r.status == "fail"
        assert "list_projects" in r.detail
        assert "arguments are not a JSON object" in r.detail

    def test_no_tool_call_fails(self) -> None:
        r = pf.check_tool_result_roundtrip(_outcome())
        assert r.status == "fail"
        assert "no successful MCP tool call" in r.detail

    def test_no_final_output_fails(self) -> None:
        r = pf.check_tool_result_roundtrip(_outcome(tool_calls=[_call()], final_output=""))
        assert r.status == "fail"

    def test_scenario_error_fails_with_cause(self) -> None:
        """Simulates a translation layer breaking the follow-up turn."""
        r = pf.check_tool_result_roundtrip(
            _outcome(error="ModelHTTPError: 400 missing thought_signature", error_stage="agent_run")
        )
        assert r.status == "fail"
        assert "thought_signature" in r.detail


class TestCheckParallelToolCalls:
    def test_two_distinct_tools_pass(self) -> None:
        r = pf.check_parallel_tool_calls(
            _outcome(
                tool_calls=[
                    _call("list_projects"),
                    _call("list_serving_runtimes", call_id="call_2"),
                ]
            )
        )
        assert r.status == "pass"

    def test_single_tool_is_info(self) -> None:
        r = pf.check_parallel_tool_calls(_outcome(tool_calls=[_call()]))
        assert r.status == "info"

    def test_two_calls_same_tool_is_info(self) -> None:
        """Two calls to the same tool do not exercise the parallel path."""
        r = pf.check_parallel_tool_calls(_outcome(tool_calls=[_call(), _call(call_id="call_2")]))
        assert r.status == "info"

    def test_no_successful_call_fails(self) -> None:
        r = pf.check_parallel_tool_calls(
            _outcome(tool_calls=[_call(outcome="failed", error="boom")])
        )
        assert r.status == "fail"

    def test_scenario_error_fails(self) -> None:
        r = pf.check_parallel_tool_calls(_outcome(error="boom", error_stage="agent_run"))
        assert r.status == "fail"


class TestPreflightSpec:
    async def test_full_battery_verdicts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_MODEL_KEY", "sk-test")

        async def fake_run(spec: Any, prompt: str, run_id: str) -> pf.ScenarioOutcome:  # noqa: ARG001
            if prompt is pf.BASIC_PROMPT:
                return _outcome()
            if prompt is pf.ROUNDTRIP_PROMPT:
                return _outcome(tool_calls=[_call()], final_output="done")
            return _outcome(
                tool_calls=[_call(), _call("list_serving_runtimes", call_id="call_2")],
                final_output="done",
            )

        monkeypatch.setattr(pf, "_run_scenario", fake_run)
        report = await pf.preflight_spec(_spec())
        assert report.verdict == "evaluable"
        assert [c.name for c in report.checks] == [
            "basic_completion",
            "tool_result_roundtrip",
            "parallel_tool_calls",
        ]
        statuses = {c.name: c.status for c in report.checks}
        assert statuses == {
            "basic_completion": "pass",
            "tool_result_roundtrip": "pass",
            "parallel_tool_calls": "pass",
        }

    async def test_roundtrip_failure_marks_not_evaluable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEST_MODEL_KEY", "sk-test")

        async def fake_run(spec: Any, prompt: str, run_id: str) -> pf.ScenarioOutcome:  # noqa: ARG001
            if prompt is pf.BASIC_PROMPT:
                return _outcome()
            return _outcome(
                error="ModelHTTPError: 400 missing thought_signature", error_stage="agent_run"
            )

        monkeypatch.setattr(pf, "_run_scenario", fake_run)
        report = await pf.preflight_spec(_spec())
        assert report.verdict == "not_evaluable"
        failed = [c for c in report.checks if c.status == "fail"]
        assert failed and "thought_signature" in failed[0].detail

    async def test_missing_credential_fails_without_running_scenarios(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TEST_MODEL_KEY", raising=False)

        async def unexpected_run(spec: Any, prompt: str, run_id: str) -> pf.ScenarioOutcome:  # noqa: ARG001
            raise AssertionError("scenarios must not run without credentials")

        monkeypatch.setattr(pf, "_run_scenario", unexpected_run)
        report = await pf.preflight_spec(_spec())
        assert report.verdict == "not_evaluable"
        assert report.checks[0].name == "credentials"


class TestMain:
    def test_exit_nonzero_when_not_evaluable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_MODEL_KEY", "sk-test")

        async def fake_run(spec: Any, prompt: str, run_id: str) -> pf.ScenarioOutcome:  # noqa: ARG001
            return _outcome(error="connection refused", error_stage="agent_run")

        monkeypatch.setattr(pf, "_run_scenario", fake_run)
        monkeypatch.setattr(pf, "SPECS", {"test-model": _spec()}, raising=False)
        import evals.agent.models as agent_models

        monkeypatch.setitem(agent_models.SPECS, "test-model", _spec())

        assert pf.main(["--models", "test-model"]) == 1

    def test_exit_zero_when_evaluable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_MODEL_KEY", "sk-test")

        async def fake_run(spec: Any, prompt: str, run_id: str) -> pf.ScenarioOutcome:  # noqa: ARG001
            if prompt is pf.BASIC_PROMPT:
                return _outcome()
            return _outcome(tool_calls=[_call()], final_output="done")

        monkeypatch.setattr(pf, "_run_scenario", fake_run)
        monkeypatch.setattr(pf, "SPECS", {"test-model": _spec()}, raising=False)
        import evals.agent.models as agent_models

        monkeypatch.setitem(agent_models.SPECS, "test-model", _spec())

        assert pf.main(["--models", "test-model"]) == 0
