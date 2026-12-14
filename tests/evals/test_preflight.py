"""Tests for the EnMaaS per-model pre-flight (RHAI-152086).

The pre-flight gates models before they earn eval rows: failures must be
verdict-accurate and cause-carrying, and the corruption signatures from the
closed LCS-path campaign must be detected deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

import pytest
from evals.agent import preflight as pf
from evals.agent.models import AgentModelSpec


def _spec(**overrides: Any) -> AgentModelSpec:
    base: dict[str, Any] = {
        "id": "test-model",
        "model_name": "test-model-v1",
        "base_url": "https://example.test/v1",
        "api_key_env": "TEST_MODEL_KEY",
        "api": "chat",
    }
    base.update(overrides)
    return AgentModelSpec(**base)


@dataclass
class _Fn:
    """A function-like object with attributes (tool-call function)."""

    arguments: str = '{"event": "hello"}'
    name: str = "send_event"


@dataclass
class _ToolCall:
    id: str = "call_1"
    type: str = "function"
    function: _Fn = field(default_factory=_Fn)

    def model_dump(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "function": {"name": self.function.name, "arguments": self.function.arguments},
        }


@dataclass
class _Message:
    content: str = ""
    tool_calls: list[_ToolCall] = field(default_factory=list)


@dataclass
class _Choice:
    message: _Message
    finish_reason: str = "stop"


def _resp(choices: list[_Choice], usage: Any = None) -> MagicMock:
    r = MagicMock()
    r.choices = choices
    r.usage = usage
    return r


def _stream_with_usage(usage: Any) -> MagicMock:
    """A streaming response whose iteration yields one usage chunk."""
    chunk = MagicMock()
    chunk.usage = usage
    stream = MagicMock()
    stream.__iter__ = lambda _self: iter([chunk])
    return stream


class TestCheckForcedToolCall:
    def test_well_formed_call_passes(self) -> None:
        client = MagicMock()
        client.chat.completions.create.return_value = _resp(
            [_Choice(_Message(tool_calls=[_ToolCall()]))]
        )
        result, resp = pf.check_forced_tool_call(client, "m")
        assert result.status == "pass"
        assert resp is not None

    def test_no_call_under_forced_choice_fails(self) -> None:
        client = MagicMock()
        client.chat.completions.create.return_value = _resp([_Choice(_Message())])
        result, _ = pf.check_forced_tool_call(client, "m")
        assert result.status == "fail"
        assert "no tool call" in result.detail

    def test_concatenated_json_arguments_fail(self) -> None:
        """The parallel-call corruption signature: two JSON objects in one call."""
        corrupted = _ToolCall(function=_Fn(arguments='{"event": "a"}{"event": "b"}'))
        client = MagicMock()
        client.chat.completions.create.return_value = _resp(
            [_Choice(_Message(tool_calls=[corrupted]))]
        )
        result, _ = pf.check_forced_tool_call(client, "m")
        assert result.status == "fail"
        assert "corrupted arguments" in result.detail


class TestCheckParallelToolCalls:
    def test_two_intact_calls_pass(self) -> None:
        resp = _resp(
            [
                _Choice(
                    _Message(
                        tool_calls=[
                            _ToolCall(id="call_1"),
                            _ToolCall(id="call_2"),
                        ]
                    )
                )
            ]
        )
        result = pf.check_parallel_tool_calls(resp)
        assert result.status == "pass"

    def test_duplicate_ids_fail(self) -> None:
        resp = _resp(
            [
                _Choice(
                    _Message(
                        tool_calls=[
                            _ToolCall(id="call_same"),
                            _ToolCall(id="call_same"),
                        ]
                    )
                )
            ]
        )
        result = pf.check_parallel_tool_calls(resp)
        assert result.status == "fail"
        assert "duplicate" in result.detail

    def test_single_call_is_info_not_failure(self) -> None:
        resp = _resp([_Choice(_Message(tool_calls=[_ToolCall()]))])
        result = pf.check_parallel_tool_calls(resp)
        assert result.status == "info"


class TestCheckToolResultRoundtrip:
    def test_accepted_replay_passes(self) -> None:
        client = MagicMock()
        client.chat.completions.create.return_value = _resp([_Choice(_Message(content="done"))])
        forced = _resp([_Choice(_Message(tool_calls=[_ToolCall()]))])
        result = pf.check_tool_result_roundtrip(client, "m", forced, "call the tool")
        assert result.status == "pass"
        # the replay must carry the verbatim tool call (model_dump preserves extras)
        sent = client.chat.completions.create.call_args.kwargs["messages"]
        assert sent[1]["tool_calls"] == [_ToolCall().model_dump()]

    def test_rejected_replay_fails_with_cause(self) -> None:
        """Simulates a translation layer dropping thought_signature extras."""
        client = MagicMock()
        client.chat.completions.create.side_effect = RuntimeError(
            "400 Function call is missing a thought_signature"
        )
        forced = _resp([_Choice(_Message(tool_calls=[_ToolCall()]))])
        result = pf.check_tool_result_roundtrip(client, "m", forced, "call the tool")
        assert result.status == "fail"
        assert "thought_signature" in result.detail

    def test_skips_when_no_call_to_replay(self) -> None:
        forced = _resp([_Choice(_Message())])
        result = pf.check_tool_result_roundtrip(MagicMock(), "m", forced, "call the tool")
        assert result.status == "skipped"


class TestPreflightSpec:
    def test_chat_api_spec_full_battery(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_MODEL_KEY", "sk-test")

        client = MagicMock()
        # basic completion
        ok = _resp([_Choice(_Message(content="OK"))])
        # forced tool call
        forced = _resp([_Choice(_Message(tool_calls=[_ToolCall()]), finish_reason="tool_calls")])
        usage = MagicMock()
        usage.prompt_tokens = 5
        usage.completion_tokens = 3
        client.chat.completions.create.side_effect = [ok, forced, ok, _stream_with_usage(usage)]

        monkeypatch.setattr("openai.OpenAI", lambda **_kw: client)
        report = pf.preflight_spec(_spec())
        assert report.verdict == "evaluable"
        names = [c.name for c in report.checks]
        assert names == [
            "basic_completion",
            "forced_tool_call",
            "parallel_tool_calls",
            "tool_result_roundtrip",
            "usage_fields",
        ]

    def test_roundtrip_failure_marks_not_evaluable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_MODEL_KEY", "sk-test")

        client = MagicMock()
        ok = _resp([_Choice(_Message(content="OK"))])
        forced = _resp([_Choice(_Message(tool_calls=[_ToolCall()]), finish_reason="tool_calls")])
        rejected = RuntimeError("400 missing thought_signature")
        client.chat.completions.create.side_effect = [
            ok,
            forced,
            rejected,
            _stream_with_usage(MagicMock()),
        ]

        monkeypatch.setattr("openai.OpenAI", lambda **_kw: client)
        report = pf.preflight_spec(_spec())
        assert report.verdict == "not_evaluable"
        failed = [c for c in report.checks if c.status == "fail"]
        assert failed and "thought_signature" in failed[0].detail

    def test_missing_credential_fails_cleanly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TEST_MODEL_KEY", raising=False)
        report = pf.preflight_spec(_spec())
        assert report.verdict == "not_evaluable"
        assert report.checks[0].name == "credentials"

    def test_non_chat_api_spec_is_skipped(self) -> None:
        report = pf.preflight_spec(_spec(api="responses"))
        assert all(c.status == "skipped" for c in report.checks)


class TestMain:
    def test_exit_nonzero_when_not_evaluable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_MODEL_KEY", "sk-test")

        client = MagicMock()
        client.chat.completions.create.side_effect = RuntimeError("connection refused")
        monkeypatch.setattr("openai.OpenAI", lambda **_kw: client)
        monkeypatch.setattr(pf, "SPECS", {"test-model": _spec()}, raising=False)

        code = pf.main(["--models", "test-model"])
        assert code == 1

    def test_exit_zero_when_evaluable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_MODEL_KEY", "sk-test")

        client = MagicMock()
        ok = _resp([_Choice(_Message(content="OK"))])
        forced = _resp([_Choice(_Message(tool_calls=[_ToolCall()]), finish_reason="tool_calls")])
        client.chat.completions.create.side_effect = [
            ok,
            forced,
            ok,
            _stream_with_usage(MagicMock()),
        ]
        monkeypatch.setattr("openai.OpenAI", lambda **_kw: client)
        monkeypatch.setattr(pf, "SPECS", {"test-model": _spec()}, raising=False)

        code = pf.main(["--models", "test-model"])
        assert code == 0
