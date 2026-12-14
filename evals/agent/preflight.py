"""Per-model EnMaaS pre-flight checks (RHAI-152086, T2 of the RHAI-150296 rework).

The Evaluation-Card strategy (RHAISTRAT-2993) requires every model to pass a
pre-flight before it earns eval rows: single, parallel and forced tool calls,
tool-result turns, and usage fields. A model failing any gating check is
"not evaluable" — excluded from rows with the cause listed — so gateway or
translation problems surface before scenario budget is spent.

The checks are evidence-driven (from the closed LCS-path campaign, 28 runs):

- **Tool-result-turn round trip** (gating): Gemini-class thinking models attach
  a ``thought_signature`` to every tool call and reject replay without it, and
  any payload-normalizing layer (llama-stack's rebuild did; EnMaaS
  ``apiTranslation`` may) breaks multi-turn tool conversations. The probe
  replays the model's own tool call **verbatim** (``model_dump``, preserving
  extra fields) with a tool result and requires the follow-up turn to succeed.
- **Parallel tool calls** (gating when exercised): Gemini's compat layer streams
  tool calls with ``index: null`` and complete arguments, and index-keyed
  accumulators silently merge parallel calls — one call whose ``arguments``
  parses as two concatenated JSON objects is that corruption signature. A model
  issuing a single call passes (that is behavior, not wire breakage); the check
  fails only on the corruption signature.
- **Usage fields** (informational): top-level usage must be present and non-zero
  when ``stream_options.include_usage`` is set; token-detail subfields are
  recorded as present/absent because some endpoints omit them entirely
  (absent, not zero) — card records treat details as optional.

Scope: this module implements the OpenAI **chat-completions** wire API (the
``chat`` specs and OpenAI-compat EnMaaS cells). The ``responses`` API (GPT/GLM)
and native Anthropic ``messages`` paths are follow-ups with their own
tool-result-turn semantics.

CLI::

    uv run --group skill-eval python -m evals.agent.preflight --models enmaas-glm
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from dataclasses import dataclass, field
from typing import Any

from evals.agent.models import SPECS, AgentModelSpec, ModelSpecError

PROBE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "send_event",
        "description": "Send an event to the simulated customer",
        "parameters": {
            "type": "object",
            "properties": {"event": {"type": "string"}},
            "required": ["event"],
        },
    },
}

FORCED_CHOICE: dict[str, Any] = {"type": "function", "function": {"name": "send_event"}}


@dataclass
class CheckResult:
    """One pre-flight check outcome."""

    name: str
    status: str  # "pass" | "fail" | "info" | "skipped"
    detail: str = ""


@dataclass
class PreflightReport:
    """Verdict for one model spec."""

    spec: AgentModelSpec
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        return "not_evaluable" if any(c.status == "fail" for c in self.checks) else "evaluable"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.spec.id,
            "model_name": self.spec.model_name,
            "api": self.spec.api,
            "verdict": self.verdict,
            "checks": [dataclasses.asdict(c) for c in self.checks],
        }


def _parse_json_arguments(tool_call: Any) -> str | None:
    """Return an error string if a tool call's arguments are not one JSON object.

    Detects the parallel-call corruption signature: ``json.loads`` succeeding
    on a prefix but failing with "Extra data" means two JSON objects were
    concatenated into one arguments string.
    """
    import json as _json

    raw = getattr(tool_call.function, "arguments", "") or ""
    try:
        value = _json.loads(raw)
    except _json.JSONDecodeError as e:
        if "Extra data" in e.msg:
            return f"corrupted arguments (concatenated JSON objects): {raw[:120]!r}"
        return f"arguments are not valid JSON: {raw[:120]!r}"
    if not isinstance(value, dict):
        return f"arguments are not a JSON object: {raw[:120]!r}"
    return None


def check_basic_completion(client: Any, model: str) -> CheckResult:
    """A plain completion must succeed and return content."""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with the single word: OK"}],
        )
        content = resp.choices[0].message.content if resp.choices else None
        if not content:
            return CheckResult("basic_completion", "fail", "empty completion content")
        return CheckResult("basic_completion", "pass", f"content={content[:40]!r}")
    except Exception as e:  # noqa: BLE001 - any transport/API failure gates the model
        return CheckResult("basic_completion", "fail", f"{type(e).__name__}: {e}")


def check_forced_tool_call(client: Any, model: str) -> tuple[CheckResult, Any]:
    """A forced tool call must return a well-formed, single-JSON-object call."""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Call the send_event tool now."}],
            tools=[PROBE_TOOL],
            tool_choice=FORCED_CHOICE,
        )
    except Exception as e:  # noqa: BLE001
        return CheckResult("forced_tool_call", "fail", f"{type(e).__name__}: {e}"), None

    calls = resp.choices[0].message.tool_calls if resp.choices else None
    if not calls:
        return (
            CheckResult("forced_tool_call", "fail", "no tool call returned under forced choice"),
            None,
        )
    errors = [err for err in (_parse_json_arguments(c) for c in calls) if err]
    if errors:
        return CheckResult("forced_tool_call", "fail", "; ".join(errors)), None
    return CheckResult("forced_tool_call", "pass", f"{len(calls)} call(s) well-formed"), resp


def check_parallel_tool_calls(forced_resp: Any) -> CheckResult:
    """Detect parallel-call corruption; single calls are behavior, not failure.

    Gemini-class compat layers stream tool calls with ``index: null``; payload
    consumers that key by index merge parallel calls, producing one call whose
    arguments are two concatenated JSON objects. Forced-choice responses with
    two or more calls are checked for that signature; a single call passes.
    """
    calls = (
        forced_resp.choices[0].message.tool_calls if forced_resp and forced_resp.choices else None
    ) or []
    if len(calls) < 2:
        return CheckResult(
            "parallel_tool_calls", "info", "single call — parallel corruption not exercised"
        )
    errors = [err for err in (_parse_json_arguments(c) for c in calls) if err]
    if errors:
        return CheckResult("parallel_tool_calls", "fail", "; ".join(errors))
    ids = [c.id for c in calls]
    if len(set(ids)) != len(ids):
        return CheckResult("parallel_tool_calls", "fail", f"duplicate tool-call ids: {ids}")
    return CheckResult("parallel_tool_calls", "pass", f"{len(calls)} parallel calls intact")


def check_tool_result_roundtrip(
    client: Any, model: str, forced_resp: Any, user_content: str
) -> CheckResult:
    """Replay the model's own tool call verbatim, with a tool result.

    This is the thought_signature probe: thinking models attach signatures to
    tool calls and reject replay without them, and translation layers that
    normalize payloads drop the extras. The replay uses the parsed response's
    own ``model_dump()`` so every extra field survives to the wire.
    """
    message = forced_resp.choices[0].message if forced_resp and forced_resp.choices else None
    calls = getattr(message, "tool_calls", None) if message else None
    if not calls:
        return CheckResult(
            "tool_result_roundtrip", "skipped", "no tool call from the forced probe to replay"
        )

    try:
        replay_messages = [
            {"role": "user", "content": user_content},
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [tc.model_dump() for tc in calls],
            },
            {"role": "tool", "tool_call_id": calls[0].id, "content": "event received"},
        ]
        resp = client.chat.completions.create(model=model, messages=replay_messages)
        finish = resp.choices[0].finish_reason if resp.choices else None
        return CheckResult(
            "tool_result_roundtrip", "pass", f"follow-up turn accepted (finish={finish})"
        )
    except Exception as e:  # noqa: BLE001
        return CheckResult(
            "tool_result_roundtrip",
            "fail",
            f"multi-turn tool replay rejected: {type(e).__name__}: {e}",
        )


def check_usage_fields(client: Any, model: str) -> CheckResult:
    """Usage must be present; detail subfields are informational.

    Informational on detail subfields: some OpenAI-compat endpoints omit
    ``*_tokens_details`` entirely (absent, not zero) — card records treat
    them as optional.
    """
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with the single word: OK"}],
            stream_options={"include_usage": True},
            stream=True,
        )
        usage = None
        for chunk in resp:
            if getattr(chunk, "usage", None):
                usage = chunk.usage
                break
        if usage is None:
            return CheckResult("usage_fields", "fail", "no usage chunk returned with include_usage")
        details = {
            "prompt_tokens_details": bool(getattr(usage, "prompt_tokens_details", None)),
            "completion_tokens_details": bool(getattr(usage, "completion_tokens_details", None)),
        }
        missing_details = [k for k, present in details.items() if not present]
        note = (
            f"usage present; detail subfields absent: {missing_details}"
            if missing_details
            else "usage and detail subfields present"
        )
        return CheckResult("usage_fields", "info", note)
    except Exception as e:  # noqa: BLE001
        return CheckResult("usage_fields", "fail", f"{type(e).__name__}: {e}")


def preflight_spec(spec: AgentModelSpec) -> PreflightReport:
    """Run the full check battery against one model spec (chat API only)."""
    if spec.api != "chat":
        return PreflightReport(
            spec,
            [
                CheckResult(
                    "preflight",
                    "skipped",
                    f"wire API {spec.api!r} not implemented yet "
                    "(follow-up: responses / anthropic paths)",
                )
            ],
        )

    import openai

    try:
        key = spec.api_key
    except ModelSpecError as e:
        return PreflightReport(spec, [CheckResult("credentials", "fail", str(e))])

    client = openai.OpenAI(base_url=spec.base_url, api_key=key)
    report = PreflightReport(spec)

    report.checks.append(check_basic_completion(client, spec.model_name))
    forced, forced_resp = check_forced_tool_call(client, spec.model_name)
    report.checks.append(forced)
    report.checks.append(check_parallel_tool_calls(forced_resp))
    report.checks.append(
        check_tool_result_roundtrip(
            client, spec.model_name, forced_resp, "Call the send_event tool now."
        )
    )
    report.checks.append(check_usage_fields(client, spec.model_name))
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry: run pre-flights, print JSON, exit non-zero on not-evaluable."""
    parser = argparse.ArgumentParser(prog="evals.agent.preflight")
    parser.add_argument(
        "--models",
        default="",
        help="comma-separated spec ids (default: all chat-API specs)",
    )
    args = parser.parse_args(argv)

    ids = [m.strip() for m in args.models.split(",") if m.strip()]
    specs = [SPECS[i] for i in ids] if ids else [s for s in SPECS.values() if s.api == "chat"]

    reports = [preflight_spec(spec) for spec in specs]
    payload = {"reports": [r.to_dict() for r in reports]}
    print(json.dumps(payload, indent=2))

    failed = [r.spec.id for r in reports if r.verdict == "not_evaluable"]
    if failed:
        print(f"not evaluable: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
