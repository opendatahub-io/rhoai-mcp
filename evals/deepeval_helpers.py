"""Helpers to convert LCS results into DeepEval test cases."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import yaml
from deepeval.test_case import (
    ConversationalTestCase,
    LLMTestCase,
    MCPServer,
    MCPToolCall,
    Turn,
)
from mcp.types import CallToolResult, TextContent, Tool

from evals.agent.transcript import LOAD_CAPABILITY_ARG_KEYS, AgentTranscript, ToolCallRecord
from evals.lcs_client import LCSResult
from evals.skills.agreement import mapping

logger = logging.getLogger(__name__)


class NothingToScoreError(ValueError):
    """Raised when a transcript has no turns and so cannot be scored.

    A harness error can legitimately end an attempt before any message exists
    (failed agent construction, failed MCP handshake). The artifact is still
    saved, but DeepEval rejects an empty ``ConversationalTestCase``, so callers
    must record ``n/a`` with the missing precondition rather than a zero score.
    """


async def fetch_tool_schemas(rhoai_mcp_url: str, transport: str = "sse") -> list[Tool]:
    """Fetch tool schemas from a running rhoai-mcp server.

    Args:
        rhoai_mcp_url: Base URL of the rhoai-mcp server (e.g. http://localhost:8000).
        transport: MCP transport to use: 'streamable-http' or 'sse'.

    Returns:
        List of mcp.types.Tool objects.
    """
    from mcp import ClientSession

    base = rhoai_mcp_url.rstrip("/")
    if transport == "sse":
        from mcp.client.sse import sse_client

        client_context = sse_client(f"{base}/sse")
    elif transport == "streamable-http":
        from mcp.client.streamable_http import streamable_http_client

        client_context = streamable_http_client(f"{base}/mcp")
    else:
        raise ValueError(f"Unsupported transport {transport!r}: must be 'sse' or 'streamable-http'")

    async with client_context as streams:
        read_stream, write_stream = streams[0], streams[1]
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.list_tools()

    logger.info(f"Fetched {len(result.tools)} tool schemas from {rhoai_mcp_url}")
    return list(result.tools)


def build_mcp_server_from_schemas(tool_schemas: list[Tool]) -> MCPServer:
    """Build a DeepEval MCPServer from pre-fetched tool schemas.

    Args:
        tool_schemas: List of mcp.types.Tool objects.

    Returns:
        MCPServer instance for DeepEval metrics.
    """
    return MCPServer(
        server_name="rhoai-mcp",
        available_tools=tool_schemas,
    )


def _lcs_tool_call_to_deepeval(tc: Any) -> MCPToolCall:
    """Convert an LCSToolCall to a DeepEval MCPToolCall."""
    result_text = str(tc.result)
    # Strip server_label from args - it's injected by LCS infrastructure
    # and is not part of the tool's input schema
    args = {k: v for k, v in tc.arguments.items() if k != "server_label"}
    return MCPToolCall(
        name=tc.name,
        args=args,
        result=CallToolResult(
            content=[TextContent(type="text", text=result_text)],
            structured_content={"result": result_text},
        ),
    )


def lcs_result_to_conversational_test_case(
    result: LCSResult,
    mcp_server: MCPServer,
) -> ConversationalTestCase:
    """Convert an LCSResult into a DeepEval ConversationalTestCase.

    Maps the reconstructed message history into Turn objects, attaching
    MCPToolCall records to assistant turns that made tool calls.
    """
    turns: list[Turn] = []
    tc_index = 0

    for msg in result.messages:
        role = msg.get("role", "")

        if role == "user":
            turns.append(Turn(role="user", content=msg.get("content", "")))

        elif role == "assistant":
            content = msg.get("content") or ""
            tool_calls_in_msg = msg.get("tool_calls") or []

            mcp_tools_called = []
            for _ in tool_calls_in_msg:
                if tc_index < len(result.tool_calls):
                    mcp_tools_called.append(_lcs_tool_call_to_deepeval(result.tool_calls[tc_index]))
                    tc_index += 1

            if mcp_tools_called:
                # No _mcp_interaction assignment: as of deepeval 4.3.1 it is a
                # derived read-only property that is already True whenever
                # mcp_tools_called is non-empty, and assigning to it raises.
                turns.append(
                    Turn(
                        role="assistant",
                        content=content,
                        mcp_tools_called=mcp_tools_called,
                    )
                )
            else:
                turns.append(Turn(role="assistant", content=content))

        # Skip "tool" role messages - represented in MCPToolCall.result

    return ConversationalTestCase(
        turns=turns,
        mcp_servers=[mcp_server],
    )


def _record_to_mcp_tool_call(record: ToolCallRecord) -> MCPToolCall:
    """Convert a shared-contract tool call into a typed DeepEval MCPToolCall.

    DeepEval validates by isinstance against ``mcp.types``, so the result must be
    a real ``CallToolResult``; a dict-shaped result is rejected. Structured
    content and the error flag are preserved rather than flattened to a string,
    since ``MultiTurnMCPUseMetric`` scores arguments as well as tool choice.
    """
    structured = record.structured_result
    payload = structured if structured is not None else record.result_text
    return MCPToolCall(
        name=record.name,
        args=record.arguments,
        result=CallToolResult(
            content=[TextContent(type="text", text=record.result_text or "")],
            # DeepEval reads ``structuredContent["result"]`` unconditionally
            # (metrics/mcp/utils.py: no .get(), no fallback), so the payload
            # must be wrapped under that key or every MCP metric raises
            # KeyError before the judge is even called. Passing the raw tool
            # result straight through looks more faithful but breaks scoring.
            # (The wire key stays camelCase via by_alias serialization; this
            # is the mcp 2.x Python attribute name.)
            structured_content={"result": payload},
            is_error=record.is_error,
        ),
    )


#: Tool arguments are rendered in full up to this length. Truncating silently
#: made a fidelity judge report the agent's tool calls as "malformed or
#: truncated" and dock the score for it — the rubric was grading our rendering,
#: not the agent. When truncation is unavoidable it is now labelled as ours.
MAX_RENDERED_ARGS = 1500

# Give the content-only fidelity judge the fields needed to verify the plan,
# runtime prerequisite and final claims without including entire payloads.
_FIDELITY_RESULT_FIELDS = {
    "plan_deployment": (
        "ready",
        "model_id",
        "namespace",
        "runtime",
        "issues",
        "warnings",
        "storage_uri",
        "runtime_needs_creation",
        "template_to_instantiate",
        "suggested_deploy_params",
        "error",
    ),
    "create_serving_runtime": ("success", "runtime_name", "namespace", "error"),
    "execute_deployment": ("deployed", "name", "namespace", "status", "error"),
    "get_inference_service": ("name", "namespace", "status", "error"),
    "get_model_endpoint": ("name", "status", "url", "error"),
    "test_model_endpoint": ("name", "status", "accessible", "issues", "error"),
}


def _render_args(arguments: dict[str, Any]) -> str:
    """Render tool arguments for a content-only rubric, truncation made explicit."""
    rendered = json.dumps(arguments, ensure_ascii=False)
    if len(rendered) <= MAX_RENDERED_ARGS:
        return rendered
    return f"{rendered[:MAX_RENDERED_ARGS]}… <args truncated for display, call was complete>"


def _planned_inference_service(result: dict[str, Any]) -> dict[str, Any]:
    """Project only the settings needed to judge a customer-facing plan."""
    manifest = mapping(result.get("configs")).get("inferenceservice")
    if not isinstance(manifest, str):
        return {}
    try:
        service = mapping(yaml.safe_load(manifest))
    except yaml.YAMLError:
        return {}
    if service.get("kind") != "InferenceService":
        return {}
    predictor = mapping(mapping(service.get("spec")).get("predictor"))
    planned = {
        key: predictor[key]
        for key in ("minReplicas", "maxReplicas")
        if type(predictor.get(key)) is int
    }
    containers = predictor.get("containers")
    if not isinstance(containers, list):
        return planned
    container_settings = []
    for container in containers:
        entry = mapping(container)
        resources = mapping(entry.get("resources"))
        settings: dict[str, Any] = {}
        for section in ("requests", "limits"):
            quantities = mapping(resources.get(section))
            values = {
                key: quantities[key]
                for key in ("cpu", "memory", "nvidia.com/gpu")
                if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:[a-zA-Z]{1,2})?", str(quantities.get(key)))
            }
            if values:
                settings[section] = values
        args = entry.get("args")
        if isinstance(args, list):
            for arg in args:
                if isinstance(arg, str) and (
                    match := re.fullmatch(
                        r"--(max-model-len|gpu-memory-utilization)=([0-9]+(?:\.[0-9]+)?)", arg
                    )
                ):
                    settings[match[1]] = match[2]
        if settings:
            container_settings.append(settings)
    if container_settings:
        planned["containers"] = container_settings
    return planned


def _render_fidelity_call(call: ToolCallRecord) -> str:
    rendered = f"[called tool: {call.name}({_render_args(call.arguments)})"
    rendered += " -> ERROR]" if call.is_error else "]"
    fields = _FIDELITY_RESULT_FIELDS.get(call.name)
    if fields is not None and isinstance(call.structured_result, dict):
        evidence = {
            key: call.structured_result[key] for key in fields if key in call.structured_result
        }
        if call.name == "plan_deployment" and (
            planned := _planned_inference_service(call.structured_result)
        ):
            evidence["planned_inference_service_from_yaml"] = planned
        rendered += (
            f"\n[internal tool result: {call.name}, call_id={call.call_id}; "
            "not customer-visible prose] " + json.dumps(evidence, ensure_ascii=False)
        )
    return rendered


def _render_skill_load(call: ToolCallRecord) -> str:
    skill = next(
        (str(call.arguments[key]) for key in LOAD_CAPABILITY_ARG_KEYS if call.arguments.get(key)),
        call.name,
    )
    if not call.is_error:
        return f"[loaded skill: {skill}]"
    outcome = call.outcome or "incomplete"
    diagnostic = call.error or call.result_text
    detail = f"; {diagnostic}" if diagnostic else ""
    return f"[skill load: {skill}; outcome: {outcome}{detail}]"


def transcript_to_conversational_test_case(
    transcript: AgentTranscript,
    mcp_server: MCPServer,
    *,
    include_skill_body: bool = False,
    skill: str | None = None,
    annotate_tool_calls: bool = False,
) -> ConversationalTestCase:
    """Build a DeepEval conversational test case from a shared transcript.

    Calls are already matched to their own turn by call ID upstream, and harness
    tools are already separated from MCP tools, so this is a straight mapping.

    Args:
        transcript: The adapted transcript, normally rebuilt from the saved
            attempt artifact so live scoring and re-scoring share one path.
        mcp_server: Tool schemas captured from the same server session.
        include_skill_body: Whether to prepend the skill instructions the model
            actually received. Required for the skill-fidelity rubric, which
            cannot judge adherence to a document it has not been shown; left off
            for the MCP metrics, which only score tool use.
        skill: Which loaded skill's body to include. Defaults to the first one.

    Returns:
        A ``ConversationalTestCase`` whose assistant turns carry only genuine MCP
        interactions. Skill loading stays visible as conversational context but
        is never counted as an MCP tool call.
    """
    if not transcript.turns:
        raise NothingToScoreError(
            "transcript has no turns; the attempt produced no conversation "
            "(check ConversationResult.outcome and error_stage)"
        )

    turns: list[Turn] = []
    # The skill body is inserted *after* the opening user turn, not before it.
    # DeepEval builds a unit's `task` by consuming leading user turns and
    # stopping at the first non-user turn, so prepending an assistant turn would
    # leave the first unit with an empty task and demote the real opening
    # message to a step. Placing it after is also truthful: the agent loaded the
    # skill in response to that first message.
    pending_body = transcript.skill_body(skill) if include_skill_body else None

    for source in transcript.turns:
        if source.role == "user":
            turns.append(Turn(role="user", content=source.content))
            if pending_body:
                turns.append(
                    Turn(
                        role="assistant",
                        content=(f"[skill instructions delivered to the agent]\n\n{pending_body}"),
                    )
                )
                pending_body = None
            continue

        mcp_tools_called = [_record_to_mcp_tool_call(c) for c in source.mcp_tool_calls]
        content = source.content
        if source.harness_tool_calls:
            # Harness calls are excluded from MCP interactions, so render every
            # load and its outcome even when the turn also contains text or MCP calls.
            rendered = "\n".join(_render_skill_load(c) for c in source.harness_tool_calls)
            content = f"{content}\n{rendered}" if content else rendered

        if annotate_tool_calls and source.mcp_tool_calls:
            # Render tool calls into the content so a rubric scored on ROLE and
            # CONTENT can see them. MultiTurnParams.MCP_TOOLS cannot be used for
            # this: it looks for a case-level attribute that does not exist.
            rendered = "\n".join(_render_fidelity_call(c) for c in source.mcp_tool_calls)
            content = f"{content}\n{rendered}" if content else rendered

        if mcp_tools_called:
            turns.append(Turn(role="assistant", content=content, mcp_tools_called=mcp_tools_called))
        elif content:
            turns.append(Turn(role="assistant", content=content))

    return ConversationalTestCase(turns=turns, mcp_servers=[mcp_server])


def lcs_result_to_single_turn_test_case(
    result: LCSResult,
    mcp_server: MCPServer,
) -> LLMTestCase:
    """Convert an LCSResult into a single-turn LLMTestCase.

    Used for simpler scenarios where multi-turn tracking isn't needed.
    """
    mcp_tools_called = [_lcs_tool_call_to_deepeval(tc) for tc in result.tool_calls]

    return LLMTestCase(
        input=result.task,
        actual_output=result.final_output,
        mcp_servers=[mcp_server],
        mcp_tools_called=mcp_tools_called,
    )
