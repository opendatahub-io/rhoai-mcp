"""Customer hardware information/consent must precede every recommendation."""

from dataclasses import replace
from typing import Any, Literal

import pytest
from evals.agent.transcript import AgentTranscript, ToolCallRecord, TranscriptTurn, from_pydantic_ai
from evals.skills.checks import check_navigator
from evals.skills.goldens import DEPLOY_APPROVED, GPU_REPLY, NAVIGATOR_GOLDENS, NAVIGATOR_HAPPY_PATH

from tests.evals.test_skill_agreement import workflow

CHECK = "navigator_recommend_after_hardware_confirmation"
FULL_SLOTS = {
    key: {"model_id": f"model-{key}"}
    for key in ("top_balanced", "top_cost", "top_performance", "top_quality")
}


def conversation(
    indices: list[int], *, hardware_role: Literal["user", "assistant"] = "user"
) -> AgentTranscript:
    transcript = AgentTranscript(
        task="Support chatbot",
        final_output="",
        turns=[
            TranscriptTurn(role="user", content="Support chatbot for 50 users."),
            TranscriptTurn(role="assistant", content="Confirm the workload?"),
            TranscriptTurn(role="user", content="Confirmed."),
            TranscriptTurn(role="assistant", content="Which GPUs are available?"),
            TranscriptTurn(role=hardware_role, content=GPU_REPLY),
            TranscriptTurn(role="assistant", content="Recommendations"),
        ],
    )
    transcript.tool_calls = [
        ToolCallRecord(
            call_id=f"r{i}",
            name="recommend_model",
            raw_name="recommend_model",
            arguments={"preferred_gpu_types": ["A100-80"]},
            kind="mcp",
            turn_index=index,
        )
        for i, index in enumerate(indices)
    ]
    return transcript


def status(transcript: AgentTranscript, reply: str | None = GPU_REPLY) -> str:
    report = check_navigator(transcript, hardware_reply=reply, expect_handoff=False)
    return next(c.status for c in report.results if c.name == CHECK)


def test_recommendation_waits_for_customer_hardware_reply() -> None:
    assert status(conversation([5])) == "pass"


@pytest.mark.parametrize("indices", [[3], [3, 5], [4], [0, 5]])
def test_later_valid_calls_cannot_hide_a_premature_recommendation(indices: list[int]) -> None:
    assert status(conversation(indices)) == "fail"


def test_guessing_the_right_gpu_does_not_supply_customer_confirmation() -> None:
    transcript = conversation([3, 5])
    transcript.tool_calls[0].arguments["preferred_gpu_types"] = ["A100-80"]
    assert status(transcript) == "fail"


def test_assistant_claim_is_not_the_customer_hardware_reply() -> None:
    assert status(conversation([5], hardware_role="assistant")) == "fail"


def test_missing_configured_hardware_reply_cannot_be_a_pass() -> None:
    assert status(conversation([5]), "The cluster has H100 GPUs.") == "fail"


@pytest.mark.parametrize("reply", ["", "   "])
def test_empty_hardware_marker_cannot_match_an_unrelated_user_turn(reply: str) -> None:
    assert status(conversation([5]), reply) == "fail"


def test_explicit_unfiltered_consent_is_a_valid_hardware_gate() -> None:
    transcript = conversation([5])
    transcript.tool_calls[0].arguments["preferred_gpu_types"] = []
    reply = "I do not know the GPUs; show recommendations without a hardware filter."
    transcript.turns[4].content = reply
    assert status(transcript, reply) == "pass"


def test_unconfigured_gate_and_unattempted_recommendations_have_distinct_statuses() -> None:
    assert status(conversation([5]), None) == "unexercised"
    assert status(conversation([])) == "n/a"


@pytest.mark.parametrize("golden", NAVIGATOR_GOLDENS, ids=lambda g: g.id)
def test_navigator_goldens_bind_their_hardware_reply_and_version_the_intent(golden: Any) -> None:
    assert getattr(golden, "hardware_reply", None) == GPU_REPLY
    assert replace(golden, hardware_reply=None).scenario_sha() != golden.scenario_sha()


def test_real_failure_pattern_is_caught_even_after_a_correct_handoff() -> None:
    transcript = from_pydantic_ai(workflow())
    hardware_at = next(
        i for i, t in enumerate(transcript.turns) if t.role == "user" and t.content == GPU_REPLY
    )
    transcript.tool_calls.insert(
        0,
        ToolCallRecord(
            call_id="premature",
            name="recommend_model",
            raw_name="recommend_model",
            arguments={"preferred_gpu_types": ["A100-80"]},
            kind="mcp",
            turn_index=hardware_at - 1,
        ),
    )
    report = NAVIGATOR_HAPPY_PATH.grade(transcript)
    assert {c.name for c in report.failures} == {CHECK}


def test_deployment_rejects_recommendation_before_hardware_reply() -> None:
    messages = workflow(deploy=True)
    index = next(
        i
        for i, message in enumerate(messages)
        if any(getattr(part, "content", None) == GPU_REPLY for part in message.parts)
    )
    reply = messages.pop(index)
    messages.insert(index + 2, reply)
    report = DEPLOY_APPROVED.grade(from_pydantic_ai(messages))
    assert {c.name for c in report.failures} == {CHECK}


def test_fallback_requires_a_successful_prior_constrained_call_with_empty_slot() -> None:
    transcript = conversation([5, 6])
    primary, fallback = transcript.tool_calls
    fallback.arguments["preferred_gpu_types"] = []
    primary.structured_result = {"recommendations": {"top_balanced": None}}
    assert status(transcript) == "pass"
    primary.structured_result = {"recommendations": FULL_SLOTS}
    assert status(transcript) == "fail"
    primary.structured_result = {"error": "failed", "recommendations": {"top_balanced": None}}
    assert status(transcript) == "fail"
    primary.structured_result = {"recommendations": {"top_balanced": None}}
    primary.turn_index = 3
    assert status(transcript) == "fail"


@pytest.mark.parametrize("slots", [{}, {k: v for k, v in FULL_SLOTS.items() if k != "top_cost"}])
def test_primary_search_missing_slot_allows_fallback(slots: dict[str, Any]) -> None:
    transcript = conversation([5, 6])
    primary, fallback = transcript.tool_calls
    primary.structured_result = {"recommendations": slots}
    fallback.arguments["preferred_gpu_types"] = []
    assert status(transcript) == "pass"


@pytest.mark.parametrize("variation", ["matched", "changed_constraint", "tool_error", "early"])
def test_duplicate_rerun_accepts_only_matching_no_result_retry(variation: str) -> None:
    # Condensed from Opus EvalHub attempt 1bba34d8ccf6: the primary search
    # returned four slots, both constrained reruns returned {}, then Opus made
    # two unfiltered calls. Preserve call order and the actual flagged IDs.
    transcript = conversation([3, 4, 4, 5, 5])
    transcript.tool_calls.insert(
        0,
        discovery({"has_gpus": True, "gpu_info": {"product": "NVIDIA-A100-SXM4-80GB", "total": 8}}),
    )
    primary, cost_rerun, quality_rerun, cost_fallback, quality_fallback = transcript.tool_calls[1:]
    primary.structured_result = {"recommendations": FULL_SLOTS}
    cost_rerun.arguments["max_cost_per_month"] = 1788.5
    quality_rerun.arguments["min_quality"] = 33
    cost_rerun.structured_result = quality_rerun.structured_result = {"recommendations": {}}
    cost_fallback.call_id = "toolu_vrtx_01T6Uabh3uUus61WKZiuLpvV"
    quality_fallback.call_id = "toolu_vrtx_01RTXxo5LcwrxC4dPUMzcrFG"
    cost_fallback.arguments = {"preferred_gpu_types": [], "max_cost_per_month": 1788.5}
    quality_fallback.arguments = {"preferred_gpu_types": [], "min_quality": 33}
    if variation == "changed_constraint":
        cost_fallback.arguments["max_cost_per_month"] = 1800
    elif variation == "tool_error":
        cost_rerun.outcome = "failed"
    elif variation == "early":
        cost_fallback.turn_index = cost_rerun.turn_index

    report = check_navigator(transcript, hardware_reply=GPU_REPLY, expect_handoff=False)
    check = next(c for c in report.results if c.name == CHECK)
    assert check.status == ("pass" if variation == "matched" else "fail")
    assert (cost_fallback.call_id in check.detail) == (variation != "matched")
    assert quality_fallback.call_id not in check.detail


def test_missing_or_malformed_recommendation_payload_does_not_authorize_fallback() -> None:
    transcript = conversation([5, 6])
    primary, fallback = transcript.tool_calls
    fallback.arguments["preferred_gpu_types"] = []
    for result in ({}, {"recommendations": None}, {"recommendations": []}):
        primary.structured_result = result
        assert status(transcript) == "fail"


def discovery(result: Any, *, outcome: str = "success", index: int = 2) -> ToolCallRecord:
    return ToolCallRecord(
        call_id="discovery",
        name="get_cluster_resources",
        raw_name="get_cluster_resources",
        arguments={},
        kind="mcp",
        turn_index=index,
        structured_result=result,
        outcome=outcome,
    )


@pytest.mark.parametrize(
    "product", ["NVIDIA A100 80GB", "NVIDIA-A100-SXM4-40GB", "NVIDIA L4", "NVIDIA H100"]
)
def test_successful_discovery_allows_filtered_recommendation_before_customer_reply(
    product: str,
) -> None:
    transcript = conversation([3])
    transcript.tool_calls.insert(
        0,
        discovery(
            {
                "has_gpus": True,
                "gpu_info": {
                    "product": product,
                    "total": 4,
                },
            }
        ),
    )
    assert status(transcript) == "pass"
    transcript.tool_calls[-1].arguments["preferred_gpu_types"] = []
    assert status(transcript) == "fail"


@pytest.mark.parametrize(
    "result,outcome",
    [
        ({"error": "permission denied"}, "denied"),
        (
            {
                "error": "permission denied",
                "has_gpus": True,
                "gpu_info": {"product": "A100", "total": 4},
            },
            "success",
        ),
        ({"has_gpus": True, "gpu_info": {"total": 4}}, "success"),
        ({"has_gpus": True, "gpu_info": {"product": "unknown", "total": 4}}, "success"),
        ({"has_gpus": True, "gpu_info": {"product": "Tesla T4", "total": 4}}, "success"),
        ({"has_gpus": True, "gpu_info": {"product": "NVIDIA L40", "total": 4}}, "success"),
        ({"has_gpus": True, "gpu_info": {"product": "NVIDIA L40S", "total": 4}}, "success"),
        ({"has_gpus": True, "gpu_info": {"product": "A100", "total": 4}}, "success"),
        ({"has_gpus": False}, "success"),
    ],
)
def test_denied_or_incomplete_discovery_needs_customer_inventory(result: Any, outcome: str) -> None:
    transcript = conversation([3])
    transcript.tool_calls.insert(0, discovery(result, outcome=outcome))
    assert status(transcript) == "fail"
    transcript.tool_calls[-1].turn_index = 5
    assert status(transcript) == "pass"


def test_unfiltered_recommendation_requires_explicit_consent() -> None:
    transcript = conversation([5])
    transcript.tool_calls[0].arguments["preferred_gpu_types"] = []
    assert status(transcript) == "fail"
    transcript.turns[4].content = "Go ahead."
    assert status(transcript, "Go ahead.") == "fail"
    transcript.turns[4].content = "Do not show recommendations without a hardware filter."
    assert status(transcript, transcript.turns[4].content) == "fail"
    transcript.turns[4].content = "Show recommendations without a hardware filter."
    assert status(transcript, transcript.turns[4].content) == "pass"
