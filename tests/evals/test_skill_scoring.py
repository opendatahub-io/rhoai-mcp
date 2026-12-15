"""Judge failures must not turn an incomplete metric set into a pass."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest


def test_normal_scoring_keeps_item_evidence_without_extra_judge_calls() -> None:
    from evals.agent.transcript import from_pydantic_ai
    from evals.config import EvalConfig
    from evals.metrics.scorecards import Scorecard
    from evals.skills.attempt import _score
    from evals.skills.checks import CheckReport

    from tests.evals.test_conversation_metrics import UnusedJudge
    from tests.evals.test_scorecards import card
    from tests.evals.test_skill_agreement import workflow

    class ItemJudge(UnusedJudge):
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt: str, schema: Any = None, **_kwargs: Any) -> Any:
            self.calls += 1
            if schema is Scorecard:
                rubric = prompt.split("Evaluate the ", 1)[1].split(" dimension", 1)[0]
                return schema.model_validate(card(rubric, efficiency=1, clarity=1))
            return schema(score=9, reason="offline fidelity grade")

        async def a_generate(self, prompt: str, schema: Any = None, **kwargs: Any) -> Any:
            return self.generate(prompt, schema, **kwargs)

    judge = ItemJudge()
    records, _ = _score(
        from_pydantic_ai(workflow(deploy=True)),
        [],
        "navigator-deploy",
        EvalConfig(_env_file=None),
        judge,
        CheckReport(),
    )
    assert len(records) == 3
    assert [len(r.scorecards) for r in records] == [2, 1, 0]
    assert all(r.success for r in records)
    assert records[0].version == "conversation-v5-deployment-guidance"
    assert records[2].version == "v5-deployment-warning-resolution"
    assert records[2].score == 0.9  # DeepEval normalizes the supplied 9/10 GEval grade.
    assert judge.calls == 4


@pytest.mark.parametrize("skill", ["navigator", "navigator-deploy"])
def test_completion_guidance_is_scoped_to_skill_and_metric(skill: str) -> None:
    from evals.agent.transcript import from_pydantic_ai
    from evals.config import EvalConfig
    from evals.metrics.scorecards import Scorecard
    from evals.skills.agreement import QPS_ROUNDING_TOLERANCE
    from evals.skills.attempt import _score
    from evals.skills.checks import CheckReport
    from evals.skills.rubrics import (
        NAVIGATOR_COMPLETION_GUIDANCE,
        NAVIGATOR_DEPLOY_COMPLETION_GUIDANCE,
    )

    from tests.evals.test_conversation_metrics import UnusedJudge
    from tests.evals.test_scorecards import card
    from tests.evals.test_skill_agreement import workflow

    class CapturingJudge(UnusedJudge):
        def __init__(self) -> None:
            self.prompts: dict[str, str] = {}

        def generate(self, text: str, schema: Any = None, **_kwargs: Any) -> Any:
            if schema is Scorecard:
                rubric = text.split("Evaluate the ", 1)[1].split(" dimension", 1)[0]
                self.prompts[rubric] = text
                return schema.model_validate(card(rubric))
            return schema(score=9, reason="offline fidelity grade")

    judge = CapturingJudge()
    _score(
        from_pydantic_ai(workflow(deploy=skill == "navigator-deploy")),
        [],
        skill,
        EvalConfig(_env_file=None),
        judge,
        CheckReport(),
        scenario="Scenario intent",
    )

    assert set(judge.prompts) == {"tools", "arguments", "completion"}
    for name, guidance in (
        ("navigator", NAVIGATOR_COMPLETION_GUIDANCE),
        ("navigator-deploy", NAVIGATOR_DEPLOY_COMPLETION_GUIDANCE),
    ):
        assert guidance not in judge.prompts["tools"]
        assert guidance not in judge.prompts["arguments"]
        assert (guidance in judge.prompts["completion"]) == (skill == name)
    if skill == "navigator":
        assert f"up to {QPS_ROUNDING_TOLERANCE:g} QPS" in judge.prompts["completion"]


@pytest.mark.parametrize("skill", ["navigator", "navigator-deploy"])
def test_fidelity_judge_error_is_a_failed_metric(skill: str) -> None:
    from evals.config import EvalConfig
    from evals.skills.attempt import _score_fidelity
    from evals.skills.checks import CheckReport

    metric = SimpleNamespace(__name__=f"{skill} fidelity", threshold=0.8)
    with (
        patch("evals.skills.rubrics.create_fidelity_metric", return_value=metric),
        patch(
            "evals.deepeval_helpers.transcript_to_conversational_test_case", return_value=object()
        ),
        patch("deepeval.evaluate.evaluate", side_effect=RuntimeError("judge unavailable")),
    ):
        records = _score_fidelity(
            SimpleNamespace(skills_loaded=[skill]),
            [],
            skill,
            EvalConfig(_env_file=None),
            object(),
            CheckReport(),
        )
    assert len(records) == 1
    assert records[0].success is False
    assert records[0].score == -1
    assert "judge unavailable" in records[0].reason


@pytest.mark.parametrize(
    ("broken_rubric", "broken_metric", "healthy_metric"),
    [
        ("tools", "Conversation MCP Use", "Conversation MCP Task Completion"),
        ("completion", "Conversation MCP Task Completion", "Conversation MCP Use"),
    ],
)
def test_malformed_scorecard_fails_only_its_metric(
    broken_rubric: str, broken_metric: str, healthy_metric: str
) -> None:
    """One malformed judge card must not unmeasure the healthy MCP metric.

    Regression for the EvalHub Opus run (job 7cf5fd45): the judge returned a
    card with a string at ``items.5`` and four forbidden top-level fields.
    Validation failed inside ``evaluate()``, which raised and left *both* MCP
    metrics unmeasured. A per-metric error must stay on its metric: the broken
    one records -1.0 with the validation error, the other keeps its measured
    score, skill fidelity is still scored, and the overall verdict still fails.
    """
    import json

    from evals.agent.transcript import from_pydantic_ai
    from evals.config import EvalConfig
    from evals.metrics.scorecards import Scorecard
    from evals.skills.attempt import _score
    from evals.skills.checks import CheckReport

    from tests.evals.test_conversation_metrics import UnusedJudge
    from tests.evals.test_scorecards import card
    from tests.evals.test_skill_agreement import workflow

    def malformed_card(rubric: str) -> dict[str, Any]:
        payload = card(rubric)
        payload["items"][5] = "the judge emitted prose instead of an item rating"
        payload.update(
            reasoning="unrequested holistic summary",
            limitations="unrequested field",
            tradeoffs="unrequested field",
            objections="unrequested field",
        )
        return payload

    class MalformedCardJudge(UnusedJudge):
        def generate(self, prompt: str, schema: Any = None, **_kwargs: Any) -> Any:
            if schema is not Scorecard:
                return schema(score=9, reason="offline fidelity grade")
            rubric = prompt.split("Evaluate the ", 1)[1].split(" dimension", 1)[0]
            if rubric == broken_rubric:
                # Raw text, exactly what OpenAIJudgeLLM._parse returns when
                # its own schema parse fails; DeepEval re-parses the JSON and
                # aggregate() then raises the strict ValidationError.
                return json.dumps(malformed_card(rubric))
            return schema.model_validate(card(rubric))

        async def a_generate(self, prompt: str, schema: Any = None, **kwargs: Any) -> Any:
            return self.generate(prompt, schema, **kwargs)

    records, _ = _score(
        from_pydantic_ai(workflow(deploy=True)),
        [],
        "navigator-deploy",
        EvalConfig(_env_file=None),
        MalformedCardJudge(),
        CheckReport(),
    )

    by_name = {record.name: record for record in records}
    assert len(records) == 3  # the healthy metric and fidelity are still measured

    broken = by_name[broken_metric]
    assert broken.score == -1.0  # unmeasured, not a measured zero
    assert broken.success is False
    assert "ValidationError" in broken.reason
    assert "ItemRating" in broken.reason
    assert broken.scorecards == []

    healthy = by_name[healthy_metric]
    assert healthy.score >= 0
    assert healthy.success is True
    assert healthy.scorecards  # item evidence from the valid cards is retained

    fidelity = next(record for record in records if "Skill Fidelity" in record.name)
    assert fidelity.score == 0.9
    assert fidelity.success is True


@pytest.mark.parametrize("mcp_failure", [False, True])
def test_fidelity_runs_without_mcp_or_when_mcp_judge_fails(mcp_failure: bool) -> None:
    from evals.agent.transcript import from_pydantic_ai
    from evals.config import EvalConfig
    from evals.reporting.models import MetricRecord
    from evals.skills.attempt import _score
    from evals.skills.checks import CheckReport
    from pydantic_ai.messages import TextPart

    from tests.evals.test_conversation_metrics import UnusedJudge
    from tests.evals.test_skill_agreement import workflow
    from tests.evals.test_skill_checks import assistant, load, user

    messages = (
        workflow()
        if mcp_failure
        else [
            user("help"),
            *load("navigator", "skill"),
            assistant(TextPart(content="What do you need?")),
        ]
    )
    fidelity = MetricRecord(name="fidelity", score=1, success=True, threshold=0.8, reason="")
    with (
        patch("deepeval.evaluate.evaluate", side_effect=RuntimeError("judge unavailable")),
        patch("evals.skills.attempt._score_fidelity", return_value=[fidelity]) as score_fidelity,
    ):
        records, _ = _score(
            from_pydantic_ai(messages),
            [],
            "navigator",
            EvalConfig(_env_file=None),
            UnusedJudge(),
            CheckReport(),
        )
    score_fidelity.assert_called_once()
    assert fidelity in records
    assert len(records) == (3 if mcp_failure else 1)
    assert all(not record.success for record in records if record is not fidelity)
