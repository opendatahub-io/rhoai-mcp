"""Shared rubric dimensions and graded totals for judged Skill jobs."""

from __future__ import annotations

from statistics import mean
from typing import TYPE_CHECKING

from evals.skills.rubrics import NAVIGATOR_DEPLOY_FIDELITY_NAME, NAVIGATOR_FIDELITY_NAME

if TYPE_CHECKING:
    from collections.abc import Iterable

    from evals.reporting.models import MetricRecord

SKILL_SCORE_V1 = "skill_score_v1"
SKILL_SCORE_METRICS = (
    SKILL_SCORE_V1,
    "judge_quality_mean",
    "mcp_use_mean",
    "mcp_task_completion_mean",
    "skill_fidelity_mean",
)

_FIDELITY_NAMES = {
    "navigator": NAVIGATOR_FIDELITY_NAME,
    "navigator-deploy": NAVIGATOR_DEPLOY_FIDELITY_NAME,
}


def quality_metric_names(skill: str) -> dict[str, str]:
    return {
        "tool_use": "Conversation MCP Use",
        "completion": "Conversation MCP Task Completion",
        "fitness": f"{_FIDELITY_NAMES[skill]} [Conversational GEval]",
    }


def score_judged_attempts(
    skill: str, attempts: Iterable[tuple[Iterable[MetricRecord], bool]]
) -> tuple[dict[str, float], dict[int, str]]:
    """Return graded metrics for a complete cohort, or issues by attempt index."""
    names = tuple(quality_metric_names(skill).values())
    components: dict[str, list[float]] = {name: [] for name in names}
    quality = []
    credit = []
    errors = {}
    for index, (metrics, passed) in enumerate(attempts):
        scores: dict[str, float] = {}
        for metric in metrics:
            if metric.name not in components:
                continue
            if metric.name in scores:
                errors[index] = f"Duplicate score for {metric.name}"
                break
            value = metric.score
            # The range also excludes NaN and infinities.
            if type(value) not in (int, float) or not 0 <= value <= 1:
                errors[index] = f"Invalid score for {metric.name}"
                break
            scores[metric.name] = value
        else:
            missing = [name for name in names if name not in scores]
            if missing:
                errors[index] = "Missing required scores: " + ", ".join(missing)
                continue
            for name in names:
                components[name].append(scores[name])
            attempt_quality = mean(scores.values())
            quality.append(attempt_quality)
            credit.append(attempt_quality if passed else attempt_quality * 0.5)

    if errors or not quality:
        return {}, errors
    values = (mean(credit), mean(quality), *(mean(components[name]) for name in names))
    return dict(zip(SKILL_SCORE_METRICS, values, strict=True)), errors
