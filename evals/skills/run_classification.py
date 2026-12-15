"""Run classification and the publication rule (RHAI-152087, T3 of the RHAI-150296 rework).

The Evaluation-Card strategy classifies each run as pass / fail / off-script /
error / not evaluable, computes the headline rate as
``pass / (pass + fail + off-script)`` with a Wilson interval, and publishes a
row only when valid runs reach N and the off-script and error shares stay
under PM-set ceilings — otherwise the row is marked incomplete. Errors are
excluded from the denominator and listed, never buried as flake.

This module is pure logic: it consumes the skill layer's outcome classes
(``evals.skills.deployment_outcomes``: ``passed`` / ``failed`` /
``model_failure`` / ``routing_failure`` / ``infrastructure_error`` /
``off_script``) plus the pre-flight verdict (RHAI-152086), maps them to the
strategy's run classes for aggregation, and produces the card-facing row.
The skill layer keeps its richer per-skill vocabulary; this module owns the
strategy-facing mapping and the publication rule. Wiring it into the skill
recorder is a separate, coordinated change (the recorder is an actively
developed area).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RunClass(Enum):
    """The strategy's five run classes."""

    PASS = "pass"
    FAIL = "fail"
    OFF_SCRIPT = "off_script"
    ERROR = "error"
    NOT_EVALUABLE = "not_evaluable"


#: Skill-layer outcome classes (deployment_outcomes) -> strategy run classes.
#: ``model_failure`` and ``routing_failure`` are the model's own failure and
#: count in the denominator; ``infrastructure_error`` is excluded and listed.
_OUTCOME_CLASS_MAP: dict[str, RunClass] = {
    "passed": RunClass.PASS,
    "failed": RunClass.FAIL,
    "model_failure": RunClass.FAIL,
    "routing_failure": RunClass.FAIL,
    "infrastructure_error": RunClass.ERROR,
    "off_script": RunClass.OFF_SCRIPT,
}


@dataclass
class ClassifiedRun:
    """One run's class plus its cause for the record."""

    run_class: RunClass
    golden_id: str = ""
    cause: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"class": self.run_class.value, "golden_id": self.golden_id, "cause": self.cause}


def classify_run(
    *,
    outcome_class: str,
    preflight_evaluable: bool = True,
    golden_id: str = "",
    cause: str = "",
) -> ClassifiedRun:
    """Map one skill-layer outcome class to the strategy's run class.

    Args:
        outcome_class: The skill layer's verdict
            (``evals.skills.deployment_outcomes`` vocabulary).
        preflight_evaluable: The model's pre-flight verdict (RHAI-152086); a
            non-evaluable model's runs never reach the denominator.
        golden_id: Golden identifier, recorded with the class.
        cause: Free-text cause for errors and failures.
    """
    if not preflight_evaluable:
        return ClassifiedRun(RunClass.NOT_EVALUABLE, golden_id, cause or "preflight failed")
    mapped = _OUTCOME_CLASS_MAP.get(outcome_class)
    if mapped is None:
        return ClassifiedRun(
            RunClass.ERROR, golden_id, cause or f"unknown outcome class {outcome_class!r}"
        )
    return ClassifiedRun(mapped, golden_id, cause)


def wilson_interval(passes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Returns (low, high) in [0, 1]; (0.0, 0.0) when total == 0. Raises
    ValueError for genuinely invalid counts (negative total, negative
    passes, or passes > total).
    """
    if total < 0 or passes < 0 or passes > total:
        raise ValueError(f"invalid counts: passes={passes}, total={total}")
    if total == 0:
        return (0.0, 0.0)
    p = passes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


@dataclass
class RowCeilings:
    """PM-set publication ceilings (defaults are placeholders pending PM input)."""

    max_off_script_share: float = 0.20
    max_error_share: float = 0.20


@dataclass
class ModelRow:
    """A card row for one model: the headline rate plus publication state."""

    model_id: str
    rate: float | None
    interval: tuple[float, float] | None
    counts: dict[str, int]
    complete: bool
    incomplete_reasons: list[str] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    not_evaluable_runs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_id,
            "rate": self.rate,
            "interval_low": self.interval[0] if self.interval else None,
            "interval_high": self.interval[1] if self.interval else None,
            "counts": self.counts,
            "complete": self.complete,
            "incomplete_reasons": self.incomplete_reasons,
            "errors": self.errors,
            "not_evaluable_runs": self.not_evaluable_runs,
        }


def build_row(
    model_id: str,
    runs: list[ClassifiedRun],
    *,
    n_required: int,
    ceilings: RowCeilings | None = None,
) -> ModelRow:
    """Aggregate classified runs into a card row under the publication rule.

    - ``not_evaluable`` runs are excluded and listed (the model earns no row).
    - ``error`` runs are excluded from the denominator and listed with causes.
    - The headline rate is ``pass / (pass + fail + off_script)``.
    - The row is incomplete when valid runs < n_required, or the off-script or
      error share exceeds its ceiling.
    """
    ceilings = ceilings or RowCeilings()

    not_evaluable = [r for r in runs if r.run_class is RunClass.NOT_EVALUABLE]
    errors = [r for r in runs if r.run_class is RunClass.ERROR]
    denominator_runs = [
        r for r in runs if r.run_class in (RunClass.PASS, RunClass.FAIL, RunClass.OFF_SCRIPT)
    ]
    passes = sum(1 for r in denominator_runs if r.run_class is RunClass.PASS)
    off_script = sum(1 for r in denominator_runs if r.run_class is RunClass.OFF_SCRIPT)
    fails = sum(1 for r in denominator_runs if r.run_class is RunClass.FAIL)

    counts = {
        "pass": passes,
        "fail": fails,
        "off_script": off_script,
        "error": len(errors),
        "not_evaluable": len(not_evaluable),
    }

    reasons: list[str] = []
    valid = len(denominator_runs)
    if valid < n_required:
        reasons.append(f"valid runs {valid} < N {n_required}")

    if valid:
        off_script_share = off_script / valid
        if off_script_share > ceilings.max_off_script_share:
            reasons.append(
                f"off-script share {off_script_share:.2f} exceeds ceiling "
                f"{ceilings.max_off_script_share:.2f}"
            )
    error_share_base = valid + len(errors)
    if error_share_base:
        error_share = len(errors) / error_share_base
        if error_share > ceilings.max_error_share:
            reasons.append(
                f"error share {error_share:.2f} exceeds ceiling "
                f"{ceilings.max_error_share:.2f}"
            )

    rate: float | None = None
    interval: tuple[float, float] | None = None
    if valid:
        rate = passes / valid
        interval = wilson_interval(passes, valid)

    return ModelRow(
        model_id=model_id,
        rate=rate,
        interval=interval,
        counts=counts,
        complete=not reasons,
        incomplete_reasons=reasons,
        errors=[e.to_dict() for e in errors],
        not_evaluable_runs=[e.to_dict() for e in not_evaluable],
    )
