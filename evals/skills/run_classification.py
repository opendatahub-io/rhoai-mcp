"""Run classification and the publication rule (RHAI-152087, T3 of the RHAI-150296 rework).

The Evaluation-Card strategy classifies each run as pass / fail / off-script /
error / not evaluable, computes the headline rate as
``pass / (pass + fail + off-script)`` with a Wilson interval, and publishes a
row only when valid runs reach N and the off-script and error shares stay
under PM-set ceilings — otherwise the row is marked incomplete. Errors are
excluded from the denominator and listed, never buried as flake.

This module is pure logic: it consumes run outcomes (the runner's taxonomy:
``evaluated`` / ``harness_error`` / ``model_failure`` / ``routing_failure``)
plus the checks verdict and agreement (off-script) signal, and produces the
card-facing classification and row. Wiring it into the skill recorder is a
separate, coordinated change (the recorder is an actively-developed area).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from evals.agent.runner import (
    OUTCOME_EVALUATED,
    OUTCOME_HARNESS_ERROR,
    OUTCOME_MODEL_FAILURE,
    OUTCOME_ROUTING_FAILURE,
)


class RunClass(Enum):
    """The strategy's five run classes."""

    PASS = "pass"
    FAIL = "fail"
    OFF_SCRIPT = "off_script"
    ERROR = "error"
    NOT_EVALUABLE = "not_evaluable"


#: Runner outcomes that classify as infrastructure errors (excluded, listed).
_ERROR_OUTCOMES = frozenset({OUTCOME_HARNESS_ERROR})
#: Runner outcomes that classify as the model's failure (counted in the denominator).
_FAIL_OUTCOMES = frozenset({OUTCOME_MODEL_FAILURE, OUTCOME_ROUTING_FAILURE})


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
    outcome: str,
    checks_passed: bool,
    off_script: bool = False,
    preflight_evaluable: bool = True,
    golden_id: str = "",
    cause: str = "",
) -> ClassifiedRun:
    """Classify one run.

    Args:
        outcome: Runner outcome (evaluated / harness_error / model_failure /
            routing_failure).
        checks_passed: The deterministic checks verdict for an evaluated run.
        off_script: The simulated user hit an unmatched question (the run
            stays in the denominator as a non-pass).
        preflight_evaluable: The model's pre-flight verdict (T2); a
            non-evaluable model's runs never reach the denominator.
        golden_id: Golden identifier, recorded with the class.
        cause: Free-text cause for errors and failures.
    """
    if not preflight_evaluable:
        return ClassifiedRun(RunClass.NOT_EVALUABLE, golden_id, cause or "preflight failed")
    if outcome in _ERROR_OUTCOMES:
        return ClassifiedRun(RunClass.ERROR, golden_id, cause or outcome)
    if off_script:
        # An off-script run is a non-pass in the denominator, even when the
        # checks would otherwise pass (wandering cannot raise a rate).
        return ClassifiedRun(RunClass.OFF_SCRIPT, golden_id, cause or "unmatched question")
    if outcome in _FAIL_OUTCOMES:
        return ClassifiedRun(RunClass.FAIL, golden_id, cause or outcome)
    if outcome == OUTCOME_EVALUATED:
        return (
            ClassifiedRun(RunClass.PASS, golden_id)
            if checks_passed
            else ClassifiedRun(RunClass.FAIL, golden_id, cause or "checks failed")
        )
    return ClassifiedRun(RunClass.ERROR, golden_id, cause or f"unknown outcome {outcome!r}")


def wilson_interval(passes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Returns (low, high) in [0, 1]; (0.0, 0.0) when total == 0. Raises
    ValueError for genuinely invalid counts (negative total, negative
    passes, or passes > total).
    """
    if total == 0:
        return (0.0, 0.0)
    if total < 0 or passes < 0 or passes > total:
        raise ValueError(f"invalid counts: passes={passes}, total={total}")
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

    if valid and off_script / valid > ceilings.max_off_script_share:
        reasons.append(
            f"off-script share {off_script / valid:.2f} exceeds ceiling "
            f"{ceilings.max_off_script_share:.2f}"
        )
    error_share_base = valid + len(errors)
    if error_share_base and len(errors) / error_share_base > ceilings.max_error_share:
        reasons.append(
            f"error share {len(errors) / error_share_base:.2f} exceeds ceiling "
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
    )
