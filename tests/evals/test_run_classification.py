"""Tests for run classification and the publication rule (RHAI-152087).

classify_run maps the skill layer's outcome classes (deployment_outcomes
vocabulary, merged via PR #266) onto the strategy's five run classes; the
publication rule aggregates them into card rows.
"""

from __future__ import annotations

import pytest
from evals.skills.run_classification import (
    ClassifiedRun,
    RowCeilings,
    RunClass,
    build_row,
    classify_run,
    wilson_interval,
)


def _runs(*classes: RunClass) -> list[ClassifiedRun]:
    return [ClassifiedRun(c, f"g{i}") for i, c in enumerate(classes)]


class TestClassifyRun:
    def test_passed_maps_to_pass(self) -> None:
        assert classify_run(outcome_class="passed").run_class is RunClass.PASS

    def test_failed_model_and_routing_map_to_fail(self) -> None:
        for oc in ("failed", "model_failure", "routing_failure"):
            assert classify_run(outcome_class=oc).run_class is RunClass.FAIL

    def test_off_script_maps_to_off_script(self) -> None:
        assert classify_run(outcome_class="off_script").run_class is RunClass.OFF_SCRIPT

    def test_infrastructure_error_maps_to_error_with_cause(self) -> None:
        r = classify_run(outcome_class="infrastructure_error", cause="agent_run: 500")
        assert r.run_class is RunClass.ERROR
        assert r.cause == "agent_run: 500"

    def test_preflight_gate_wins_over_everything(self) -> None:
        r = classify_run(outcome_class="passed", preflight_evaluable=False)
        assert r.run_class is RunClass.NOT_EVALUABLE

    def test_unknown_outcome_class_is_error_never_silently_pass(self) -> None:
        r = classify_run(outcome_class="something_new")
        assert r.run_class is RunClass.ERROR
        assert "something_new" in r.cause


class TestWilsonInterval:
    def test_known_value(self) -> None:
        # 8 passes of 10: Wilson 95% interval is approximately (0.490, 0.943)
        low, high = wilson_interval(8, 10)
        assert low == pytest.approx(0.4902, abs=0.01)
        assert high == pytest.approx(0.9433, abs=0.01)

    def test_bounds(self) -> None:
        assert wilson_interval(0, 5)[0] == 0.0
        assert wilson_interval(5, 5)[1] == pytest.approx(1.0)

    def test_zero_total_returns_zeros(self) -> None:
        """A valid empty denominator is (0.0, 0.0), not an error (PR #269 finding)."""
        assert wilson_interval(0, 0) == (0.0, 0.0)

    def test_invalid_counts_raise(self) -> None:
        with pytest.raises(ValueError):
            wilson_interval(3, 2)
        with pytest.raises(ValueError):
            wilson_interval(-1, 5)
        with pytest.raises(ValueError):
            wilson_interval(1, -1)
        with pytest.raises(ValueError):
            wilson_interval(1, 0)  # passes > total even when total == 0


class TestBuildRow:
    def test_headline_rate_denominator_excludes_errors(self) -> None:
        """pass/(pass+fail+off_script); errors excluded and listed."""
        row = build_row(
            "m",
            _runs(RunClass.PASS, RunClass.PASS, RunClass.FAIL, RunClass.OFF_SCRIPT)
            + _runs(RunClass.ERROR),
            n_required=4,
            ceilings=RowCeilings(max_off_script_share=0.5),
        )
        assert row.counts == {"pass": 2, "fail": 1, "off_script": 1, "error": 1, "not_evaluable": 0}
        assert row.rate == pytest.approx(2 / 4)
        assert len(row.errors) == 1
        assert row.complete

    def test_row_incomplete_below_n(self) -> None:
        row = build_row("m", _runs(RunClass.PASS, RunClass.PASS), n_required=4)
        assert not row.complete
        assert any("N" in r for r in row.incomplete_reasons)

    def test_off_script_ceiling_marks_incomplete(self) -> None:
        runs = _runs(RunClass.PASS, RunClass.OFF_SCRIPT)  # 50% off-script
        row = build_row("m", runs, n_required=2, ceilings=RowCeilings(max_off_script_share=0.2))
        assert not row.complete
        assert any("off-script" in r for r in row.incomplete_reasons)

    def test_error_ceiling_marks_incomplete(self) -> None:
        runs = _runs(RunClass.PASS) + _runs(RunClass.ERROR, RunClass.ERROR)  # 2/3 errors
        row = build_row("m", runs, n_required=1, ceilings=RowCeilings(max_error_share=0.2))
        assert not row.complete
        assert any("error share" in r for r in row.incomplete_reasons)

    def test_all_passing_row_is_complete(self) -> None:
        row = build_row("m", _runs(*[RunClass.PASS] * 5), n_required=5)
        assert row.complete
        assert row.rate == 1.0
        # Wilson never reaches 0 for 5/5; the interval just brackets it
        assert row.to_dict()["interval_low"] > 0.5
        assert row.to_dict()["interval_high"] == pytest.approx(1.0)

    def test_zero_valid_runs_has_no_rate(self) -> None:
        row = build_row("m", _runs(RunClass.ERROR), n_required=1)
        assert row.rate is None
        assert row.interval is None
        assert not row.complete

    def test_not_evaluable_causes_preserved(self) -> None:
        """not_evaluable_runs must carry causes, not just be counted."""
        runs = [
            ClassifiedRun(RunClass.NOT_EVALUABLE, "g0", "preflight failed"),
            ClassifiedRun(RunClass.PASS, "g1"),
        ]
        row = build_row("m", runs, n_required=1)
        assert row.counts["not_evaluable"] == 1
        assert len(row.not_evaluable_runs) == 1
        assert row.not_evaluable_runs[0]["cause"] == "preflight failed"
        assert row.not_evaluable_runs[0]["golden_id"] == "g0"
