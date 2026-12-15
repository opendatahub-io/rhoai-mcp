"""Offline comparison policy, usage accounting, portability, and CLI integration."""

from __future__ import annotations

import hashlib
import json
import shutil
import socket
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
from evals.reporting.cli import main
from evals.reporting.comparison import provider_comparison_report
from evals.reporting.deployment_card import SCENARIOS, DeploymentCard
from evals.reporting.formatting import format_summary, format_table
from evals.reporting.models import (
    CheckRecord,
    EnvironmentRecord,
    EvalRecord,
    GitRecord,
    MetricRecord,
)
from evals.reporting.observations import read_agent_observations
from evals.reporting.reader import load_records, record_from_dict
from evals.reporting.recommendation_card import RecommendationCard
from evals.reporting.skill_comparison import (
    QUALITY_METRICS,
    build_skill_comparison,
    render_skill_comparison,
)


def record(model: str, golden: str) -> EvalRecord:
    return EvalRecord(
        run_id=f"run-{model}",
        timestamp="2026-11-02T12:00:00+00:00",
        scenario=golden,
        git=GitRecord("abc1234", "branch"),
        environment=EnvironmentRecord(
            "pydantic-ai",
            model,
            "",
            "enmaas",
            "judge",
            "mock",
            0.6,
            0.75,
            "https://judge.invalid/v1",
        ),
        attempt_id=f"{model}-{golden}",
        scoring_id=f"score-{model}-{golden}",
        skill="navigator",
        golden_id=golden,
        skill_sha="frozen-skill",
        scenario_sha=f"sha-{golden}",
        rubric_version="v2",
        metrics=[
            MetricRecord(name, score, True, threshold, "reviewed", version)
            for name, score, threshold, version in (
                (QUALITY_METRICS["tool_use"], 0.8, 0.6, "conversation-v2"),
                (QUALITY_METRICS["completion"], 0.9, 0.75, "conversation-v2"),
                (QUALITY_METRICS["fitness"], 0.85, 0.8, "v2"),
            )
        ],
        turns=5,
        skills_loaded=["navigator"],
        passed=True,
        agent_seconds=20.0,
        duration_seconds=8.0,
        checks=[
            CheckRecord("routing_loaded_expected_skill", "pass"),
            CheckRecord("table_cells_complete", "pass"),
        ],
    )


def deployment_records() -> list[EvalRecord]:
    results = []
    for model in ("enmaas-opus", "enmaas-sol", "enmaas-glm"):
        for scenario in SCENARIOS:
            row = record(model, scenario)
            row.skill = "navigator-deploy"
            row.skills_loaded = [row.skill]
            row.environment.eval_model = "rits/zai-org/glm-5-3"
            row.metrics[2].name = "Navigator-Deploy Skill Fidelity [Conversational GEval]"
            row.goal_result = row.tool_result = True
            row.evidence_level = "transcript_only"
            results.append(row)
    return results


def test_deployment_comparison_filters_before_compatibility_checks() -> None:
    rows = deployment_records()
    unrelated = record("enmaas-opus", "recommendation")
    unrelated.skill_sha = "different-skill-hash"
    report = build_skill_comparison(
        [*rows, unrelated],
        run_ids=sorted({row.run_id for row in rows}),
        skill="navigator-deploy",
    )
    assert len(report.attempts) == 6
    assert report.excluded["outside_selection"] == 1
    assert all(model.metrics["fitness"].mean == 0.85 for model in report.models)
    assert "Navigator Deploy model comparison" in render_skill_comparison(report, "markdown")


def test_deployment_card_preserves_failures_and_missing_cells(tmp_path: Path) -> None:
    rows = deployment_records()
    rows[0].goal_result = rows[0].passed = False
    rows[0].goal_reasons = ["Execution did not create the expected object"]
    rows[1].dry_run = True
    rows[1].metrics = []
    rows[1].environment.eval_model = ""
    rows.pop()
    history = tmp_path / "history.jsonl"
    history.write_text("\n".join(json.dumps(asdict(row)) for row in [*rows, rows[0]]))
    common = [
        "compare",
        "--skill",
        "navigator-deploy",
        "--file",
        str(history),
        "--card",
        "--include-deepseek",
    ]
    for run_id in sorted({row.run_id for row in rows}):
        common.extend(["--run-id", run_id])
    card_path, direct, regenerated = (
        tmp_path / name for name in ("card.json", "direct.md", "regen.md")
    )
    main([*common, "--format", "json", "--output", str(card_path)])
    main([*common, "--format", "markdown", "--output", str(direct)])
    history.unlink()
    main(["render-card", str(card_path), "--output", str(regenerated)])
    assert direct.read_bytes() == regenerated.read_bytes()
    card = DeploymentCard.model_validate_json(card_path.read_bytes())
    assert len(card.cells) == 8
    assert sum(not cell.attempts for cell in card.cells) == 3
    by_attempt = {a.attempt_id: a for cell in card.cells for a in cell.attempts}
    assert len(by_attempt) == 5
    assert by_attempt[rows[0].attempt_id].goal is False
    assert by_attempt[rows[0].attempt_id].tool is True
    assert by_attempt[rows[1].attempt_id].judged_overall is None
    assert by_attempt[rows[1].attempt_id].total_tokens is None
    assert all(cell.self_judged for cell in card.cells if cell.model == "enmaas-glm")


def test_deployment_card_reads_selected_evalhub_downloads(tmp_path: Path) -> None:
    roots = []
    rows = deployment_records()
    for index, row in enumerate((rows[0], rows[2])):
        root = tmp_path / f"download-{index}"
        artifact(root, row)
        row.artifact_path = f"/former/location/{row.run_id}/{row.attempt_id}"
        (root / "skill_history.jsonl").write_text(json.dumps(asdict(row)))
        (root / "evalhub_download.json").write_text(
            json.dumps(
                {
                    "job_id": f"job-{index}",
                    "mlflow_run_id": f"mlflow-{index}",
                    "skill_run_id": row.run_id,
                    "benchmark_id": row.skill,
                }
            )
        )
        roots.extend(["--download-root", str(root)])
    output = tmp_path / "card.json"
    main(
        [
            "compare",
            "--skill",
            "navigator-deploy",
            *roots,
            "--card",
            "--format",
            "json",
            "--output",
            str(output),
        ]
    )
    card = DeploymentCard.model_validate_json(output.read_bytes())
    assert card.harness == "evalhub"
    attempts = [attempt for cell in card.cells for attempt in cell.attempts]
    assert len(attempts) == 2
    assert {a.evalhub["mlflow_run_id"] for a in attempts if a.evalhub} == {"mlflow-0", "mlflow-1"}
    assert all(a.total_tokens is not None for a in attempts)


@pytest.mark.parametrize("filename", ["artifact.json", "messages.json", "deployment_evidence.json"])
def test_downloaded_replay_files_are_protected_in_duplicate_roots(tmp_path, capsys, filename):
    root = tmp_path / "download"
    row = deployment_records()[0]
    replay = artifact(root, row)
    (replay / "deployment_evidence.json").write_text("{}")
    (root / "skill_history.jsonl").write_text(json.dumps(asdict(row)))
    duplicate = tmp_path / "duplicate"
    shutil.copytree(root, duplicate)
    destination = duplicate / replay.relative_to(root) / filename
    before = destination.read_bytes()
    with pytest.raises(SystemExit) as error:
        main(
            [
                "compare",
                "--skill",
                row.skill,
                "--download-root",
                str(root),
                "--download-root",
                str(duplicate),
                "--card",
                "--format",
                "json",
                "--output",
                str(destination),
            ]
        )
    assert error.value.code == 2
    assert "Output must not overwrite comparison inputs" in capsys.readouterr().err
    assert destination.read_bytes() == before


@pytest.mark.parametrize("skill", ["navigator", "navigator-deploy"])
@pytest.mark.parametrize("portable", [False, True])
@pytest.mark.parametrize("filename", ["artifact.json", "messages.json", "deployment_evidence.json"])
@pytest.mark.parametrize("card", [False, True])
def test_standalone_reports_protect_replay_files(tmp_path, capsys, skill, portable, filename, card):
    row = (
        record("enmaas-opus", "navigator-happy-path")
        if skill == "navigator"
        else deployment_records()[0]
    )
    root = tmp_path / "artifacts"
    replay = artifact(root, row)
    (replay / "deployment_evidence.json").write_text("{}")
    if portable:
        row.artifact_path = f"/old/location/{row.run_id}/{row.attempt_id}"
    history = tmp_path / "history.jsonl"
    history.write_text(json.dumps(asdict(row)))
    args = ["compare", "--skill", skill, "--file", str(history), "--run-id", row.run_id]
    if card:
        args.append("--card")
    if portable:
        args += ["--artifacts-root", str(root)]
    destination = replay / filename
    before = destination.read_bytes()
    with pytest.raises(SystemExit) as error:
        main([*args, "--output", str(destination)])
    assert error.value.code == 2
    assert "Output must not overwrite comparison inputs" in capsys.readouterr().err
    assert destination.read_bytes() == before
    output = tmp_path / "report.md"
    main([*args, "--output", str(output)])
    assert output.is_file()


def test_checks_only_comparison_detail_matches_judged_aggregate():
    row = record("enmaas-opus", "navigator-happy-path")
    row.metrics.pop()
    report = build_skill_comparison([row], run_ids=[row.run_id], include_checks_only=True)
    assert report.models[0].judged_measured == 0
    detail = render_skill_comparison(report, "markdown").split("### Per attempt", 1)[1]
    detail_row = next(line for line in detail.splitlines() if row.attempt_id in line)
    assert detail_row.split("|")[4].strip() == "n/a"
    legacy = build_skill_comparison([row], run_ids=[row.run_id])
    assert legacy.models[0].judged_measured == 1
    legacy_detail = render_skill_comparison(legacy, "markdown").split("### Per attempt", 1)[1]
    legacy_row = next(line for line in legacy_detail.splitlines() if row.attempt_id in line)
    assert legacy_row.split("|")[4].strip() == "Pass"


def test_recommendation_card_preserves_failures_missing_scores_and_cells(tmp_path: Path) -> None:
    scenarios = ("navigator-happy-path", "navigator-vague-requirements")
    rows = [
        record(model, golden)
        for model in ("enmaas-opus", "enmaas-sol", "enmaas-glm")
        for golden in scenarios
    ]
    for row in rows:
        row.environment.eval_model = "rits/zai-org/glm-5-3"
    rows[0].checks.append(CheckRecord("recommendation_order", "fail", "before confirmation"))
    rows[0].passed = False
    rows[1].metrics.pop()
    rows[2].dry_run = True
    rows[2].metrics = []
    rows[2].environment.eval_model = ""
    rows.pop()
    history = tmp_path / "history.jsonl"
    history.write_text("\n".join(json.dumps(asdict(row)) for row in [*rows, rows[0]]))
    common = [
        "compare",
        "--skill",
        "navigator",
        "--file",
        str(history),
        "--card",
        "--include-deepseek",
    ]
    for run_id in sorted({row.run_id for row in rows}):
        common.extend(["--run-id", run_id])
    card_path, direct, regenerated = (
        tmp_path / name for name in ("card.json", "direct.md", "regen.md")
    )
    main([*common, "--format", "json", "--output", str(card_path)])
    main([*common, "--format", "markdown", "--output", str(direct)])
    history.unlink()
    main(["render-card", str(card_path), "--output", str(regenerated)])
    assert direct.read_bytes() == regenerated.read_bytes()
    card = RecommendationCard.model_validate_json(card_path.read_bytes())
    assert len(card.cells) == 8
    assert sum(not cell.attempts for cell in card.cells) == 3
    by_attempt = {a.attempt_id: a for cell in card.cells for a in cell.attempts}
    assert len(by_attempt) == 5
    assert by_attempt[rows[0].attempt_id].hard_checks is False
    assert by_attempt[rows[0].attempt_id].judged_overall is False
    assert "recommendation_order: before confirmation" in by_attempt[rows[0].attempt_id].reasons
    assert by_attempt[rows[1].attempt_id].judged_overall is None
    assert by_attempt[rows[2].attempt_id].judged_overall is None
    assert all(cell.self_judged for cell in card.cells if cell.model == "enmaas-glm")
    assert "Incomplete (no attempt)" in direct.read_text()


def test_recommendation_card_reads_evalhub_lineage(tmp_path: Path) -> None:
    row = record("enmaas-opus", "navigator-happy-path")
    root = tmp_path / "download"
    artifact(root, row)
    row.artifact_path = f"/former/location/{row.run_id}/{row.attempt_id}"
    (root / "skill_history.jsonl").write_text(json.dumps(asdict(row)))
    (root / "evalhub_download.json").write_text(
        json.dumps(
            {
                "job_id": "job-1",
                "mlflow_run_id": "mlflow-1",
                "skill_run_id": row.run_id,
                "benchmark_id": row.skill,
            }
        )
    )
    output = tmp_path / "card.json"
    main(
        [
            "compare",
            "--download-root",
            str(root),
            "--card",
            "--format",
            "json",
            "--output",
            str(output),
        ]
    )
    card = RecommendationCard.model_validate_json(output.read_bytes())
    attempt = next(a for cell in card.cells for a in cell.attempts)
    assert card.harness == "evalhub"
    assert attempt.evalhub and attempt.evalhub["mlflow_run_id"] == "mlflow-1"
    assert attempt.total_tokens is not None


def test_recommendation_card_supports_checks_only_cohort(tmp_path: Path) -> None:
    row = record("enmaas-sol", "navigator-happy-path")
    row.dry_run = True
    row.metrics = []
    row.environment.eval_model = ""
    history = tmp_path / "history.jsonl"
    history.write_text(json.dumps(asdict(row)))
    output = tmp_path / "card.json"
    main(
        [
            "compare",
            "--file",
            str(history),
            "--run-id",
            row.run_id,
            "--card",
            "--format",
            "json",
            "--output",
            str(output),
        ]
    )
    card = RecommendationCard.model_validate_json(output.read_bytes())
    attempt = next(a for cell in card.cells for a in cell.attempts)
    assert attempt.hard_checks is True
    assert attempt.judged_overall is None
    assert attempt.mcp_use is None
    assert card.configuration["judge_model"] == ""


def usage(input_tokens: int, output_tokens: int, reasoning: int, cached: int) -> dict[str, int]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "output_reasoning_tokens": reasoning,
        "cache_read_tokens": cached,
    }


def artifact(root: Path, r: EvalRecord) -> Path:
    path = root / r.run_id / r.attempt_id
    path.mkdir(parents=True)
    r.artifact_path = str(path)
    metadata = {
        "id": r.environment.agent_model,
        "model_name": f"actual-{r.environment.agent_model}",
        "base_url": "https://agent.invalid/v1",
        "api": "responses",
        "temperature": None,
        "sampling": "provider-default",
        "extra_settings": {},
        "agent_backend": "pydantic-ai",
        "skill_sha": r.skill_sha,
        "scenario_sha": r.scenario_sha,
        "rubric_version": r.rubric_version,
        "elapsed_s": 21.5,
    }
    (path / "artifact.json").write_text(
        json.dumps(
            {
                "run_id": r.run_id,
                "attempt_id": r.attempt_id,
                "metadata": metadata,
                "tool_schemas": [{"name": "recommend_model"}, {"name": "load_capability"}],
            }
        )
    )
    (path / "messages.json").write_text(
        json.dumps(
            [
                {
                    "kind": "request",
                    "parts": [{"part_kind": "user-prompt", "content": "choose a model"}],
                },
                {
                    "kind": "response",
                    "usage": usage(100, 10, 3, 20),
                    "parts": [
                        {
                            "part_kind": "tool-call",
                            "tool_kind": "capability-load",
                            "tool_name": "load_capability",
                            "tool_call_id": "load",
                        },
                        {
                            "part_kind": "tool-call",
                            "tool_name": "mcp__server__recommend_model",
                            "tool_call_id": "rec",
                        },
                    ],
                },
                {
                    "kind": "request",
                    "parts": [
                        {
                            "part_kind": "tool-return",
                            "tool_name": "recommend_model",
                            "tool_call_id": "rec",
                            "outcome": "success",
                            "content": {"error": "planner error"},
                        },
                        {
                            "part_kind": "tool-return",
                            "tool_kind": "capability-load",
                            "tool_name": "load_capability",
                            "tool_call_id": "load",
                            "outcome": "success",
                            "content": "loaded",
                        },
                    ],
                },
                {
                    "kind": "response",
                    "usage": usage(150, 30, 7, 100),
                    "parts": [{"part_kind": "text", "content": "a recommendation"}],
                },
            ]
        )
    )
    return path


@pytest.fixture
def records(tmp_path: Path) -> list[EvalRecord]:
    rows = [record(model, golden) for model in ("a", "b") for golden in ("happy", "vague")]
    for r in rows:
        artifact(tmp_path, r)
    return rows


def build(records: list[EvalRecord], **kwargs: Any) -> Any:
    return build_skill_comparison(records, run_ids=sorted({r.run_id for r in records}), **kwargs)


def cohort(records: list[EvalRecord]) -> dict[str, Any]:
    return {
        "records": [asdict(r) for r in records],
        "frozen_configuration": {
            "source_commit": "abc1234full",
            "skill_sha": {"navigator": "frozen-skill"},
            "scenario_sha": {r.golden_id: r.scenario_sha for r in records},
            "judge": {
                "provider": "enmaas",
                "model": "judge",
                "base_url": "https://judge.invalid/v1",
            },
            "thresholds": {"use": 0.6, "completion": 0.75, "fidelity": 0.8},
            "versions": {"mcp": "conversation-v2", "fidelity": "v2"},
        },
        "execution_overlaps": [{"agents": ["a", "b"], "seconds": 12.5}],
    }


def test_quality_usage_turns_and_total_time_are_separate(records: list[EvalRecord]) -> None:
    records[1].passed = False
    records[1].checks[1].status = "fail"
    result = build(records)
    a = result.models[0]
    assert (a.samples, a.passed, a.hard_checks_passed, a.routing_passed) == (2, 1, 1, 2)
    assert a.metrics["fitness"].mean == 0.85
    assert a.efficiency["output_tokens"].mean == 40
    assert a.efficiency["reasoning_tokens"].mean == 10  # Included in 40, not added to it.
    assert a.efficiency["input_tokens"].mean == 250
    assert a.efficiency["cache_read_tokens"].mean == 120
    assert a.efficiency["turns"].mean == 5 and a.efficiency["model_responses"].mean == 2
    assert a.efficiency["total_seconds"].mean == 28
    assert a.efficiency["total_seconds"].observed_total == 56
    assert a.efficiency["mcp_calls"].mean == 1 and a.efficiency["mcp_errors"].mean == 1
    assert a.efficiency["capability_loads"].mean == 1


def test_report_explains_fractional_means_in_markdown_and_json(records: list[EvalRecord]) -> None:
    path = Path(records[0].artifact_path) / "messages.json"
    messages = json.loads(path.read_text())
    messages.extend(
        [
            {
                "kind": "response",
                "usage": usage(10, 2, 0, 0),
                "parts": [
                    {
                        "part_kind": "tool-call",
                        "tool_name": "recommend_model",
                        "tool_call_id": "second",
                    }
                ],
            },
            {
                "kind": "request",
                "parts": [{"part_kind": "tool-return", "tool_call_id": "second", "content": {}}],
            },
        ]
    )
    path.write_text(json.dumps(messages))
    report = build(records)
    assert report.models[0].efficiency["mcp_calls"].mean == 1.5
    markdown = render_skill_comparison(report, "markdown")
    payload = json.loads(render_skill_comparison(report, "json"))
    assert "average 5.5 calls" in markdown
    assert "not a combined quality score" in markdown
    assert "average work and time per conversation" in markdown
    assert "average 5.5 calls" in payload["explanations"]["usage_and_tools"]
    assert payload["models"][0]["efficiency"]["mcp_calls"]["mean"] == 1.5


@pytest.mark.parametrize(
    "field,value",
    [
        ("skill_sha", "new"),
        ("scenario_sha", "new"),
        ("rubric_version", "new"),
        ("git.commit", "new"),
        ("environment.eval_model", "other"),
        ("environment.eval_provider", "other"),
        ("environment.eval_model_base_url", "https://other.invalid"),
        ("environment.eval_reasoning_effort", "low"),
        ("environment.cluster_mode", "live"),
        ("environment.mcp_use_threshold", 0.7),
        ("metric.version", "old"),
        ("metric.threshold", 0.9),
    ],
)
def test_incompatible_configurations_are_rejected(
    records: list[EvalRecord], field: str, value: Any
) -> None:
    # Avoid artifact mismatch taking precedence over cross-record compatibility.
    for r in records:
        r.artifact_path = ""
    target: Any = records[-1]
    if field.startswith("metric."):
        target = target.metrics[0]
        field = field.split(".")[1]
    elif "." in field:
        parent, field = field.split(".")
        target = getattr(target, parent)
    setattr(target, field, value)
    with pytest.raises(ValueError, match="Incompatible"):
        build(records)


def test_empty_judge_endpoint_is_accepted_only_when_uniform(records: list[EvalRecord]) -> None:
    for r in records:
        r.environment.eval_model_base_url = ""
    assert build(records).configuration["judge_endpoint"] == ""
    records[-1].environment.eval_model_base_url = "https://other.invalid"
    with pytest.raises(ValueError, match="Incompatible judge endpoint"):
        build(records)


def test_unequal_golden_sets_refuse_aggregate_but_common_scenario_works(
    records: list[EvalRecord],
) -> None:
    with pytest.raises(ValueError, match="different golden sets"):
        build(records[:-1])
    assert [m.samples for m in build(records[:-1], scenario="happy").models] == [1, 1]


def test_unequal_sampling_mix_is_not_silently_averaged(records: list[EvalRecord]) -> None:
    extra = replace(records[0], attempt_id="extra", artifact_path="")
    with pytest.raises(ValueError, match="sampling proportions"):
        build([*records, extra])


def test_dry_runs_duplicates_and_rescores_do_not_inflate_samples(records: list[EvalRecord]) -> None:
    duplicate = deepcopy(records[0])
    rescore = replace(
        records[0],
        run_id="rescoring-run",
        timestamp="2026-11-03T12:00:00+00:00",
        scoring_id="new-score",
        skill_sha="new-skill",
    )
    dry = replace(records[0], run_id="dry", attempt_id="dry-attempt", dry_run=True)
    report = build([*records, duplicate, rescore, dry])
    assert sum(m.samples for m in report.models) == 4
    assert (
        report.excluded["duplicate"]
        == report.excluded["rescore"]
        == report.excluded["dry_run"]
        == 1
    )


def test_latest_scoring_reuses_original_attempt_and_execution_time(
    records: list[EvalRecord],
) -> None:
    original = records[0]
    rescored = deepcopy(original)
    rescored.timestamp = "2026-11-03T12:00:00+00:00"
    rescored.scoring_id = "new-score"
    rescored.agent_seconds = 0.0  # Replay did not run the agent.
    rescored.duration_seconds = 12.0
    rescored.metrics[0].score = 0.95
    report = build_skill_comparison(
        [*records, rescored], run_ids=["run-a", "run-b"], scoring="latest", concurrent=True
    )
    selected = next(a for a in report.attempts if a.record.attempt_id == original.attempt_id)
    assert len(report.attempts) == 4
    assert selected.record.scoring_id == "new-score"
    assert selected.record.metrics[0].score == 0.95
    assert selected.agent_seconds == 20.0
    assert selected.total_seconds == 32.0
    assert report.excluded["rescore"] == 1
    assert report.configuration["concurrent"] is True
    assert "Attempts ran concurrently" in render_skill_comparison(report, "markdown")


def test_latest_scoring_can_select_replay_by_original_run(records: list[EvalRecord]) -> None:
    rescored = replace(
        records[0], run_id="rescored", scoring_id="new-score", timestamp="2026-11-03T12:00:00+00:00"
    )
    report = build_skill_comparison([*records, rescored], run_ids=["run-a"], scoring="latest")
    assert len(report.attempts) == 2
    assert (
        next(a for a in report.attempts if a.record.attempt_id == rescored.attempt_id).record
        is rescored
    )


def test_replay_only_can_select_original_run(records: list[EvalRecord]) -> None:
    rescored = replace(records[0], run_id="rescored", is_rescore=True, agent_seconds=0)
    report = build_skill_comparison([rescored], run_ids=["run-a"], scoring="latest")
    assert report.attempts[0].record is rescored
    assert report.configuration["run_ids"] == ["run-a"]
    with pytest.raises(ValueError, match="Unknown run IDs"):
        build_skill_comparison([rescored], run_ids=["missing"], scoring="latest")


def test_latest_scoring_uses_original_checks_only_execution_time(records: list[EvalRecord]) -> None:
    original = records[0]
    original.dry_run = True
    rescored = replace(
        original,
        dry_run=False,
        scoring_id="new-score",
        timestamp="2026-11-03T12:00:00+00:00",
        agent_seconds=0.0,
    )
    report = build_skill_comparison([*records, rescored], run_ids=["run-a"], scoring="latest")
    selected = next(a for a in report.attempts if a.record.attempt_id == original.attempt_id)
    assert selected.record.scoring_id == "new-score"
    assert selected.agent_seconds == 20.0


def test_latest_replay_can_use_a_new_rubric(records: list[EvalRecord]) -> None:
    original = records[0]
    rescored = deepcopy(original)
    rescored.timestamp = "2026-11-03T12:00:00+00:00"
    rescored.scoring_id = "new-score"
    rescored.is_rescore = True
    rescored.agent_seconds = 0
    rescored.rubric_version = "v3"
    rescored.metrics[2].version = "v3"
    report = build_skill_comparison([original, rescored], run_ids=["run-a"], scoring="latest")
    assert report.configuration["rubric_version"] == "v3"
    assert report.attempts[0].record.scoring_id == "new-score"


@pytest.mark.parametrize("marker", [True, None])
def test_replay_only_uses_artifact_time_and_is_not_original(
    records: list[EvalRecord], marker: bool | None
) -> None:
    rescored = replace(records[0], agent_seconds=0, is_rescore=marker)
    report = build_skill_comparison([rescored], run_ids=["run-a"], scoring="latest")
    assert report.attempts[0].agent_seconds == 21.5
    assert report.attempts[0].total_seconds == 29.5
    with pytest.raises(ValueError, match="No original judged"):
        build_skill_comparison([rescored], run_ids=["run-a"])


def test_marked_replay_without_artifact_has_unknown_execution_time(
    records: list[EvalRecord],
) -> None:
    rescored = replace(records[0], agent_seconds=0, is_rescore=True, artifact_path="")
    report = build_skill_comparison([rescored], run_ids=["run-a"], scoring="latest")
    assert report.attempts[0].agent_seconds is None
    assert report.attempts[0].total_seconds is None
    with pytest.raises(ValueError, match="No original judged"):
        build_skill_comparison([rescored], run_ids=["run-a"])


def test_legacy_zero_without_artifact_has_unverified_origin(records: list[EvalRecord]) -> None:
    unknown = replace(records[0], agent_seconds=0, is_rescore=None, artifact_path="")
    report = build_skill_comparison([unknown], run_ids=["run-a"], scoring="latest")
    assert report.attempts[0].agent_seconds is None
    with pytest.raises(ValueError, match="No original judged"):
        build_skill_comparison([unknown], run_ids=["run-a"])


def test_latest_scoring_rejects_mixed_check_contracts(records: list[EvalRecord]) -> None:
    rescored = replace(
        records[0],
        scoring_id="new-score",
        timestamp="2026-11-03T12:00:00+00:00",
        checks_version="different",
    )
    with pytest.raises(ValueError, match="checks version"):
        build_skill_comparison([*records, rescored], run_ids=["run-a", "run-b"], scoring="latest")


def test_reused_tool_call_ids_count_occurrences_and_match_returns(
    records: list[EvalRecord],
) -> None:
    path = Path(records[0].artifact_path) / "messages.json"
    messages = json.loads(path.read_text())
    messages.extend(
        [
            {
                "kind": "response",
                "parts": [
                    {
                        "part_kind": "tool-call",
                        "tool_name": "recommend_model",
                        "tool_call_id": "reused",
                    },
                    {
                        "part_kind": "tool-call",
                        "tool_name": "recommend_model",
                        "tool_call_id": "reused",
                    },
                ],
            },
            {
                "kind": "request",
                "parts": [
                    {
                        "part_kind": "tool-return",
                        "tool_call_id": "reused",
                        "content": {"success": True},
                    },
                    {
                        "part_kind": "tool-return",
                        "tool_call_id": "reused",
                        "content": {"error": "bad"},
                    },
                ],
            },
            {
                "kind": "response",
                "parts": [
                    {
                        "part_kind": "tool-call",
                        "tool_name": "recommend_model",
                        "tool_call_id": "reused",
                    },
                ],
            },
        ]
    )
    path.write_text(json.dumps(messages))
    obs = read_agent_observations(records[0])
    assert (obs.mcp_calls, obs.mcp_errors, obs.unreturned_mcp_calls) == (4, 2, 1)


def test_rescore_is_detected_without_artifacts_even_when_original_run_not_selected(
    records: list[EvalRecord],
) -> None:
    for r in records:
        r.artifact_path = ""
    rescored = replace(records[0], run_id="rescored", timestamp="2026-11-03T12:00:00+00:00")
    result = build_skill_comparison([*records, rescored], run_ids=["run-b", "rescored"])
    assert result.excluded["rescore"] == 1
    assert [m.model for m in result.models] == ["b"]


@pytest.mark.parametrize("score", [-1.0, float("nan"), float("inf")])
def test_missing_or_errored_scores_are_not_zero(records: list[EvalRecord], score: float) -> None:
    records[0].metrics[0].score = score
    records[1].metrics = records[1].metrics[1:]
    result = build(records)
    stat = result.models[0].metrics["tool_use"]
    assert stat.mean is None and stat.measured == 0 and stat.expected == 2
    assert "n/a [0/2]" in render_skill_comparison(result, "markdown")
    payload = json.loads(render_skill_comparison(result, "json"))
    assert payload["models"][0]["metrics"]["tool_use"]["mean"] is None


def test_genuine_zero_score_is_preserved_with_partial_coverage(records: list[EvalRecord]) -> None:
    records[0].metrics[0].score = 0
    records[1].metrics = records[1].metrics[1:]
    stat = build(records).models[0].metrics["tool_use"]
    assert (stat.mean, stat.measured, stat.expected) == (0, 1, 2)


def test_missing_artifacts_leave_tokens_unavailable_without_losing_quality(
    records: list[EvalRecord],
) -> None:
    for r in records:
        r.artifact_path = ""
    report = build(records)
    assert report.models[0].metrics["tool_use"].mean == 0.8
    assert report.models[0].efficiency["output_tokens"].mean is None
    assert report.models[0].efficiency["mcp_calls"].mean is None
    assert any("No artifact path" in note for note in report.notes)


@pytest.mark.parametrize("change", ["missing-output", "unmeasured", "missing-cache"])
def test_partial_response_usage_is_not_an_undercounted_total(
    records: list[EvalRecord], change: str
) -> None:
    path = Path(records[0].artifact_path) / "messages.json"
    messages = json.loads(path.read_text())
    if change == "missing-output":
        del messages[-1]["usage"]["output_tokens"]
    elif change == "unmeasured":
        messages[-1]["usage"]["unmeasured_requests"] = 1
    else:
        del messages[-1]["usage"]["cache_read_tokens"]
    path.write_text(json.dumps(messages))
    obs = read_agent_observations(records[0])
    assert (obs.cache_read_tokens if change == "missing-cache" else obs.output_tokens) is None
    assert obs.model_responses == 2


def test_identical_messages_count_as_separate_occurrences(records: list[EvalRecord]) -> None:
    path = Path(records[0].artifact_path) / "messages.json"
    messages = json.loads(path.read_text())
    messages.extend(deepcopy(messages[1:3]))
    path.write_text(json.dumps(messages))
    obs = read_agent_observations(records[0])
    assert (obs.output_tokens, obs.model_responses, obs.mcp_calls, obs.unreturned_mcp_calls) == (
        50,
        3,
        2,
        0,
    )


@pytest.mark.parametrize("field,value", [("run_id", "../outside"), ("attempt_id", "/outside")])
def test_portable_artifact_root_rejects_unsafe_ids(
    records: list[EvalRecord], tmp_path: Path, field: str, value: str
) -> None:
    unsafe = replace(records[0], artifact_path="", **{field: value})
    with pytest.raises(ValueError, match="single path components"):
        read_agent_observations(unsafe, tmp_path)


@pytest.mark.parametrize("name", ["artifact.json", "messages.json"])
def test_portable_artifact_root_rejects_symlinks_outside_root(
    records: list[EvalRecord], tmp_path: Path, name: str
) -> None:
    path = Path(records[0].artifact_path) / name
    path.unlink()
    path.symlink_to(tmp_path.parent / "outside")
    with pytest.raises(ValueError, match="escapes root"):
        read_agent_observations(records[0], tmp_path)


def test_portable_artifact_root_finds_original_run_for_rescore(
    records: list[EvalRecord], tmp_path: Path
) -> None:
    original = records[0]
    moved = replace(
        original,
        run_id="rescore-run",
        artifact_path=f"/old/checkout/{original.run_id}/{original.attempt_id}",
    )
    obs = read_agent_observations(moved, tmp_path)
    assert obs.artifact_run_id == original.run_id and obs.output_tokens == 40


def test_missing_timing_is_not_zero_and_explicit_zero_survives(records: list[EvalRecord]) -> None:
    records[0].agent_seconds = records[0].duration_seconds = None
    records[0].artifact_path = ""
    records[1].agent_seconds = records[1].duration_seconds = 0
    records[1].is_rescore = False
    result = build(records)
    stat = result.models[0].efficiency["total_seconds"]
    assert (stat.mean, stat.measured, stat.expected) == (0, 1, 2)
    old = asdict(records[0])
    del old["agent_seconds"]
    del old["duration_seconds"]
    loaded = record_from_dict(old)
    assert loaded.agent_seconds is None and loaded.duration_seconds is None
    assert "n/a" in format_summary([loaded])


def test_item_fractions_remain_visible_in_summary_and_attempt_tables(
    records: list[EvalRecord],
) -> None:
    for r in records:
        r.metrics[0].score = 21 / 22
        r.metrics[1].score = 33 / 34
        for metric in r.metrics[:2]:
            metric.version = "conversation-v3-items"
    summary = format_summary([records[0]], fmt="markdown")
    comparison = render_skill_comparison(build(records), "markdown")
    for rendered in (summary, comparison):
        assert "0.9545" in rendered
        assert "0.9706" in rendered
    assert records[0].metrics[0].score == 21 / 22


def test_current_skill_files_are_not_consulted_and_overlap_is_disclosed(
    records: list[EvalRecord],
) -> None:
    result = build_skill_comparison([], cohort=cohort(records))
    assert result.configuration["skill_sha"] == "frozen-skill"
    assert any("12.50s" in note for note in result.notes)
    assert "not cohort elapsed time" in render_skill_comparison(result)


@pytest.mark.parametrize("change", ["judge", "threshold", "version"])
def test_cohort_configuration_is_checked_against_embedded_records(
    records: list[EvalRecord], change: str
) -> None:
    data = cohort(records)
    if change == "judge":
        data["frozen_configuration"]["judge"]["model"] = "different"
    elif change == "threshold":
        data["frozen_configuration"]["thresholds"]["fidelity"] = 0.9
    else:
        data["frozen_configuration"]["versions"]["mcp"] = "old"
    with pytest.raises(ValueError, match="Cohort"):
        build_skill_comparison([], cohort=data)


def test_checks_only_cohort_accepts_frozen_judge_settings_and_has_no_judged_passes(records):
    for row in records:
        row.dry_run = True
        row.metrics = []
        row.environment.eval_model = ""
    data = cohort(records)
    data["frozen_configuration"]["judge"]["reasoning_effort"] = "low"

    report = build_skill_comparison([], cohort=data, include_checks_only=True)

    assert report.configuration["judge_model"] == ""
    assert all(model.judged_measured == 0 for model in report.models)
    markdown = render_skill_comparison(report, fmt="markdown")
    attempts = {row.attempt_id for row in records}
    cells = [
        [cell.strip() for cell in line.strip("|").split("|")] for line in markdown.splitlines()
    ]
    assert {
        row[2]: row[3] for row in cells if len(row) > 3 and row[2] in attempts
    } == dict.fromkeys(attempts, "n/a")


def test_agent_settings_cannot_change_within_model(records: list[EvalRecord]) -> None:
    p = Path(records[1].artifact_path) / "artifact.json"
    data = json.loads(p.read_text())
    data["metadata"]["extra_settings"] = {"temperature": 1}
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="settings changed"):
        build(records)


def test_native_usage_hash_must_match_frozen_evidence(records: list[EvalRecord]) -> None:
    data = cohort(records)
    data["case_details"] = [
        {
            "attempt_id": records[0].attempt_id,
            "native_sha256": {"original/messages.json": "wrong-hash"},
        }
    ]
    with pytest.raises(ValueError, match="hash differs"):
        build_skill_comparison([], cohort=data)


def test_missing_artifacts_do_not_make_a_rescore_an_original(records: list[EvalRecord]) -> None:
    original = records[0]
    rescored = replace(
        original,
        run_id="rescored",
        artifact_path=f"/missing/{original.run_id}/{original.attempt_id}",
    )
    with pytest.raises(ValueError, match="No original judged"):
        build_skill_comparison([rescored], run_ids=["rescored"])


def test_batch_order_cannot_silently_drop_selected_models(records: list[EvalRecord]) -> None:
    data = cohort(records)
    data["frozen_configuration"]["batch_order"] = ["a"]
    assert [m.model for m in build_skill_comparison([], cohort=data).models] == ["a", "b"]


def test_cli_writes_offline_json_and_preserves_input(
    records: list[EvalRecord], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "cohort.json"
    path.write_text(json.dumps(cohort(records)))
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    output = tmp_path / "output" / "comparison.json"

    def no_network(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Reporting must remain offline")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    main(["compare", "--cohort", str(path), "--format", "json", "--output", str(output)])
    result = json.loads(output.read_text())
    assert (
        len(result["attempts"]) == 4
        and result["models"][0]["efficiency"]["output_tokens"]["mean"] == 40
    )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_cli_refuses_to_overwrite_cohort(records: list[EvalRecord], tmp_path: Path) -> None:
    path = tmp_path / "cohort.json"
    contents = json.dumps(cohort(records))
    path.write_text(contents)
    with pytest.raises(SystemExit) as exc:
        main(["compare", "--cohort", str(path), "--output", str(path)])
    assert exc.value.code == 2 and path.read_text() == contents


def test_cli_handles_incompatible_runs_with_actionable_error(
    records: list[EvalRecord], tmp_path: Path, capsys: Any
) -> None:
    path = tmp_path / "history.jsonl"
    records[-1].skill_sha = "different"
    records[-1].artifact_path = ""
    path.write_text("\n".join(json.dumps(asdict(r)) for r in records))
    with pytest.raises(SystemExit) as exc:
        main(["compare", "--file", str(path), "--run-id", "run-a", "--run-id", "run-b"])
    assert exc.value.code == 2 and "Incompatible skill hash" in capsys.readouterr().err


def test_skill_history_needs_selection_and_legacy_lcs_missing_scores_stay_na(
    records: list[EvalRecord],
) -> None:
    with pytest.raises(ValueError, match="explicit"):
        provider_comparison_report(records)
    legacy = [
        replace(
            records[0],
            skill="",
            metrics=[],
            environment=replace(records[0].environment, agent_backend="lcs"),
        ),
        replace(
            records[2], skill="", environment=replace(records[2].environment, agent_backend="lcs")
        ),
    ]
    assert "n/a" in provider_comparison_report(legacy)
    assert "n/a" in provider_comparison_report([*legacy, records[1]], scenario="happy")
    with pytest.raises(ValueError, match="explicit"):
        provider_comparison_report([*legacy, records[1]], scenario="vague")


def test_markdown_has_valid_separators_for_single_character_columns() -> None:
    text = format_table(["N"], [["1"]], ["r"], fmt="markdown")
    assert text.splitlines()[1] == "| ---: |"


def test_reader_skips_malformed_objects_and_keeps_unknown_fields_compatible(tmp_path: Path) -> None:
    r = asdict(record("a", "happy"))
    r["future_field"] = "ignored"
    path = tmp_path / "data.jsonl"
    path.write_text("[]\n" + json.dumps(r) + "\n")
    assert len(load_records(str(path))) == 1
