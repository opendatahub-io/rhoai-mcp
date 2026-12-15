"""Load skill records and their replay artifacts from selected EvalHub downloads."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from evals.reporting.models import EvalRecord
from evals.reporting.reader import record_from_dict

if TYPE_CHECKING:
    from collections.abc import Iterable

_REPLAY_FILES = ("artifact.json", "messages.json", "deployment_evidence.json")


def _contained(root: Path, path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Artifact path escapes EvalHub download {root}")
    return resolved


def _artifact_directory(root: Path, record: EvalRecord) -> Path:
    recorded = Path(record.artifact_path) if record.artifact_path else None
    run_id = (
        recorded.parent.name if recorded and recorded.name == record.attempt_id else record.run_id
    )
    if any(
        not value or value in {".", ".."} or Path(value).name != value
        for value in (run_id, record.attempt_id)
    ):
        raise ValueError("EvalHub run and attempt IDs must be single path components")
    return root / run_id / record.attempt_id


def _files(path: Path) -> dict[str, str]:
    digests = {}
    for name in _REPLAY_FILES:
        file = path / name
        if file.is_file():
            with file.open("rb") as stream:
                digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digests


def _lineage(root: Path) -> dict[str, str | int] | None:
    index = _contained(root, root / "evalhub_download.json")
    if not index.exists():
        return None
    payload = json.loads(index.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid EvalHub download index: {index}")
    keys = ("job_id", "job_state", "benchmark_id", "mlflow_run_id", "skill_run_id")
    metadata = {key: payload[key] for key in keys if payload.get(key) is not None}
    if (
        any(not isinstance(value, str) or not value for value in metadata.values())
        or not {"job_id", "mlflow_run_id"} <= metadata.keys()
    ):
        raise ValueError(f"Missing or invalid EvalHub provenance in {index}")
    benchmark_index = payload.get("benchmark_index")
    if benchmark_index is not None:
        if type(benchmark_index) is not int or benchmark_index < 0:
            raise ValueError(f"Invalid EvalHub benchmark index in {index}")
        metadata["benchmark_index"] = benchmark_index
    return metadata


def load_downloaded_records(
    roots: Iterable[Path], *, input_paths: set[Path] | None = None
) -> list[EvalRecord]:
    """Use only explicitly selected MLflow-run roots and their local artifacts.

    Identical scoring records copied into multiple roots are collapsed. Prefer a
    complete copy of an attempt when its files agree with the partial copy.
    When requested, collect input paths from every root, including duplicate copies.
    """
    records: dict[tuple[str, str], EvalRecord] = {}
    for root in dict.fromkeys(path.resolve() for path in roots):
        history = _contained(root, root / "skill_history.jsonl")
        if not history.is_file():
            raise ValueError(f"EvalHub download has no skill_history.jsonl: {root}")
        lineage = _lineage(root)
        if input_paths is not None:
            input_paths.update((history, (root / "evalhub_download.json").resolve()))
        found = False
        with history.open(encoding="utf-8") as stream:
            for line_num, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                found = True
                try:
                    record = record_from_dict(json.loads(line))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid EvalHub record in {history}:{line_num}") from exc
                if not record.skill or not record.attempt_id or not record.scoring_id:
                    raise ValueError(f"Missing EvalHub scoring identity in {history}:{line_num}")
                path = _artifact_directory(root, record)
                replay_files = [_contained(root, path / name) for name in _REPLAY_FILES]
                if input_paths is not None:
                    input_paths.update(replay_files)
                if lineage and (
                    lineage.get("benchmark_id", record.skill) != record.skill
                    or lineage.get("skill_run_id", path.parent.name) != path.parent.name
                ):
                    raise ValueError(f"EvalHub download index does not match history: {root}")
                record = replace(record, artifact_path=str(path), evalhub=lineage)
                key = record.attempt_id, record.scoring_id
                previous = records.get(key)
                if previous is None:
                    records[key] = record
                    continue
                previous_path = Path(previous.artifact_path)
                if previous_path.parts[-2:] != path.parts[-2:] or previous != replace(
                    record, artifact_path=previous.artifact_path, evalhub=previous.evalhub
                ):
                    raise ValueError(f"Conflicting EvalHub records for attempt {record.attempt_id}")
                if (
                    previous.evalhub
                    and record.evalhub
                    and any(
                        previous.evalhub[name] != record.evalhub[name]
                        for name in ("job_id", "mlflow_run_id")
                    )
                ):
                    raise ValueError(
                        f"Conflicting EvalHub provenance for attempt {record.attempt_id}"
                    )
                before, after = _files(previous_path), _files(path)
                if any(before[name] != after[name] for name in before.keys() & after.keys()):
                    raise ValueError(
                        f"Conflicting EvalHub artifacts for attempt {record.attempt_id}"
                    )
                if before.keys() < after.keys():
                    records[key] = replace(record, evalhub=record.evalhub or previous.evalhub)
                elif not after.keys() <= before.keys():
                    raise ValueError(
                        f"Partial EvalHub copies differ for attempt {record.attempt_id}"
                    )
                elif previous.evalhub is None and record.evalhub:
                    records[key] = replace(previous, evalhub=record.evalhub)
        if not found:
            raise ValueError(f"EvalHub download has an empty skill history: {root}")
    return list(records.values())
