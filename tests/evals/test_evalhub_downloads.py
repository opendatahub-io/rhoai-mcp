"""Offline download provenance and reporting fixtures."""

import json
import shutil
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from evals.evalhub import download_artifacts
from evals.reporting.evalhub_downloads import load_downloaded_records
from evals.reporting.models import EnvironmentRecord, EvalRecord, GitRecord
from evals.reporting.observations import read_agent_observations


def download_fixture(root, model):
    record = EvalRecord(
        run_id=f"skill-run-{model}",
        timestamp="2026-12-14T00:00:00+00:00",
        scenario="navigator-deploy-approved",
        git=GitRecord(commit="pinned", branch="unknown"),
        environment=EnvironmentRecord("pydantic-ai", model, "", "openai", "glm", "mock", 0.5, 0.6),
        attempt_id=f"attempt-{model}",
        scoring_id=f"score-{model}",
        skill="navigator-deploy",
        golden_id="navigator-deploy-approved",
    )
    replay = root / record.run_id / record.attempt_id
    replay.mkdir(parents=True)
    record.artifact_path = str((root / replay.relative_to(root)).absolute())
    (root / "skill_history.jsonl").write_text(json.dumps(asdict(record)) + "\n")
    (replay / "artifact.json").write_text(
        json.dumps({"attempt_id": record.attempt_id, "run_id": record.run_id, "metadata": {}})
    )
    (replay / "messages.json").write_text(
        json.dumps([{"kind": "response", "usage": {"input_tokens": 12, "output_tokens": 3}}])
    )
    return replay.relative_to(root)


def test_load_relocated_roots_and_identical_downloads(tmp_path):
    original = tmp_path / "job-1" / "mlflow-1"
    directory = download_fixture(original, "sol")
    relocated = tmp_path / "another-dir" / "renamed-job-run"
    relocated.parent.mkdir()
    original.rename(relocated)
    duplicate = tmp_path / "duplicate"
    shutil.copytree(relocated, duplicate)
    second = tmp_path / "job-2" / "mlflow-2"
    download_fixture(second, "opus")

    records = load_downloaded_records([relocated, duplicate, second, relocated])
    assert [r.attempt_id for r in records] == ["attempt-sol", "attempt-opus"]
    assert records[0].artifact_path == str(relocated / directory)
    assert records[0].evalhub is None
    assert read_agent_observations(records[0]).input_tokens == 12
    assert read_agent_observations(records[1]).output_tokens == 3


def test_loader_keeps_partial_records_with_unavailable_observations(tmp_path):
    partial = tmp_path / "partial"
    directory = download_fixture(partial, "glm")
    complete = tmp_path / "complete"
    shutil.copytree(partial, complete)
    (partial / directory / "messages.json").unlink()

    (record,) = load_downloaded_records([partial])
    observations = read_agent_observations(record)
    assert observations.input_tokens is None
    assert "Native messages unavailable" in observations.warnings[0]
    (record,) = load_downloaded_records([partial, complete])
    assert record.artifact_path == str(complete / directory)
    assert read_agent_observations(record).input_tokens == 12


def test_loader_rejects_missing_history_and_conflicting_copies(tmp_path):
    with pytest.raises(ValueError, match="no skill_history.jsonl"):
        load_downloaded_records([tmp_path])

    original = tmp_path / "original"
    directory = download_fixture(original, "sol")
    duplicate = tmp_path / "duplicate"
    shutil.copytree(original, duplicate)
    (duplicate / directory / "messages.json").write_text("[]")
    with pytest.raises(ValueError, match="Conflicting EvalHub artifacts"):
        load_downloaded_records([original, duplicate])


def test_loader_rejects_symlink_outside_download_root(tmp_path):
    root = tmp_path / "job" / "mlflow"
    artifact = root / download_fixture(root, "opus") / "messages.json"
    outside = tmp_path / "outside.json"
    artifact.rename(outside)
    artifact.symlink_to(outside)
    with pytest.raises(ValueError, match="Artifact path escapes EvalHub download"):
        load_downloaded_records([root])


def test_downloader_retains_available_runs_when_a_selected_job_is_partial(tmp_path, monkeypatch):
    monkeypatch.delenv("EVALHUB_TENANT", raising=False)
    benchmark = {"id": "navigator-deploy", "benchmark_index": 0}
    jobs = {
        "job-1": {
            "resource": {"id": "job-1", "tenant": "evals"},
            "status": {"state": "completed", "benchmarks": [benchmark]},
            "results": {
                "benchmarks": [
                    {
                        **benchmark,
                        "mlflow_run_id": "mlflow-1",
                        "additional_info": {"skill_run_id": "skill-run-sol"},
                    }
                ]
            },
        },
        "job-2": {
            "resource": {"id": "job-2", "tenant": "evals"},
            "status": {"state": "partially_failed", "benchmarks": [benchmark]},
        },
    }
    monkeypatch.setattr(
        download_artifacts.subprocess,
        "check_output",
        lambda command: json.dumps([jobs[command[3]]]),
    )
    monkeypatch.setattr(sys, "argv", ["download_artifacts", "--output", str(tmp_path), *jobs])

    class TrackingServer:
        def get_run(self, run_id):
            assert run_id == "mlflow-1"
            return SimpleNamespace(info=SimpleNamespace(artifact_uri="mlflow-artifacts:/mlflow-1"))

        def download_artifacts(self, run_id, path, destination):
            assert run_id == "mlflow-1"
            assert path == ""
            download_fixture(Path(destination), "sol")

    @contextmanager
    def connect(tenant):
        assert tenant == "evals"
        yield TrackingServer()

    monkeypatch.setattr(download_artifacts, "connect", connect)
    with pytest.raises(ValueError, match="No MLflow run ID for job-2/navigator-deploy"):
        download_artifacts.main()

    destination = tmp_path / "job-1" / "mlflow-1"
    index = json.loads((destination / "evalhub_download.json").read_text())
    assert index == {
        "job_id": "job-1",
        "job_state": "completed",
        "benchmark_id": "navigator-deploy",
        "benchmark_index": 0,
        "mlflow_run_id": "mlflow-1",
        "skill_run_id": "skill-run-sol",
    }
    (record,) = load_downloaded_records([destination])
    assert record.evalhub == index
    assert record.run_id == index["skill_run_id"]
    assert record.attempt_id == "attempt-sol"


def test_downloader_fetches_rest_job_metadata_with_one_client(monkeypatch):
    monkeypatch.setenv("EVALHUB_BASE_URL", "https://evalhub.example")
    monkeypatch.setenv("EVALHUB_TENANT", "evals")
    monkeypatch.setenv("EVALHUB_TOKEN", "test-token")
    clients = []
    client_class = httpx2.Client

    def respond(request):
        assert request.method == "GET"
        assert request.headers["X-Tenant"] == "evals"
        assert request.headers["Authorization"] == "Bearer test-token"
        job_id = request.url.path.rsplit("/", 1)[1]
        assert str(request.url) == f"https://evalhub.example/api/v1/evaluations/jobs/{job_id}"
        return httpx2.Response(200, json={"resource": {"id": job_id}})

    def client(**kwargs):
        instance = client_class(transport=httpx2.MockTransport(respond), **kwargs)
        clients.append(instance)
        return instance

    monkeypatch.setattr(httpx2, "Client", client)
    jobs = list(download_artifacts.evalhub_jobs(["job-1", "job-2"], "evalhub"))
    assert [job["resource"]["id"] for job in jobs] == ["job-1", "job-2"]
    assert len(clients) == 1
