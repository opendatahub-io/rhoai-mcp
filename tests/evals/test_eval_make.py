"""Exercise skill Make entry points without contacting providers or a cluster."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
EVALHUB = ROOT / "evals" / "evalhub"
GLM = "rits/zai-org/glm-5-3"
MESSAGES_URL = "https://api.enmaas.devshift.net"
RESPONSES_URL = f"{MESSAGES_URL}/v1"


@pytest.fixture
def run_make(monkeypatch):
    if shutil.which("make") is None:
        pytest.skip("requires make")
    for key in ("MAKEFLAGS", "SKILL", "PROVIDER_ID", "CONFIG", "CONFIGS", "ADDITIONAL_MODELS"):
        monkeypatch.delenv(key, raising=False)

    def run(*args, cwd=ROOT):
        return subprocess.run(
            ["make", "--no-print-directory", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    return run


@pytest.mark.parametrize(
    ("override", "skill", "module"),
    [
        ([], "navigator", "test_navigator.py"),
        (["SKILL=navigator-deploy"], "navigator-deploy", "test_navigator_deploy.py"),
    ],
)
def test_root_skill_dry_run(run_make, override, skill, module):
    result = run_make(
        "-n",
        "CONTAINER_RUNTIME=podman",
        "eval-skills",
        "eval-skills-judge",
        "eval-compare",
        "ARGS=--run-id selected",
        *override,
    )
    pytest_args = f"uv run --group skill-eval pytest evals/skills/{module} -v -s --reruns 0"
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"RHOAI_EVAL_SKILL_JUDGE=0 {pytest_args}",
        f"RHOAI_EVAL_SKILL_JUDGE=1 {pytest_args}",
        f'uv run --group eval python -m evals.reporting.cli compare --skill "{skill}" --run-id selected',
    ]


def test_standalone_model_override_and_judge_mode(run_make, tmp_path, monkeypatch):
    uv = tmp_path / "uv"
    uv.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$RHOAI_EVAL_SKILL_JUDGE" "$RHOAI_EVAL_AGENT_MODELS"\n'
    )
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("RHOAI_EVAL_SKILL_JUDGE", "1")
    result = run_make(
        "CONTAINER_RUNTIME=podman",
        "eval-skills",
        "eval-skills-judge",
        "RHOAI_EVAL_AGENT_MODELS=enmaas-deepseek",
    )
    assert result.returncode == 0, result.stderr
    actual = [line for line in result.stdout.splitlines() if not line.startswith("RHOAI_")]
    assert actual == ["0", "enmaas-deepseek", "1", "enmaas-deepseek"]


def test_help_and_invalid_skill(run_make):
    root_help = run_make("CONTAINER_RUNTIME=podman", "help")
    assert root_help.returncode == 0, root_help.stderr
    assert "SKILL=navigator or navigator-deploy" in root_help.stdout
    hub_help = run_make("help", cwd=EVALHUB)
    assert hub_help.returncode == 0, hub_help.stderr
    assert 'ADDITIONAL_MODELS="ergo muse-spark"' in hub_help.stdout
    for target in ("eval-skills", "eval-skills-judge", "eval-compare"):
        result = run_make("-n", "CONTAINER_RUNTIME=podman", target, "SKILL=unknown")
        assert result.returncode != 0
        assert "Unsupported SKILL 'unknown'" in result.stderr


@pytest.mark.parametrize("skill", ["navigator", "navigator-deploy"])
def test_evalhub_report_uses_shared_markdown_comparison(run_make, tmp_path, monkeypatch, skill):
    journal = tmp_path / "uv-calls.jsonl"
    script = tmp_path / "uv.py"
    script.write_text(
        "import json, os, sys\n"
        "with open(os.environ['TEST_UV_JOURNAL'], 'a') as f:\n"
        "    print(json.dumps(sys.argv[1:]), file=f)\n"
    )
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/sh\nexec "$TEST_UV_PYTHON" "$TEST_UV_SCRIPT" "$@"\n')
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TEST_UV_JOURNAL", str(journal))
    monkeypatch.setenv("TEST_UV_PYTHON", sys.executable)
    monkeypatch.setenv("TEST_UV_SCRIPT", str(script))
    download = str(tmp_path / "selected $run; [1]")
    report = tmp_path / "reports $(literal); [1]"
    result = run_make(
        "report",
        f"SKILL={skill}",
        "CONCURRENT=1",
        f"REPORT_DIR={report}",
        f"REPORT_ARGS=--download-root {shlex.quote(download)}",
        cwd=EVALHUB,
    )
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in journal.read_text().splitlines()]
    comparison = calls[-1]
    assert comparison[7:9] == ["--skill", skill]
    assert "--card" not in comparison
    assert comparison[comparison.index("--format") + 1] == "markdown"
    assert "--concurrent" in comparison
    filename = (
        "deployment-comparison.md" if skill == "navigator-deploy" else "navigator-comparison.md"
    )
    assert comparison[comparison.index("--output") + 1] == str(report / filename)
    assert comparison[comparison.index("--download-root") + 1] == download
    assert len(calls) == 3
    assert "--card" in calls[0]
    assert "--include-ergo" not in calls[0]
    assert "render-card" in calls[1]
    prefix = "deployment" if skill == "navigator-deploy" else "navigator"
    assert calls[0][calls[0].index("--output") + 1] == str(report / f"{prefix}-card.json")
    assert calls[1][calls[1].index("--output") + 1] == str(report / f"{prefix}-card.md")


@pytest.fixture
def evalhub_stub(run_make, tmp_path, monkeypatch):
    if shutil.which("jq") is None:
        pytest.skip("requires jq for the EvalHub Makefile")
    journal = tmp_path / "jobs.jsonl"
    journal.touch()
    script = tmp_path / "evalhub.py"
    script.write_text(
        """\
import json
import os
import sys
from pathlib import Path

command, subcommand, *arguments = sys.argv[1:]
assert command == "eval"
if subcommand == "run":
    flag, manifest, *format_args = arguments
    assert flag == "--config" and format_args == ["--format", "json"]
    journal = Path(os.environ["TEST_EVALHUB_JOURNAL"])
    index = len(journal.read_text().splitlines()) + 1
    job_id = f"job-{index}"
    with journal.open("a") as stream:
        print(json.dumps({"id": job_id, "config": Path(manifest).read_text()}), file=stream)
    print(json.dumps([{"resource": {"id": job_id}}]))
elif subcommand == "status":
    job_id, *format_args = arguments
    assert format_args == ["--format", "json"]
    state = {"job-1": "failed", "job-2": "completed", "job-3": "partially_failed"}[job_id]
    print(json.dumps([{"resource": {"id": job_id}, "status": {"state": state}}]))
else:
    raise AssertionError(subcommand)
"""
    )
    binary = tmp_path / "evalhub"
    binary.write_text('#!/bin/sh\nexec "$TEST_PYTHON" "$TEST_EVALHUB_SCRIPT" "$@"\n')
    binary.chmod(0o755)
    monkeypatch.setenv("TEST_PYTHON", sys.executable)
    monkeypatch.setenv("TEST_EVALHUB_SCRIPT", str(script))
    monkeypatch.setenv("TEST_EVALHUB_JOURNAL", str(journal))

    def run(*args, cwd=EVALHUB):
        result = run_make(*args, f"EVALHUB={binary}", cwd=cwd)
        submissions = [json.loads(line) for line in journal.read_text().splitlines()]
        return result, submissions

    return run


@pytest.mark.parametrize(
    ("overrides", "skill", "additional"),
    [
        ([], "navigator", ()),
        (["ADDITIONAL_MODELS=ergo"], "navigator", ("ergo",)),
        (["SKILL=navigator-deploy"], "navigator-deploy", ()),
        (
            ["SKILL=navigator-deploy", "ADDITIONAL_MODELS=ergo muse-spark"],
            "navigator-deploy",
            ("ergo", "muse-spark"),
        ),
        (
            ["ADDITIONAL_MODELS=\tergo\nopenai  muse-spark\tergo  "],
            "navigator",
            ("ergo", "muse-spark"),
        ),
    ],
)
def test_submit_skill_roster(evalhub_stub, overrides, skill, additional):
    result, submissions = evalhub_stub("run", "PROVIDER_ID=123", *overrides)
    assert result.returncode == 0, result.stderr
    models = [
        ("openai", "gpt-5.6-sol", "responses", RESPONSES_URL),
        ("glm", GLM, "responses", RESPONSES_URL),
        ("anthropic", "claude-opus-4-6", "messages", MESSAGES_URL),
    ]
    optional_models = {
        "ergo": "rits/Amazon-FMR/Ergo",
        "muse-spark": "rits/meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
    }
    models.extend(
        (model, optional_models[model], "responses", RESPONSES_URL) for model in additional
    )
    assert len(submissions) == len(models)
    for submission, (_, model, api, url) in zip(submissions, models, strict=True):
        config = yaml.safe_load(submission["config"])
        assert config["model"] == {"name": model, "url": url, "auth": {"secret_ref": "enmaas-key"}}
        parameters = {"agent_api": api, "judge": True, "judge_model": GLM}
        if skill == "navigator" and api == "messages":
            parameters["extra_settings"] = {"anthropic_thinking": {"type": "adaptive"}}
        assert config["benchmarks"] == [
            {
                "id": skill,
                "provider_id": "123",
                "parameters": parameters,
                "primary_score": {"metric": "skill_score_v1"},
            }
        ]
        assert config["experiment"] == {"name": "rhoai-skills"}
    assert result.stdout.splitlines() == [
        f"{submission['id']}\tconfig/{skill}-sweep/{file_name}.yaml"
        for submission, (file_name, _, _, _) in zip(submissions, models, strict=True)
    ]


def test_submit_explicit_manifests(evalhub_stub, tmp_path):
    first = tmp_path / "path with a space.yaml"
    second = tmp_path / "second.yaml"
    first.write_text("name: first\n")
    second.write_text("name: second\n")
    result, submissions = evalhub_stub(
        "run", "SKILL=ignored", f"CONFIG={first}", f"CONFIGS={second}"
    )
    assert result.returncode == 0, result.stderr
    assert [entry["config"] for entry in submissions] == [first.read_text(), second.read_text()]
    assert result.stdout.splitlines() == [f"job-1\t{first}", f"job-2\t{second}"]


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        (["SKILL=unknown"], "Unsupported SKILL"),
        ([], "Set PROVIDER_ID"),
        (["PROVIDER_ID=REPLACE_WITH_PROVIDER_ID"], "Set PROVIDER_ID"),
    ],
)
def test_reject_invalid_roster_before_submission(evalhub_stub, overrides, error):
    result, submissions = evalhub_stub("run", *overrides)
    assert result.returncode != 0
    assert error in result.stderr
    assert submissions == []


def test_reject_unresolved_placeholder_in_last_roster_manifest(evalhub_stub, tmp_path):
    checkout = tmp_path / "evalhub-checkout"
    roster = Path("config/navigator-deploy-sweep")
    shutil.copytree(EVALHUB / roster, checkout / roster)
    shutil.copy2(EVALHUB / "Makefile", checkout)
    last = checkout / roster / "ergo.yaml"
    last.write_text(last.read_text().replace("enmaas-key", "REPLACE_WITH_SECRET"))
    result, submissions = evalhub_stub(
        "run",
        "PROVIDER_ID=registered-id",
        "SKILL=navigator-deploy",
        "ADDITIONAL_MODELS=ergo",
        cwd=checkout,
    )
    assert result.returncode != 0
    assert "Unresolved placeholder in roster manifest" in result.stderr
    assert submissions == []


def test_monitor_reports_all_job_ids_and_terminal_failures(evalhub_stub):
    result, _ = evalhub_stub("monitor", "JOB_IDS=job-1 job-2 job-3")
    assert result.returncode != 0
    reported = [tuple(line.split("\t")[1:3]) for line in result.stdout.splitlines()]
    assert reported == [("job-1", "failed"), ("job-2", "completed"), ("job-3", "partially_failed")]


def test_deployment_opus_target_and_glm_judge_have_distinct_routes(monkeypatch):
    sdk = pytest.importorskip("evalhub.adapter", reason="requires the evalhub dependency group")
    from evalhub.adapter.auth import ModelCredentials
    from evals.evalhub import adapter

    manifest = yaml.safe_load(
        (EVALHUB / "config/navigator-deploy-sweep/anthropic.yaml").read_text()
    )
    secret = yaml.safe_load((EVALHUB / "config/enmaas-key.example.yaml").read_text())
    assert secret["metadata"]["name"] == manifest["model"]["auth"]["secret_ref"]
    credentials = {
        "judge_api-key": "stub-judge-key",
        "judge_url": secret["stringData"]["judge_url"],
    }
    monkeypatch.setattr(adapter, "read_model_auth_key", credentials.get)
    monkeypatch.setattr(
        adapter, "resolve_model_credentials", lambda: ModelCredentials(api_key="stub-target-key")
    )
    monkeypatch.setattr(adapter, "create_judge_llm", lambda config: config)
    benchmark = manifest["benchmarks"][0]
    spec = sdk.JobSpec(
        id="stub-job",
        benchmark_id=benchmark["id"],
        benchmark_index=0,
        provider_id="test-provider",
        model=manifest["model"],
        parameters=benchmark["parameters"],
        callback_url="http://localhost",
        experiment_name=manifest["experiment"]["name"],
    )
    agent, _, judge_config = adapter._connections(spec, adapter.Parameters(**spec.parameters))
    assert agent.settings()["anthropic_thinking"] == {"type": "adaptive"}
    assert (agent.api, agent.base_url, agent.api_key) == (
        "messages",
        MESSAGES_URL,
        "stub-target-key",
    )
    assert judge_config.eval_model == GLM
    assert judge_config.eval_model_base_url == RESPONSES_URL
    assert judge_config.eval_api_key == credentials["judge_api-key"]
