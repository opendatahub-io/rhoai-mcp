"""Credential redaction for eval artifacts and telemetry."""

import json

import pytest
from evals.agent.redaction import EvalRedactor
from evals.agent.transcript import AttemptArtifact
from evals.skills.attempt import _redact_artifact


def test_redacts_json_property_names_and_preserves_labels():
    secret = "synthetic-api-key-123"
    redactor = EvalRedactor(secret)
    label = redactor.text(secret)
    payload = {"ordinary": {secret: "***REDACTED_SECRET_ASSIGNMENT***"}, "label": label}

    cleaned = redactor.text(json.dumps(payload))
    assert secret not in cleaned
    assert json.loads(cleaned) == {
        "ordinary": {label: "***REDACTED_SECRET_ASSIGNMENT***"},
        "label": label,
    }
    assert redactor.text(cleaned) == cleaned
    assert redactor.sanitize({1: secret}) == {1: label}


@pytest.mark.parametrize("prefix", ["", "Provider error: "])
def test_redacts_json_with_trailing_status(prefix):
    secret = 'synthetic-"credential'
    error = prefix + json.dumps({"error": {"api_key": secret}}) + " HTTP 401"
    cleaned = EvalRedactor().text(error)
    assert secret not in cleaned and json.dumps(secret)[1:-1] not in cleaned
    assert "[redacted:" in cleaned and cleaned.endswith(" HTTP 401")


def test_collects_metadata_credentials_before_sanitizing_artifact():
    secret = "synthetic-metadata-key"
    artifact = AttemptArtifact(
        attempt_id="attempt",
        run_id="run",
        messages_json=json.dumps([{"content": secret}]).encode(),
        final_output=secret,
        task=secret,
        metadata={"extra_settings": {"api_key": secret}, "error": secret},
    )
    _redact_artifact(artifact, EvalRedactor())
    assert secret not in artifact.messages_json.decode()
    assert secret not in json.dumps([artifact.final_output, artifact.task, artifact.metadata])
    assert json.loads(artifact.messages_json)[0]["content"].startswith("[redacted:")
