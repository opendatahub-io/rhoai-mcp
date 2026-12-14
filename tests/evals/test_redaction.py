"""Credential redaction for eval artifacts and telemetry."""

import json

from evals.agent.redaction import EvalRedactor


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
