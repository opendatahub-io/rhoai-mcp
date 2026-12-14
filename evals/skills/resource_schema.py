"""Validation of created KServe resources against pinned CRD schemas.

RHAI-152090 (RHAI-150296 rework, task T6): the Evaluation-Card strategy grades
the Deployment card on consistent KServe resource creation — not status — and
requires created specs to be valid against pinned KServe CRD schemas. The mock
cluster has no admission control (it accepts anything), so validation happens
grader-side against the pinned, typed schemas in evals/config/kserve-crds-schema.yaml
(upstream KServe v0.15.1; the ci/kind/kserve-crds.yaml stubs are passthrough and
must not be used for this).

Known gap pinned by tests/evals/test_resource_schema.py: the CRD schema does not
require a model type inside spec.predictor (upstream enforces that via admission
webhook) — callers grading Deployment runs should add that structural check.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from jsonschema.validators import validator_for

_SCHEMA_FILE = Path(__file__).resolve().parents[2] / "evals" / "config" / "kserve-crds-schema.yaml"


@lru_cache(maxsize=1)
def _load_crd_schemas() -> dict[str, dict[str, Any]]:
    """Load the pinned CRD openAPIV3Schemas keyed by CRD name."""
    schemas: dict[str, dict[str, Any]] = {}
    for doc in yaml.safe_load_all(_SCHEMA_FILE.read_text()):
        if not doc or doc.get("kind") != "CustomResourceDefinition":
            continue
        for version in doc["spec"]["versions"]:
            schema = version.get("schema", {}).get("openAPIV3Schema")
            if schema:
                schemas[doc["metadata"]["name"]] = schema
    return schemas


def validate_inference_service_cr(body: dict[str, Any]) -> list[str]:
    """Validate an InferenceService body against the pinned KServe CRD schema.

    Returns a list of human-readable error strings; empty means valid.
    """
    schema = _load_crd_schemas().get("inferenceservices.serving.kserve.io")
    if schema is None:
        raise RuntimeError("pinned inferenceservices CRD schema not found")

    validator = validator_for(schema)
    validator.check_schema(schema)
    errors = sorted(validator(schema).iter_errors(body), key=lambda e: list(e.absolute_path))
    return [f"{'.'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}" for e in errors]


def validate_serving_runtime_cr(body: dict[str, Any]) -> list[str]:
    """Validate a ServingRuntime body against the pinned KServe CRD schema.

    Returns a list of human-readable error strings; empty means valid.
    """
    schema = _load_crd_schemas().get("servingruntimes.serving.kserve.io")
    if schema is None:
        raise RuntimeError("pinned servingruntimes CRD schema not found")

    validator = validator_for(schema)
    validator.check_schema(schema)
    errors = sorted(validator(schema).iter_errors(body), key=lambda e: list(e.absolute_path))
    return [f"{'.'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}" for e in errors]
