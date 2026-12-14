"""Tests for KServe CRD-schema validation of created resources (RHAI-152090).

The mock cluster accepts any spec (no admission control). The strategy's
grading risk — "the mock accepts specs a real API server rejects" — is
mitigated by validating created specs against the pinned, typed KServe CRD
schemas in evals/config/kserve-crds-schema.yaml.

Two findings pinned by these tests:
- the ci/kind/kserve-crds.yaml schemas are passthrough stubs
  (x-kubernetes-preserve-unknown-fields, no typed properties), so KIND
  admission with them validates nothing; the eval-side pin uses the real
  upstream schemas (KServe v0.15.1 install manifest).
- the CRD schema enforces structural fields (spec.predictor required,
  modelFormat.name required, integer minReplicas) but not the presence of a
  model type — KServe enforces that via admission webhook. Grading must add
  that structural check separately.
"""

from __future__ import annotations

from evals.skills.resource_schema import validate_inference_service_cr


def _valid_isvc_body() -> dict:
    return {
        "apiVersion": "serving.kserve.io/v1beta1",
        "kind": "InferenceService",
        "metadata": {"name": "granite-3b", "namespace": "production-models"},
        "spec": {
            "predictor": {
                "minReplicas": 1,
                "model": {
                    "modelFormat": {"name": "pytorch"},
                    "runtime": "vllm-runtime",
                    "storageUri": "s3://models/granite-3b",
                    "resources": {
                        "requests": {"nvidia.com/gpu": "2"},
                        "limits": {"nvidia.com/gpu": "2"},
                    },
                },
            }
        },
    }


class TestInferenceServiceSchemaValidation:
    def test_valid_cr_passes(self) -> None:
        assert validate_inference_service_cr(_valid_isvc_body()) == []

    def test_cr_missing_predictor_fails(self) -> None:
        body = _valid_isvc_body()
        del body["spec"]["predictor"]
        errors = validate_inference_service_cr(body)
        assert errors, "expected validation errors for missing spec.predictor (required)"

    def test_cr_modelformat_without_name_fails(self) -> None:
        body = _valid_isvc_body()
        body["spec"]["predictor"]["model"]["modelFormat"] = {"version": "1"}
        errors = validate_inference_service_cr(body)
        assert errors, "expected validation errors for modelFormat missing name (required)"

    def test_cr_wrong_typed_min_replicas_fails(self) -> None:
        body = _valid_isvc_body()
        body["spec"]["predictor"]["minReplicas"] = "two"
        errors = validate_inference_service_cr(body)
        assert errors, "expected validation errors for string-typed minReplicas (integer)"

    def test_cr_built_by_inference_client_passes(self) -> None:
        """A CR produced by the real deploy path validates against the pinned schema."""
        from rhoai_mcp.domains.inference.client import InferenceClient
        from rhoai_mcp.domains.inference.crds import InferenceCRDs
        from rhoai_mcp.domains.inference.models import InferenceServiceCreate
        from rhoai_mcp.mock_k8s.mock_client import MockK8sClient

        mock_k8s = MockK8sClient()
        mock_k8s.connect()
        InferenceClient(mock_k8s).deploy_model(
            InferenceServiceCreate(
                name="granite-3b",
                namespace="production-models",
                runtime="vllm-runtime",
                model_format="pytorch",
                storage_uri="s3://models/granite-3b",
                gpu_count=2,
                tensor_parallel=2,
            )
        )
        recorded = mock_k8s.list_resources(
            InferenceCRDs.INFERENCE_SERVICE, namespace="production-models"
        )
        body = dict(recorded[0])
        body["apiVersion"] = InferenceCRDs.INFERENCE_SERVICE.api_version
        body["kind"] = InferenceCRDs.INFERENCE_SERVICE.kind

        assert validate_inference_service_cr(body) == []
