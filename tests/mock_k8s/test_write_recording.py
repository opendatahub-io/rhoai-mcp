"""Mock-cluster write-recording validation (RHAI-152090, T6 of RHAI-150296).

The Evaluation-Card strategy grades the Deployment card on *consistent KServe
resource creation* against the mock cluster — not on resource status. These
tests prove the mock records created resources with enough fidelity to grade:

- created InferenceServices/ServingRuntimes are retrievable with intact specs
- the created spec round-trips (runtime, model format, storage, GPU request)
- delete is a no-op in the mock (documented semantics: created resources stay
  recorded, so a grader that only looks at creates is not confused by deletes)
"""

from __future__ import annotations

import pytest

from rhoai_mcp.domains.inference.client import InferenceClient
from rhoai_mcp.domains.inference.models import InferenceServiceCreate
from rhoai_mcp.mock_k8s.cluster_state import MockMetadata, MockResource
from rhoai_mcp.mock_k8s.mock_client import MockK8sClient


@pytest.fixture
def mock_k8s() -> MockK8sClient:
    client = MockK8sClient()
    client.connect()
    return client


def _deploy_request(**overrides: object) -> InferenceServiceCreate:
    base: dict[str, object] = {
        "name": "granite-3b",
        "namespace": "production-models",
        "display_name": "Granite 3B",
        "runtime": "vllm-runtime",
        "model_format": "pytorch",
        "storage_uri": "s3://models/granite-3b",
        "min_replicas": 1,
        "max_replicas": 2,
        "cpu_request": "4",
        "cpu_limit": "8",
        "memory_request": "40Gi",
        "memory_limit": "80Gi",
        "gpu_count": 2,
        "tensor_parallel": 2,
    }
    base.update(overrides)
    return InferenceServiceCreate(**base)  # type: ignore[arg-type]


class TestInferenceServiceWriteRecording:
    def test_created_inference_service_is_retrievable(self, mock_k8s: MockK8sClient) -> None:
        """deploy_model records the InferenceService; get finds it."""
        client = InferenceClient(mock_k8s)
        client.deploy_model(_deploy_request())

        isvc = client.get_inference_service("granite-3b", "production-models")

        assert isvc.metadata.name == "granite-3b"
        assert isvc.metadata.namespace == "production-models"
        assert isvc.runtime == "vllm-runtime"
        assert isvc.model_format == "pytorch"
        assert isvc.storage_uri == "s3://models/granite-3b"

    def test_created_spec_roundtrips_resources(self, mock_k8s: MockK8sClient) -> None:
        """GPU and replica configuration survive create -> get."""
        client = InferenceClient(mock_k8s)
        client.deploy_model(_deploy_request())

        isvc = client.get_inference_service("granite-3b", "production-models")

        assert isvc.resources is not None
        assert isvc.resources.gpu_request == 2
        assert isvc.resources.gpu_limit == 2

    def test_created_body_recorded_in_state_with_intact_spec(self, mock_k8s: MockK8sClient) -> None:
        """The raw created body lands in mock state with an intact spec.

        This is what a transcript-side grader cannot see directly (the harness
        runs the server in another process) — but the execute_deployment result
        enrichment and any future state-inspection tooling build on it.
        """
        client = InferenceClient(mock_k8s)
        client.deploy_model(_deploy_request())

        from rhoai_mcp.domains.inference.crds import InferenceCRDs

        recorded = mock_k8s.list_resources(
            InferenceCRDs.INFERENCE_SERVICE, namespace="production-models"
        )
        matches = [r for r in recorded if r["metadata"]["name"] == "granite-3b"]
        assert matches, "created InferenceService not recorded in mock state"
        spec = matches[0]["spec"]
        assert spec["predictor"]["model"]["runtime"] == "vllm-runtime"
        assert spec["predictor"]["model"]["modelFormat"]["name"] == "pytorch"
        assert spec["predictor"]["model"]["storageUri"] == "s3://models/granite-3b"

    def test_delete_is_noop_in_mock(self, mock_k8s: MockK8sClient) -> None:
        """Documented mock semantics: delete does not remove recorded resources.

        The eval configuration runs with delete tools off, so this cannot
        distort grading in practice; the test pins the behavior so a change
        to it is a conscious decision rather than a silent drift.
        """
        client = InferenceClient(mock_k8s)
        client.deploy_model(_deploy_request())

        client.delete_inference_service("granite-3b", "production-models")

        isvc = client.get_inference_service("granite-3b", "production-models")
        assert isvc.metadata.name == "granite-3b"


class TestServingRuntimeWriteRecording:
    def test_instantiated_runtime_is_recorded_and_listable(self, mock_k8s: MockK8sClient) -> None:
        """Template instantiation records the ServingRuntime in the target namespace."""
        # Seed a Template whose objects contain a ServingRuntime body.
        from rhoai_mcp.domains.inference.crds import InferenceCRDs
        from rhoai_mcp.mock_k8s.mock_client import _crd_key

        mock_k8s._state.resources.setdefault(_crd_key(InferenceCRDs.TEMPLATE), []).append(
            MockResource(
                metadata=MockMetadata(
                    name="vllm-template",
                    namespace="redhat-ods-applications",
                    uid="mock-uid-template",
                    labels={},
                    annotations={},
                ),
                spec={},
                status={},
                kind=InferenceCRDs.TEMPLATE.kind,
                api_version=InferenceCRDs.TEMPLATE.api_version,
                extra={
                    "objects": [
                        {
                            "apiVersion": InferenceCRDs.SERVING_RUNTIME.api_version,
                            "kind": "ServingRuntime",
                            "metadata": {"name": "vllm-runtime"},
                            "spec": {"supportedModelFormats": [{"name": "pytorch"}]},
                        }
                    ]
                },
            )
        )

        client = InferenceClient(mock_k8s)
        result = client.instantiate_serving_runtime_template("vllm-template", "production-models")

        assert result["created"] is True
        runtimes = client.list_serving_runtimes("production-models", include_templates=False)
        names = [r["name"] for r in runtimes]
        assert "vllm-runtime" in names
