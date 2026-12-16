"""Tests for InferenceClient pod diagnostic methods."""

from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest

from rhoai_mcp.domains.inference.client import InferenceClient


class _FakeResourceField:
    """Simulates a K8s dynamic client ResourceField (not a dict)."""

    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __str__(self) -> str:
        return str(self.__dict__)


class TestParseServingRuntimeFormats:
    """Test that _parse_serving_runtime extracts format names from various object types."""

    @pytest.fixture
    def client(self) -> InferenceClient:
        return InferenceClient(MagicMock())

    def test_extracts_names_from_dict_formats(self, client: InferenceClient) -> None:
        """Standard dict format entries are handled."""
        rt = MagicMock()
        rt.metadata.name = "vllm-runtime"
        rt.metadata.annotations = {}
        rt.spec = {
            "supportedModelFormats": [
                {"name": "pytorch", "version": "2", "autoSelect": True},
                {"name": "onnx", "version": "1"},
            ]
        }

        result = client._parse_serving_runtime(rt)

        assert result["supported_formats"] == ["pytorch", "onnx"]

    def test_extracts_names_from_resource_field_objects(
        self, client: InferenceClient
    ) -> None:
        """K8s dynamic client ResourceField objects (non-dict) are handled."""
        rt = MagicMock()
        rt.metadata.name = "vllm-runtime"
        rt.metadata.annotations = {}
        rt.spec = {
            "supportedModelFormats": [
                _FakeResourceField(name="pytorch", version="2", autoSelect=True),
                _FakeResourceField(name="vLLM", autoSelect=True),
            ]
        }

        result = client._parse_serving_runtime(rt)

        assert result["supported_formats"] == ["pytorch", "vLLM"]

    def test_handles_plain_string_formats(self, client: InferenceClient) -> None:
        """Plain string entries are passed through."""
        rt = MagicMock()
        rt.metadata.name = "simple-runtime"
        rt.metadata.annotations = {}
        rt.spec = {"supportedModelFormats": ["pytorch", "onnx"]}

        result = client._parse_serving_runtime(rt)

        assert result["supported_formats"] == ["pytorch", "onnx"]


class TestInferenceClientDiagnostics:
    """Test InferenceClient pod/events/logs operations."""

    @pytest.fixture
    def mock_k8s(self) -> MagicMock:
        """Create a mock K8sClient."""
        mock = MagicMock()
        mock.core_v1 = MagicMock()
        return mock

    @pytest.fixture
    def client(self, mock_k8s: MagicMock) -> InferenceClient:
        """Create an InferenceClient with mocked K8sClient."""
        return InferenceClient(mock_k8s)

    def test_get_inference_service_logs(
        self, client: InferenceClient, mock_k8s: MagicMock
    ) -> None:
        """Test getting logs from an InferenceService pod."""
        mock_k8s.core_v1.read_namespaced_pod_log.return_value = "Model loaded successfully"

        mock_pod = MagicMock()
        mock_pod.metadata.name = "my-model-predictor-00001-abc"
        mock_pod.status.phase = "Running"
        mock_result = MagicMock()
        mock_result.items = [mock_pod]
        mock_k8s.core_v1.list_namespaced_pod.return_value = mock_result

        logs = client.get_inference_service_logs("test-ns", "my-model", tail_lines=50)

        assert logs == "Model loaded successfully"
        mock_k8s.core_v1.list_namespaced_pod.assert_called_once_with(
            namespace="test-ns",
            label_selector="serving.kserve.io/inferenceservice=my-model",
        )
        mock_k8s.core_v1.read_namespaced_pod_log.assert_called_once_with(
            name="my-model-predictor-00001-abc",
            namespace="test-ns",
            tail_lines=50,
            previous=False,
        )

    def test_get_inference_service_logs_with_container(
        self, client: InferenceClient, mock_k8s: MagicMock
    ) -> None:
        """Test getting logs with a specific container name."""
        mock_k8s.core_v1.read_namespaced_pod_log.return_value = "container logs"

        mock_pod = MagicMock()
        mock_pod.metadata.name = "my-model-pod-0"
        mock_result = MagicMock()
        mock_result.items = [mock_pod]
        mock_k8s.core_v1.list_namespaced_pod.return_value = mock_result

        logs = client.get_inference_service_logs(
            "test-ns", "my-model", container="kserve-container"
        )

        assert logs == "container logs"
        mock_k8s.core_v1.read_namespaced_pod_log.assert_called_once_with(
            name="my-model-pod-0",
            namespace="test-ns",
            tail_lines=100,
            previous=False,
            container="kserve-container",
        )

    def test_get_inference_service_logs_no_pods(
        self, client: InferenceClient, mock_k8s: MagicMock
    ) -> None:
        """Test getting logs when no pods exist."""
        mock_result = MagicMock()
        mock_result.items = []
        mock_k8s.core_v1.list_namespaced_pod.return_value = mock_result

        logs = client.get_inference_service_logs("test-ns", "my-model")

        assert "No pods found" in logs

    def test_get_inference_service_logs_error(
        self, client: InferenceClient, mock_k8s: MagicMock
    ) -> None:
        """Test getting logs when read fails."""
        mock_pod = MagicMock()
        mock_pod.metadata.name = "my-model-pod-0"
        mock_result = MagicMock()
        mock_result.items = [mock_pod]
        mock_k8s.core_v1.list_namespaced_pod.return_value = mock_result
        mock_k8s.core_v1.read_namespaced_pod_log.side_effect = Exception("forbidden")

        logs = client.get_inference_service_logs("test-ns", "my-model")

        assert "Error getting logs" in logs

    def test_get_inference_service_events(
        self, client: InferenceClient, mock_k8s: MagicMock
    ) -> None:
        """Test getting events for an InferenceService and its pods."""
        # InferenceService-level event
        isvc_event = MagicMock()
        isvc_event.type = "Normal"
        isvc_event.reason = "Created"
        isvc_event.message = "InferenceService created"
        isvc_event.last_timestamp = datetime.now(timezone.utc)
        isvc_event.count = 1

        isvc_events_result = MagicMock()
        isvc_events_result.items = [isvc_event]

        # Pod-level event
        pod_event = MagicMock()
        pod_event.type = "Warning"
        pod_event.reason = "FailedScheduling"
        pod_event.message = "Insufficient nvidia.com/gpu"
        pod_event.last_timestamp = datetime.now(timezone.utc)
        pod_event.count = 3

        pod_events_result = MagicMock()
        pod_events_result.items = [pod_event]

        # Pod
        mock_pod = MagicMock()
        mock_pod.metadata.name = "my-model-predictor-abc"
        pods_result = MagicMock()
        pods_result.items = [mock_pod]

        mock_k8s.core_v1.list_namespaced_event.side_effect = [
            isvc_events_result,
            pod_events_result,
        ]
        mock_k8s.core_v1.list_namespaced_pod.return_value = pods_result

        events = client.get_inference_service_events("test-ns", "my-model")

        assert len(events) == 2
        assert events[0]["type"] == "Normal"
        assert events[0]["reason"] == "Created"
        assert events[1]["type"] == "Warning"
        assert events[1]["reason"] == "FailedScheduling"

    def test_get_inference_service_events_no_pods(
        self, client: InferenceClient, mock_k8s: MagicMock
    ) -> None:
        """Test getting events when there are no pods."""
        isvc_event = MagicMock()
        isvc_event.type = "Normal"
        isvc_event.reason = "Created"
        isvc_event.message = "Created"
        isvc_event.last_timestamp = None
        isvc_event.count = 1

        isvc_events_result = MagicMock()
        isvc_events_result.items = [isvc_event]

        pods_result = MagicMock()
        pods_result.items = []

        mock_k8s.core_v1.list_namespaced_event.return_value = isvc_events_result
        mock_k8s.core_v1.list_namespaced_pod.return_value = pods_result

        events = client.get_inference_service_events("test-ns", "my-model")

        assert len(events) == 1
        assert events[0]["timestamp"] is None

    def test_get_inference_service_pods(
        self, client: InferenceClient, mock_k8s: MagicMock
    ) -> None:
        """Test listing pods for an InferenceService."""
        mock_pod = MagicMock()
        mock_pod.metadata.name = "my-model-predictor-00001-abc"
        mock_pod.status.phase = "Running"
        mock_pod.spec.node_name = "worker-0"
        ready_condition = MagicMock()
        ready_condition.type = "Ready"
        ready_condition.status = "True"
        mock_pod.status.conditions = [ready_condition]

        mock_result = MagicMock()
        mock_result.items = [mock_pod]
        mock_k8s.core_v1.list_namespaced_pod.return_value = mock_result

        pods = client.get_inference_service_pods("test-ns", "my-model")

        assert len(pods) == 1
        assert pods[0]["name"] == "my-model-predictor-00001-abc"
        assert pods[0]["phase"] == "Running"
        assert pods[0]["node"] == "worker-0"
        assert pods[0]["ready"] is True

    def test_get_inference_service_pods_not_ready(
        self, client: InferenceClient, mock_k8s: MagicMock
    ) -> None:
        """Test listing pods where pod is not ready."""
        mock_pod = MagicMock()
        mock_pod.metadata.name = "my-model-pod-0"
        mock_pod.status.phase = "Pending"
        mock_pod.spec.node_name = None
        mock_pod.status.conditions = None

        mock_result = MagicMock()
        mock_result.items = [mock_pod]
        mock_k8s.core_v1.list_namespaced_pod.return_value = mock_result

        pods = client.get_inference_service_pods("test-ns", "my-model")

        assert len(pods) == 1
        assert pods[0]["ready"] is False

    def test_is_pod_ready_true(
        self, client: InferenceClient, mock_k8s: MagicMock
    ) -> None:
        """Test _is_pod_ready returns True for ready pods."""
        mock_pod = MagicMock()
        ready_condition = MagicMock()
        ready_condition.type = "Ready"
        ready_condition.status = "True"
        mock_pod.status.conditions = [ready_condition]

        assert client._is_pod_ready(mock_pod) is True

    def test_is_pod_ready_false(
        self, client: InferenceClient, mock_k8s: MagicMock
    ) -> None:
        """Test _is_pod_ready returns False for non-ready pods."""
        mock_pod = MagicMock()
        ready_condition = MagicMock()
        ready_condition.type = "Ready"
        ready_condition.status = "False"
        mock_pod.status.conditions = [ready_condition]

        assert client._is_pod_ready(mock_pod) is False

    def test_is_pod_ready_no_conditions(
        self, client: InferenceClient, mock_k8s: MagicMock
    ) -> None:
        """Test _is_pod_ready returns False when no conditions."""
        mock_pod = MagicMock()
        mock_pod.status.conditions = None

        assert client._is_pod_ready(mock_pod) is False


class TestMergeVllmArgs:
    """Test the _merge_vllm_args helper (Story 4, RHAI-150851)."""

    def _merge(
        self,
        catalog_args: list[str] | None,
        extra_args: list[str] | None,
        tensor_parallel: int,
    ) -> list[str]:
        from rhoai_mcp.domains.inference.client import _merge_vllm_args

        return _merge_vllm_args(catalog_args, extra_args, tensor_parallel)

    def test_empty_yields_empty(self) -> None:
        """No catalog args, no user args, tp=1 → no args at all."""
        assert self._merge(None, None, 1) == []
        assert self._merge([], [], 1) == []

    def test_catalog_args_pass_through_at_tp1(self) -> None:
        """Catalog args surface verbatim when tp=1 (minus any tp flag)."""
        args = self._merge(["--trust-remote-code", "--served-model-name", "m"], None, 1)

        assert args == ["--trust-remote-code", "--served-model-name", "m"]

    def test_catalog_tp_flag_normalized_to_tensor_parallel(self) -> None:
        """A catalog --tensor-parallel-size=X is replaced by the planner tp."""
        args = self._merge(
            ["--trust-remote-code", "--tensor-parallel-size=2", "--max-model-len=-1"],
            None,
            4,
        )

        assert args == [
            "--trust-remote-code",
            "--max-model-len=-1",
            "--tensor-parallel-size",
            "4",
        ]

    def test_tp_space_form_stripped(self) -> None:
        """--tensor-parallel-size 2 (space form) is stripped too."""
        args = self._merge(["--tensor-parallel-size", "2", "--trust-remote-code"], None, 1)

        assert args == ["--trust-remote-code"]

    def test_extra_args_override_only_matching_flags(self) -> None:
        """User args override only the flags they provide; others persist."""
        args = self._merge(
            ["--trust-remote-code", "--max-model-len=-1"],
            ["--dtype", "bfloat16"],
            1,
        )

        assert args == ["--trust-remote-code", "--max-model-len=-1", "--dtype", "bfloat16"]

    def test_extra_args_override_catalog_flag(self) -> None:
        """A user flag replaces the same catalog flag (both forms)."""
        args = self._merge(
            ["--max-model-len=-1", "--trust-remote-code"],
            ["--max-model-len", "32768"],
            1,
        )

        assert args == ["--trust-remote-code", "--max-model-len", "32768"]

    def test_extra_args_tp_still_normalized(self) -> None:
        """Planner tp applies even over user args (tp > 1 wins)."""
        args = self._merge(
            ["--trust-remote-code"],
            ["--tensor-parallel-size=8"],
            2,
        )

        assert args == ["--trust-remote-code", "--tensor-parallel-size", "2"]


class TestBuildInferenceServiceCrArgs:
    """Test the CR builder's arg handling (Story 4, RHAI-150851)."""

    def _build(self, **kwargs: Any) -> dict[str, Any]:
        from rhoai_mcp.domains.inference.models import InferenceServiceCreate

        defaults: dict[str, Any] = {
            "name": "test-model",
            "namespace": "test-ns",
            "runtime": "vllm-runtime",
            "model_format": "pytorch",
            "storage_uri": "oci://registry/model:v1",
        }
        client = InferenceClient(MagicMock())
        request = InferenceServiceCreate(**{**defaults, **kwargs})
        return client._build_inference_service_cr(request)

    def test_legacy_tp_only(self) -> None:
        """No catalog args, tp=2 → today's behavior: tp flag only."""
        cr = self._build(tensor_parallel=2)

        assert cr["spec"]["predictor"]["model"]["args"] == ["--tensor-parallel-size", "2"]

    def test_legacy_no_args_at_tp1(self) -> None:
        """No catalog args, tp=1 → no args key at all (regression guard)."""
        cr = self._build(tensor_parallel=1)

        assert "args" not in cr["spec"]["predictor"]["model"]

    def test_catalog_args_surface_at_tp1(self) -> None:
        """Catalog args appear even when tp=1."""
        cr = self._build(
            tensor_parallel=1,
            catalog_args=["--trust-remote-code", "--served-model-name", "m"],
        )

        assert cr["spec"]["predictor"]["model"]["args"] == [
            "--trust-remote-code",
            "--served-model-name",
            "m",
        ]

    def test_catalog_args_tp_appended(self) -> None:
        """Catalog args + tp>1 → merged with the planner tp."""
        cr = self._build(
            tensor_parallel=2,
            catalog_args=["--trust-remote-code", "--tensor-parallel-size=2"],
        )

        assert cr["spec"]["predictor"]["model"]["args"] == [
            "--trust-remote-code",
            "--tensor-parallel-size",
            "2",
        ]

    def test_extra_args_override_matching_catalog_flags(self) -> None:
        """User args override matching flags in the built CR; others persist."""
        cr = self._build(
            tensor_parallel=1,
            catalog_args=["--trust-remote-code"],
            extra_args=["--dtype", "bfloat16"],
        )

        assert cr["spec"]["predictor"]["model"]["args"] == [
            "--trust-remote-code",
            "--dtype",
            "bfloat16",
        ]
