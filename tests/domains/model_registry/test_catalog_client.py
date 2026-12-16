"""Tests for ModelCatalogClient."""

import copy
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rhoai_mcp.config import ModelRegistryAuthMode, RHOAIConfig
from rhoai_mcp.domains.model_registry.catalog_client import (
    ModelCatalogClient,
    _parse_model_container,
    _parse_validated_on,
    _parse_vllm_args,
)
from rhoai_mcp.domains.model_registry.discovery import DiscoveredModelRegistry
from rhoai_mcp.domains.model_registry.errors import (
    ModelNotFoundError,
    ModelRegistryConnectionError,
    ModelRegistryError,
)


@pytest.fixture
def mock_config() -> MagicMock:
    """Create a mock config."""
    config = MagicMock(spec=RHOAIConfig)
    config.model_registry_url = "http://model-catalog.test:8080"
    config.model_registry_timeout = 30
    config.model_registry_auth_mode = ModelRegistryAuthMode.NONE
    config.model_registry_skip_tls_verify = False
    config.model_registry_token = None
    return config


@pytest.fixture
def mock_discovery() -> DiscoveredModelRegistry:
    """Create a mock discovery result."""
    return DiscoveredModelRegistry(
        url="https://model-catalog.example.com",
        namespace="rhoai-model-registries",
        service_name="model-catalog",
        port=443,
        source="crd_route",
        requires_auth=True,
        is_external=True,
        api_type="model_catalog",
    )


@pytest.fixture
def sample_catalog_model() -> dict[str, Any]:
    """Sample catalog model API response."""
    return {
        "name": "granite-3b-code-instruct",
        "description": "IBM Granite 3B Code Instruct Model",
        "provider": "IBM",
        "sourceLabel": "Red Hat AI validated",
        "taskType": "text-generation",
        "tags": ["code", "instruct", "3b"],
        "size": "3B parameters",
        "license": "Apache 2.0",
        "artifacts": [
            {
                "uri": "oci://registry.example.com/models/granite-3b:v1",
                "format": "safetensors",
                "size": "6.5 GB",
            }
        ],
    }


@pytest.fixture
def sample_catalog_source() -> dict[str, Any]:
    """Sample catalog source API response."""
    return {
        "name": "rhoai",
        "label": "Red Hat AI validated",
        "modelCount": 12,
        "description": "Models validated by Red Hat AI team",
    }


class TestModelCatalogClient:
    """Test ModelCatalogClient operations."""

    @pytest.fixture
    def client(
        self, mock_config: MagicMock, mock_discovery: DiscoveredModelRegistry
    ) -> ModelCatalogClient:
        """Create a client with mocked config and discovery."""
        return ModelCatalogClient(mock_config, mock_discovery)

    @pytest.mark.asyncio
    async def test_list_models_empty(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """Test listing models when none exist."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"models": []}
        mock_response.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_http

            models = await client.list_models()

        assert models == []
        mock_http.get.assert_called_once()

    @pytest.mark.asyncio
    async def test_list_models_with_results(
        self,
        client: ModelCatalogClient,
        sample_catalog_model: dict[str, Any],
    ) -> None:
        """Test listing models returns parsed models."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"models": [sample_catalog_model]}
        mock_response.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_http

            models = await client.list_models()

        assert len(models) == 1
        assert models[0].name == "granite-3b-code-instruct"
        assert models[0].provider == "IBM"
        assert models[0].source_label == "Red Hat AI validated"
        assert models[0].task_type == "text-generation"
        assert len(models[0].artifacts) == 1

    @pytest.mark.asyncio
    async def test_list_models_with_source_filter(
        self,
        client: ModelCatalogClient,
        sample_catalog_model: dict[str, Any],
    ) -> None:
        """Test listing models with source label filter."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"models": [sample_catalog_model]}
        mock_response.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_http

            models = await client.list_models(source_label="Red Hat AI validated")

        mock_http.get.assert_called_once()
        call_args = mock_http.get.call_args
        assert call_args[1]["params"]["sourceLabel"] == "Red Hat AI validated"

    @pytest.mark.asyncio
    async def test_list_models_with_items_key(
        self,
        client: ModelCatalogClient,
        sample_catalog_model: dict[str, Any],
    ) -> None:
        """Test listing models handles 'items' key in response."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"items": [sample_catalog_model]}
        mock_response.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_http

            models = await client.list_models()

        assert len(models) == 1

    @pytest.mark.asyncio
    async def test_list_models_paginates_through_all_pages(
        self,
        client: ModelCatalogClient,
        sample_catalog_model: dict[str, Any],
    ) -> None:
        """Test that list_models follows nextPageToken to fetch all pages."""
        model_page2 = {**sample_catalog_model, "name": "llama-3-8b-instruct"}

        response_page1 = MagicMock()
        response_page1.status_code = 200
        response_page1.json.return_value = {
            "items": [sample_catalog_model],
            "nextPageToken": "page2token",
        }
        response_page1.raise_for_status = MagicMock()

        response_page2 = MagicMock()
        response_page2.status_code = 200
        response_page2.json.return_value = {"items": [model_page2]}
        response_page2.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(side_effect=[response_page1, response_page2])
            mock_get_client.return_value = mock_http

            models = await client.list_models()

        assert len(models) == 2
        assert models[0].name == "granite-3b-code-instruct"
        assert models[1].name == "llama-3-8b-instruct"
        assert mock_http.get.call_count == 2

        second_call_params = mock_http.get.call_args_list[1][1]["params"]
        assert second_call_params["nextPageToken"] == "page2token"

    @pytest.mark.asyncio
    async def test_list_models_single_page_no_token(
        self,
        client: ModelCatalogClient,
        sample_catalog_model: dict[str, Any],
    ) -> None:
        """Test that list_models stops after one page when no nextPageToken."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"items": [sample_catalog_model]}
        mock_response.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_http

            models = await client.list_models()

        assert len(models) == 1
        mock_http.get.assert_called_once()

    @pytest.mark.asyncio
    async def test_list_models_preserves_source_label_across_pages(
        self,
        client: ModelCatalogClient,
        sample_catalog_model: dict[str, Any],
    ) -> None:
        """Test that source_label filter is sent on every page request."""
        model_page2 = {**sample_catalog_model, "name": "llama-3-8b-instruct"}

        response_page1 = MagicMock()
        response_page1.status_code = 200
        response_page1.json.return_value = {
            "items": [sample_catalog_model],
            "nextPageToken": "tok2",
        }
        response_page1.raise_for_status = MagicMock()

        response_page2 = MagicMock()
        response_page2.status_code = 200
        response_page2.json.return_value = {"items": [model_page2]}
        response_page2.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(side_effect=[response_page1, response_page2])
            mock_get_client.return_value = mock_http

            models = await client.list_models(source_label="Red Hat AI validated")

        assert len(models) == 2
        for call in mock_http.get.call_args_list:
            assert call[1]["params"]["sourceLabel"] == "Red Hat AI validated"

    @pytest.mark.asyncio
    async def test_list_models_page_size_is_per_page_not_cap(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """Test that page_size controls per-page fetch, not total result cap."""
        def make_model(name: str) -> dict[str, Any]:
            return {"name": name, "description": "test", "provider": "Test"}

        responses = []
        for i, (models_data, token) in enumerate([
            ([make_model("m1"), make_model("m2")], "tok2"),
            ([make_model("m3"), make_model("m4")], "tok3"),
            ([make_model("m5")], None),
        ]):
            resp = MagicMock()
            resp.status_code = 200
            payload: dict[str, Any] = {"items": models_data}
            if token:
                payload["nextPageToken"] = token
            resp.json.return_value = payload
            resp.raise_for_status = MagicMock()
            responses.append(resp)

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(side_effect=responses)
            mock_get_client.return_value = mock_http

            models = await client.list_models(page_size=2)

        assert len(models) == 5
        assert mock_http.get.call_count == 3
        for call in mock_http.get.call_args_list:
            assert call[1]["params"]["pageSize"] == 2

    @pytest.mark.asyncio
    async def test_list_models_handles_empty_next_page_token(
        self,
        client: ModelCatalogClient,
        sample_catalog_model: dict[str, Any],
    ) -> None:
        """Test that an empty string nextPageToken is treated as end of pages."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "items": [sample_catalog_model],
            "nextPageToken": "",
        }
        mock_response.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_http

            models = await client.list_models()

        assert len(models) == 1
        mock_http.get.assert_called_once()

    @pytest.mark.asyncio
    async def test_list_models_raises_on_repeated_page_token(
        self,
        client: ModelCatalogClient,
        sample_catalog_model: dict[str, Any],
    ) -> None:
        """Test that pagination raises when the API returns a repeated nextPageToken."""
        endless_response = MagicMock()
        endless_response.status_code = 200
        endless_response.json.return_value = {
            "items": [sample_catalog_model],
            "nextPageToken": "always-more",
        }
        endless_response.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(
                side_effect=[
                    endless_response,
                    endless_response,
                    AssertionError("pagination did not stop"),
                ]
            )
            mock_get_client.return_value = mock_http

            with pytest.raises(ModelRegistryError, match="repeated nextPageToken"):
                await client.list_models()
            assert mock_http.get.await_count == 2

    @pytest.mark.asyncio
    async def test_get_sources(
        self,
        client: ModelCatalogClient,
        sample_catalog_source: dict[str, Any],
    ) -> None:
        """Test getting catalog sources."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"sources": [sample_catalog_source]}
        mock_response.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_http

            sources = await client.get_sources()

        assert len(sources) == 1
        assert sources[0].name == "rhoai"
        assert sources[0].label == "Red Hat AI validated"
        assert sources[0].model_count == 12

    @pytest.mark.asyncio
    async def test_list_models_parses_camelcase_source_id(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """Test that sourceId (camelCase) is parsed into source_id."""
        model_data = {
            "name": "granite-3b-code-instruct",
            "description": "IBM Granite 3B",
            "provider": "IBM",
            "sourceId": "redhat_ai_validated_models",
            "sourceLabel": "Red Hat AI validated",
            "taskType": "text-generation",
        }
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"models": [model_data]}
        mock_response.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_http

            models = await client.list_models()

        assert len(models) == 1
        assert models[0].source_id == "redhat_ai_validated_models"

    @pytest.mark.asyncio
    async def test_get_model_artifacts(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """Test getting model artifacts."""
        artifacts_response = [
            {
                "uri": "oci://registry/model:v1",
                "format": "safetensors",
                "size": "7.5 GB",
                "quantization": "fp16",
            }
        ]
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"artifacts": artifacts_response}
        mock_response.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_http

            artifacts = await client.get_model_artifacts("rhoai", "granite-3b")

        assert len(artifacts) == 1
        assert artifacts[0].uri == "oci://registry/model:v1"
        assert artifacts[0].format == "safetensors"
        assert artifacts[0].quantization == "fp16"

    @pytest.mark.asyncio
    async def test_get_model_artifacts_not_found(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """Test getting artifacts for a model that doesn't exist."""
        mock_response = MagicMock()
        mock_response.status_code = 404

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_http

            with pytest.raises(ModelNotFoundError):
                await client.get_model_artifacts("unknown", "missing-model")

    @pytest.mark.asyncio
    async def test_probe_availability_success(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """Test probing API availability when successful."""
        mock_response = MagicMock()
        mock_response.status_code = 200

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_http

            result = await client.probe_availability()

        assert result is True

    @pytest.mark.asyncio
    async def test_probe_availability_failure(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """Test probing API availability when it fails."""
        mock_response = MagicMock()
        mock_response.status_code = 404

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_http

            result = await client.probe_availability()

        assert result is False

    @pytest.mark.asyncio
    async def test_probe_availability_exception(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """Test probing API availability when exception occurs."""
        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(side_effect=Exception("Network error"))
            mock_get_client.return_value = mock_http

            result = await client.probe_availability()

        assert result is False

    @pytest.mark.asyncio
    async def test_connection_error(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """Test handling connection errors."""
        import httpx2

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(side_effect=httpx2.ConnectError("Connection refused"))
            mock_get_client.return_value = mock_http

            with pytest.raises(ModelRegistryConnectionError):
                await client.list_models()

    @pytest.mark.asyncio
    async def test_http_error(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """Test handling HTTP errors."""
        import httpx2

        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.raise_for_status.side_effect = httpx2.HTTPStatusError(
            "Internal Server Error",
            request=MagicMock(spec=httpx2.Request),
            response=MagicMock(spec=httpx2.Response),
        )

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_http

            with pytest.raises(ModelRegistryError):
                await client.list_models()

    @pytest.mark.asyncio
    async def test_context_manager(
        self,
        mock_config: MagicMock,
        mock_discovery: DiscoveredModelRegistry,
    ) -> None:
        """Test async context manager."""
        async with ModelCatalogClient(mock_config, mock_discovery) as client:
            assert client is not None

    @pytest.mark.asyncio
    async def test_close(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """Test closing the client."""
        mock_http_client = AsyncMock()
        client._http_client = mock_http_client

        await client.close()

        mock_http_client.aclose.assert_called_once()
        assert client._http_client is None


class TestModelCatalogClientAuth:
    """Test ModelCatalogClient authentication functionality."""

    @pytest.fixture
    def mock_config_no_auth(self) -> MagicMock:
        """Create a mock config with no auth."""
        config = MagicMock()
        config.model_registry_url = "http://model-catalog.test:8080"
        config.model_registry_timeout = 30
        config.model_registry_auth_mode = ModelRegistryAuthMode.NONE
        config.model_registry_skip_tls_verify = False
        return config

    @pytest.fixture
    def mock_discovery_no_auth(self) -> DiscoveredModelRegistry:
        """Create a mock discovery result without auth requirement."""
        return DiscoveredModelRegistry(
            url="http://model-catalog.test:8080",
            namespace="test",
            service_name="model-catalog",
            port=8080,
            source="test",
            requires_auth=False,
            api_type="model_catalog",
        )

    @pytest.fixture
    def mock_discovery_with_auth(self) -> DiscoveredModelRegistry:
        """Create a mock discovery result with auth requirement."""
        return DiscoveredModelRegistry(
            url="https://model-catalog.example.com",
            namespace="test",
            service_name="model-catalog",
            port=443,
            source="test_route",
            requires_auth=True,
            api_type="model_catalog",
        )

    def test_no_auth_returns_empty_headers(
        self,
        mock_config_no_auth: MagicMock,
        mock_discovery_no_auth: DiscoveredModelRegistry,
    ) -> None:
        """When auth is not required, no headers are added."""
        client = ModelCatalogClient(mock_config_no_auth, mock_discovery_no_auth)
        headers = client._get_auth_headers()

        assert headers == {}

    def test_discovery_requires_auth_inside_cluster(
        self,
        mock_config_no_auth: MagicMock,
        mock_discovery_with_auth: DiscoveredModelRegistry,
    ) -> None:
        """When discovery indicates auth required and in-cluster, SA token is used."""
        client = ModelCatalogClient(mock_config_no_auth, mock_discovery_with_auth)

        with patch(
            "rhoai_mcp.domains.model_registry.auth._is_running_in_cluster",
            return_value=True,
        ), patch(
            "rhoai_mcp.domains.model_registry.auth._get_in_cluster_token",
            return_value="sa-token-123",
        ):
            headers = client._get_auth_headers()

        assert headers["Authorization"] == "Bearer sa-token-123"

    def test_discovery_requires_auth_outside_cluster(
        self,
        mock_config_no_auth: MagicMock,
        mock_discovery_with_auth: DiscoveredModelRegistry,
    ) -> None:
        """When discovery indicates auth required outside cluster, gets token from CLI."""
        client = ModelCatalogClient(mock_config_no_auth, mock_discovery_with_auth)

        with patch(
            "rhoai_mcp.domains.model_registry.auth._is_running_in_cluster",
            return_value=False,
        ), patch(
            "rhoai_mcp.domains.model_registry.auth._get_cli_token",
            return_value="cli-token-456",
        ):
            headers = client._get_auth_headers()

        assert headers["Authorization"] == "Bearer cli-token-456"

    def test_discovery_requires_auth_outside_cluster_no_token(
        self,
        mock_config_no_auth: MagicMock,
        mock_discovery_with_auth: DiscoveredModelRegistry,
    ) -> None:
        """When discovery indicates auth required outside cluster but no CLI token, no headers."""
        client = ModelCatalogClient(mock_config_no_auth, mock_discovery_with_auth)

        with patch(
            "rhoai_mcp.domains.model_registry.auth._is_running_in_cluster",
            return_value=False,
        ), patch(
            "rhoai_mcp.domains.model_registry.auth._get_cli_token",
            return_value=None,
        ):
            headers = client._get_auth_headers()

        assert headers == {}

    def test_get_base_url_from_discovery(
        self,
        mock_config_no_auth: MagicMock,
        mock_discovery_with_auth: DiscoveredModelRegistry,
    ) -> None:
        """Client uses URL from discovery result."""
        client = ModelCatalogClient(mock_config_no_auth, mock_discovery_with_auth)

        assert client._get_base_url() == "https://model-catalog.example.com"

    def test_get_base_url_from_config(
        self,
        mock_config_no_auth: MagicMock,
    ) -> None:
        """Client uses URL from config when no discovery result."""
        client = ModelCatalogClient(mock_config_no_auth, None)

        assert client._get_base_url() == "http://model-catalog.test:8080"


# ---------------------------------------------------------------------------
# Payload fixtures modeled on live TMM catalog evidence (Story 1, RHAI-150848)
# ---------------------------------------------------------------------------


@pytest.fixture
def validated_model_payload() -> dict[str, Any]:
    """A validated RedHatAI model payload (gemma-4-26B-A4B-it shape)."""
    return {
        "name": "RedHatAI/gemma-4-26B-A4B-it",
        "provider": "Google",
        "license": "Apache 2.0",
        "source_id": "redhat_ai_validated_models",
        "tasks": ["text-to-text", "text-generation", "tool-calling"],
        "validatedTasks": ["tool-calling"],
        "customProperties": {
            "size": {"metadataType": "MetadataStringValue", "string_value": "26.5B params"},
            "min_vram_gb": {"metadataType": "MetadataDoubleValue", "double_value": 59.4},
            "tensor_type": {"metadataType": "MetadataStringValue", "string_value": "BF16"},
            "validated_on": {
                "metadataType": "MetadataStringValue",
                "string_value": '["RHOAI 3.5", "vLLM 0.24.0"]',
            },
            "variant_group_id": {
                "metadataType": "MetadataStringValue",
                "string_value": "4bd338cf-f541-5c56-bcdf-d911bd211dfe",
            },
            "validated": {"metadataType": "MetadataStringValue", "string_value": ""},
        },
    }


@pytest.fixture
def sparse_model_payload() -> dict[str, Any]:
    """A sparse non-validated model payload (google/gemma-4-26B-A4B shape)."""
    return {
        "name": "google/gemma-4-26B-A4B",
        "provider": "Google",
        "license": "Apache 2.0",
        "source_id": "other_models",
        "tasks": ["image-text-to-text"],
        "validatedTasks": [],
        "customProperties": {
            "model_type": {"metadataType": "MetadataStringValue", "string_value": "generative"},
            "vllm": {"metadataType": "MetadataStringValue", "string_value": ""},
        },
    }


@pytest.fixture
def model_artifact_payload() -> dict[str, Any]:
    """A model-artifact payload carrying the storage URI."""
    return {
        "artifactType": "model-artifact",
        "uri": "oci://registry.redhat.io/rhai/modelcar-gemma:3.0",
        "customProperties": {
            "architecture": {
                "metadataType": "MetadataStringValue",
                "string_value": '["amd64","arm64"]',
            },
            "source": {"metadataType": "MetadataStringValue", "string_value": "registry.redhat.io"},
            "type": {"metadataType": "MetadataStringValue", "string_value": "modelcar"},
        },
    }


@pytest.fixture
def perf_artifact_payload() -> dict[str, Any]:
    """A performance-metrics artifact payload (live TMM shape)."""
    props: dict[str, Any] = {
        "model_id": {"metadataType": "MetadataStringValue", "string_value": "RedHatAI/gemma-4-26B-A4B-it"},
        "hardware_type": {"metadataType": "MetadataStringValue", "string_value": "H100"},
        "hardware_count": {"metadataType": "MetadataIntValue", "int_value": "2"},
        "hardware_configuration": {
            "metadataType": "MetadataStringValue",
            "string_value": "H100 x 2",
        },
        "framework_type": {"metadataType": "MetadataStringValue", "string_value": "vllm"},
        "framework_version": {
            "metadataType": "MetadataStringValue",
            "string_value": "3.5.0-ea.2-1782953356",
        },
        "mean_input_tokens": {"metadataType": "MetadataDoubleValue", "double_value": 524.94},
        "mean_output_tokens": {"metadataType": "MetadataDoubleValue", "double_value": 256},
        "requests_per_second": {"metadataType": "MetadataDoubleValue", "double_value": 7},
        "use_case": {"metadataType": "MetadataStringValue", "string_value": "chat"},
        "deployment_type": {"metadataType": "MetadataStringValue", "string_value": "local"},
        "scenario_id": {
            "metadataType": "MetadataStringValue",
            "string_value": "c31a8cd8-8e85-4f44-9e6e-6f9deddb925f",
        },
        "config_id": {"metadataType": "MetadataStringValue", "string_value": "0969d920e9117913fbbaa92f82efce19"},
        "cold_start_time_to_load_seconds": {
            "metadataType": "MetadataDoubleValue",
            "double_value": 258.9,
        },
        "inference_command": {
            "metadataType": "MetadataStringValue",
            "string_value": (
                "\nvllm serve \\\n  /models \\\n"
                "  --served-model-name RedHatAI/gemma-4-26B-A4B-it \\\n  \\\n"
                "  --trust-remote-code \\\n  --tensor-parallel-size=2 --max-model-len=-1"
            ),
        },
        "model_container": {
            "metadataType": "MetadataStringValue",
            "string_value": (
                '{"image": "registry.redhat.io/rhaii-early-access/vllm-cuda-rhel9:3.5.0-ea.2-1782953356",'
                ' "entrypoint": "vllm serve /models"}'
            ),
        },
    }
    for prefix in ("ttft", "itl", "e2e", "tps"):
        for suffix in ("mean", "p90", "p95", "p99"):
            props[f"{prefix}_{suffix}"] = {
                "metadataType": "MetadataDoubleValue",
                "double_value": 100.0,
            }
    return {
        "artifactType": "metrics-artifact",
        "metricsType": "performance-metrics",
        "customProperties": props,
    }


@pytest.fixture
def security_artifact_payload() -> dict[str, Any]:
    """A security-metrics artifact payload — must NOT parse as perf data."""
    return {
        "artifactType": "metrics-artifact",
        "metricsType": "security-metrics",
        "customProperties": {
            "benchmark": {"metadataType": "MetadataStringValue", "string_value": "jailbreak"},
            "result_metric": {"metadataType": "MetadataStringValue", "string_value": "ASR"},
        },
    }


class TestVllmArgsParsing:
    """Test the _parse_vllm_args helper."""

    def test_extracts_flags_and_drops_verb(self) -> None:
        """Verb and positional model path are dropped; flags kept verbatim."""
        command = (
            "vllm serve /models --served-model-name X --trust-remote-code "
            "--tensor-parallel-size=2 --max-model-len=-1"
        )
        args, max_model_len = _parse_vllm_args(command)

        assert args == [
            "--served-model-name",
            "X",
            "--trust-remote-code",
            "--tensor-parallel-size=2",
            "--max-model-len=-1",
        ]
        assert max_model_len is None  # -1 means "model default"

    def test_max_model_len_space_form(self) -> None:
        """--max-model-len with a space-separated value is extracted."""
        command = (
            "python3 -m vllm.entrypoints.openai.api_server --model X "
            "--max-model-len 32768 --tensor-parallel-size 2"
        )
        args, max_model_len = _parse_vllm_args(command)

        assert max_model_len == 32768
        assert "--max-model-len" in args
        assert "32768" in args

    def test_multiline_with_continuations(self) -> None:
        """Backslash-newline continuations are handled by shlex."""
        command = "vllm serve \\\n  /models \\\n  --trust-remote-code \\\n  --max-model-len 65536"
        args, max_model_len = _parse_vllm_args(command)

        assert args == ["--trust-remote-code", "--max-model-len", "65536"]
        assert max_model_len == 65536

    def test_no_flags(self) -> None:
        """A command with no flags yields empty args."""
        assert _parse_vllm_args("vllm serve /models") == ([], None)

    def test_empty_command(self) -> None:
        """Empty or whitespace-only commands yield empty args."""
        assert _parse_vllm_args("") == ([], None)
        assert _parse_vllm_args("   ") == ([], None)

    def test_unparseable_max_model_len(self) -> None:
        """A non-numeric --max-model-len value yields None, args preserved."""
        args, max_model_len = _parse_vllm_args("vllm serve /models --max-model-len=abc")

        assert args == ["--max-model-len=abc"]
        assert max_model_len is None


class TestModelContainerParsing:
    """Test the _parse_model_container helper."""

    def test_valid_json(self) -> None:
        """Valid model_container JSON yields image and entrypoint."""
        image, entrypoint = _parse_model_container(
            '{"image": "reg/img:1", "entrypoint": "vllm serve /models"}'
        )

        assert image == "reg/img:1"
        assert entrypoint == "vllm serve /models"

    def test_malformed_json(self) -> None:
        """Malformed JSON yields (None, None) without raising."""
        assert _parse_model_container("not json {") == (None, None)

    def test_empty(self) -> None:
        """Empty/None input yields (None, None)."""
        assert _parse_model_container("") == (None, None)
        assert _parse_model_container(None) == (None, None)

    def test_non_dict_json(self) -> None:
        """A JSON list (not object) yields (None, None)."""
        assert _parse_model_container('["image", "entrypoint"]') == (None, None)


class TestValidatedOnParsing:
    """Test the _parse_validated_on helper."""

    def test_json_list(self) -> None:
        """JSON-list string parses into a list of targets."""
        assert _parse_validated_on('["RHOAI 3.5","vLLM 0.24.0"]') == ["RHOAI 3.5", "vLLM 0.24.0"]

    def test_plain_string(self) -> None:
        """A non-JSON string yields a single-element list."""
        assert _parse_validated_on("RHOAI 3.5") == ["RHOAI 3.5"]

    def test_empty(self) -> None:
        """Empty/None input yields None."""
        assert _parse_validated_on("") is None
        assert _parse_validated_on(None) is None


class TestModelCatalogClientDeployment:
    """Test deployment-config and perf-artifact consumption (Story 3, RHAI-150850)."""

    @pytest.fixture
    def client(
        self, mock_config: MagicMock, mock_discovery: DiscoveredModelRegistry
    ) -> ModelCatalogClient:
        """Create a client with mocked config and discovery."""
        return ModelCatalogClient(mock_config, mock_discovery)

    @pytest.mark.asyncio
    async def test_get_model_deployment_config_populated(
        self,
        client: ModelCatalogClient,
        validated_model_payload: dict[str, Any],
        model_artifact_payload: dict[str, Any],
        perf_artifact_payload: dict[str, Any],
    ) -> None:
        """A validated model with perf artifacts yields a full config."""
        model = client._parse_catalog_model(validated_model_payload)
        with patch.object(client, "list_models", AsyncMock(return_value=[model])), patch.object(
            client,
            "_get_raw_model_artifacts",
            AsyncMock(return_value=[model_artifact_payload, perf_artifact_payload]),
        ):
            config = await client.get_model_deployment_config("RedHatAI/gemma-4-26B-A4B-it")

        assert config is not None
        assert config.model_name == "RedHatAI/gemma-4-26B-A4B-it"
        assert config.storage_uri == "oci://registry.redhat.io/rhai/modelcar-gemma:3.0"
        assert config.size == "26.5B params"
        assert config.tensor_type == "BF16"
        assert config.min_vram_gb == 59.4
        assert config.variant_group_id == "4bd338cf-f541-5c56-bcdf-d911bd211dfe"
        assert config.validated_on == ["RHOAI 3.5", "vLLM 0.24.0"]
        assert config.tasks == ["text-to-text", "text-generation", "tool-calling"]
        assert config.validated_tasks == ["tool-calling"]
        assert len(config.perf_artifacts) == 1
        perf = config.perf_artifacts[0]
        assert perf.hardware_type == "H100"
        assert perf.hardware_count == 2
        assert perf.hardware_configuration == "H100 x 2"
        assert perf.framework_type == "vllm"
        assert perf.ttft_p95 == 100.0
        assert perf.itl_p99 == 100.0
        assert perf.requests_per_second == 7.0
        assert config.vllm_args == [
            "--served-model-name",
            "RedHatAI/gemma-4-26B-A4B-it",
            "--trust-remote-code",
            "--tensor-parallel-size=2",
            "--max-model-len=-1",
        ]
        assert config.max_model_len is None  # -1 means model default
        assert config.server_image == (
            "registry.redhat.io/rhaii-early-access/vllm-cuda-rhel9:3.5.0-ea.2-1782953356"
        )

    @pytest.mark.asyncio
    async def test_get_model_deployment_config_hardware_filter(
        self,
        client: ModelCatalogClient,
        validated_model_payload: dict[str, Any],
        model_artifact_payload: dict[str, Any],
        perf_artifact_payload: dict[str, Any],
    ) -> None:
        """The hardware filter selects the matching perf row's args."""
        a100_row = copy.deepcopy(perf_artifact_payload)
        a100_props = a100_row["customProperties"]
        a100_props["hardware_type"] = {
            "metadataType": "MetadataStringValue",
            "string_value": "A100",
        }
        a100_props["inference_command"] = {
            "metadataType": "MetadataStringValue",
            "string_value": "vllm serve /models --max-model-len 65536 --tensor-parallel-size=2",
        }

        model = client._parse_catalog_model(validated_model_payload)
        with patch.object(client, "list_models", AsyncMock(return_value=[model])), patch.object(
            client,
            "_get_raw_model_artifacts",
            AsyncMock(return_value=[model_artifact_payload, perf_artifact_payload, a100_row]),
        ):
            config = await client.get_model_deployment_config(
                "RedHatAI/gemma-4-26B-A4B-it", hardware="A100"
            )

        assert config is not None
        assert len(config.perf_artifacts) == 2
        assert config.max_model_len == 65536  # from the A100 row, not the H100 row
        assert config.vllm_args == ["--max-model-len", "65536", "--tensor-parallel-size=2"]

    @pytest.mark.asyncio
    async def test_get_model_deployment_config_sparse(
        self,
        client: ModelCatalogClient,
        sparse_model_payload: dict[str, Any],
        model_artifact_payload: dict[str, Any],
    ) -> None:
        """A sparse model yields a config with None fields, not a failure."""
        model = client._parse_catalog_model(sparse_model_payload)
        with patch.object(client, "list_models", AsyncMock(return_value=[model])), patch.object(
            client,
            "_get_raw_model_artifacts",
            AsyncMock(return_value=[model_artifact_payload]),
        ):
            config = await client.get_model_deployment_config("google/gemma-4-26B-A4B")

        assert config is not None
        assert config.min_vram_gb is None
        assert config.tensor_type is None
        assert config.validated_on is None
        assert config.vllm_args is None
        assert config.server_image is None
        assert config.storage_uri == "oci://registry.redhat.io/rhai/modelcar-gemma:3.0"
        assert config.tasks == ["image-text-to-text"]
        assert config.perf_artifacts == []

    @pytest.mark.asyncio
    async def test_get_model_deployment_config_not_in_catalog(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """A model absent from the catalog yields None (heuristic fallback path)."""
        with patch.object(client, "list_models", AsyncMock(return_value=[])):
            config = await client.get_model_deployment_config("not/a-model")

        assert config is None

    @pytest.mark.asyncio
    async def test_get_model_perf_artifacts(
        self,
        client: ModelCatalogClient,
        validated_model_payload: dict[str, Any],
        perf_artifact_payload: dict[str, Any],
        security_artifact_payload: dict[str, Any],
    ) -> None:
        """Only performance-metrics artifacts are returned; others are excluded."""
        model = client._parse_catalog_model(validated_model_payload)
        with patch.object(client, "list_models", AsyncMock(return_value=[model])), patch.object(
            client,
            "_get_raw_model_artifacts",
            AsyncMock(return_value=[perf_artifact_payload, security_artifact_payload]),
        ):
            perfs = await client.get_model_perf_artifacts("RedHatAI/gemma-4-26B-A4B-it")

        assert len(perfs) == 1
        assert perfs[0].hardware_type == "H100"
        assert perfs[0].server_image is not None

    @pytest.mark.asyncio
    async def test_get_model_artifacts_paginates(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """Artifacts are fetched across pages via nextPageToken."""
        page1 = MagicMock()
        page1.status_code = 200
        page1.json.return_value = {
            "artifacts": [{"uri": "oci://registry/model-a:v1"}],
            "nextPageToken": "tok1",
        }
        page1.raise_for_status = MagicMock()
        page2 = MagicMock()
        page2.status_code = 200
        page2.json.return_value = {"items": [{"uri": "oci://registry/model-b:v1"}]}
        page2.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(side_effect=[page1, page2])
            mock_get_client.return_value = mock_http

            artifacts = await client.get_model_artifacts("rhoai", "granite-3b")

        assert len(artifacts) == 2
        assert artifacts[0].uri == "oci://registry/model-a:v1"
        assert artifacts[1].uri == "oci://registry/model-b:v1"
        assert mock_http.get.call_count == 2
        second_call = mock_http.get.call_args_list[1]
        assert second_call.kwargs["params"]["nextPageToken"] == "tok1"

    @pytest.mark.asyncio
    async def test_get_model_artifacts_raises_on_repeated_token(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """A repeated nextPageToken on the artifacts endpoint is an error."""
        page = MagicMock()
        page.status_code = 200
        page.json.return_value = {
            "artifacts": [{"uri": "oci://registry/model-a:v1"}],
            "nextPageToken": "tok1",
        }
        page.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=page)
            mock_get_client.return_value = mock_http

            with pytest.raises(ModelRegistryError, match="repeated nextPageToken"):
                await client.get_model_artifacts("rhoai", "granite-3b")

    @pytest.mark.asyncio
    async def test_get_model_artifacts_excludes_metrics_artifacts(
        self,
        client: ModelCatalogClient,
        perf_artifact_payload: dict[str, Any],
    ) -> None:
        """get_model_artifacts (model artifacts API) skips metrics artifacts."""
        model_artifact = {
            "artifactType": "model-artifact",
            "uri": "oci://registry/model-a:v1",
        }
        page = MagicMock()
        page.status_code = 200
        page.json.return_value = {"artifacts": [model_artifact, perf_artifact_payload]}
        page.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=page)
            mock_get_client.return_value = mock_http

            artifacts = await client.get_model_artifacts("rhoai", "granite-3b")

        assert len(artifacts) == 1
        assert artifacts[0].uri == "oci://registry/model-a:v1"

    @pytest.mark.asyncio
    async def test_get_model_artifacts_without_artifact_type_backward_compat(
        self,
        client: ModelCatalogClient,
    ) -> None:
        """Artifacts without artifactType still parse as model artifacts."""
        legacy_artifact = {"uri": "oci://registry/legacy:v1", "format": "safetensors"}
        page = MagicMock()
        page.status_code = 200
        page.json.return_value = {"artifacts": [legacy_artifact]}
        page.raise_for_status = MagicMock()

        with patch.object(client, "_get_client") as mock_get_client:
            mock_http = AsyncMock()
            mock_http.get = AsyncMock(return_value=page)
            mock_get_client.return_value = mock_http

            artifacts = await client.get_model_artifacts("rhoai", "granite-3b")

        assert len(artifacts) == 1
        assert artifacts[0].uri == "oci://registry/legacy:v1"

    def test_parse_catalog_model_retains_deployment_fields(
        self,
        client: ModelCatalogClient,
        validated_model_payload: dict[str, Any],
    ) -> None:
        """_parse_catalog_model keeps raw customProperties, tasks, validatedTasks."""
        model = client._parse_catalog_model(validated_model_payload)

        assert model.name == "RedHatAI/gemma-4-26B-A4B-it"
        assert model.source_id == "redhat_ai_validated_models"
        assert model.tasks == ["text-to-text", "text-generation", "tool-calling"]
        assert model.validated_tasks == ["tool-calling"]
        assert "min_vram_gb" in model.custom_properties
        assert model.custom_properties["min_vram_gb"]["double_value"] == 59.4
