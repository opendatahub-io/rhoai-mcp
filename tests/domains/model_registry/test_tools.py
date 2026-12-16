"""Tests for Model Registry MCP tools."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import rhoai_mcp.domains.model_registry.tools as tools_module
from rhoai_mcp.domains.model_registry.catalog_models import (
    CatalogBenchmarkContent,
    CatalogDeploymentConfig,
    CatalogModel,
    CatalogPerfArtifact,
)
from rhoai_mcp.domains.model_registry.models import (
    CustomProperties,
    ModelArtifact,
    ModelVersion,
    RegisteredModel,
)


class TestListRegisteredModels:
    """Test list_registered_models tool."""

    @pytest.fixture
    def mock_server(self) -> MagicMock:
        """Create a mock server."""
        server = MagicMock()
        server.config.model_registry_enabled = True
        server.config.model_registry_url = "http://registry:8080"
        server.config.model_registry_timeout = 30
        server.config.default_list_limit = None
        server.config.max_list_limit = 100
        return server

    async def test_list_models_disabled(self, mock_server: MagicMock) -> None:
        """Test listing when registry is disabled."""
        mock_server.config.model_registry_enabled = False

        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        result = await registered_tools["list_registered_models"]()
        assert "error" in result
        assert "disabled" in result["error"]

    async def test_list_models_success(self, mock_server: MagicMock) -> None:
        """Test successful model listing."""
        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        models = [
            RegisteredModel(id="model-1", name="model-one", state="LIVE"),
            RegisteredModel(id="model-2", name="model-two", state="LIVE"),
        ]

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelRegistryClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.list_registered_models = AsyncMock(return_value=models)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["list_registered_models"]()

        assert "items" in result
        assert result["total"] == 2
        assert len(result["items"]) == 2

    async def test_list_models_with_pagination(self, mock_server: MagicMock) -> None:
        """Test model listing with pagination."""
        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        models = [
            RegisteredModel(id=f"model-{i}", name=f"model-{i}", state="LIVE") for i in range(10)
        ]

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelRegistryClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.list_registered_models = AsyncMock(return_value=models)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["list_registered_models"](limit=5, offset=2)

        assert result["total"] == 10
        assert len(result["items"]) == 5
        assert result["offset"] == 2


class TestGetRegisteredModel:
    """Test get_registered_model tool."""

    @pytest.fixture
    def mock_server(self) -> MagicMock:
        """Create a mock server."""
        server = MagicMock()
        server.config.model_registry_enabled = True
        server.config.model_registry_url = "http://registry:8080"
        server.config.model_registry_timeout = 30
        return server

    async def test_get_model_success(self, mock_server: MagicMock) -> None:
        """Test getting a model successfully."""
        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        model = RegisteredModel(
            id="model-123",
            name="llama-2-7b",
            description="Fine-tuned model",
            owner="data-team",
            state="LIVE",
        )

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelRegistryClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.get_registered_model = AsyncMock(return_value=model)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_registered_model"]("model-123")

        assert result["id"] == "model-123"
        assert result["name"] == "llama-2-7b"
        assert result["owner"] == "data-team"

    async def test_get_model_with_versions(self, mock_server: MagicMock) -> None:
        """Test getting a model with versions."""
        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        model = RegisteredModel(id="model-123", name="test-model", state="LIVE")
        versions = [
            ModelVersion(id="v1", name="1.0", registered_model_id="model-123"),
            ModelVersion(id="v2", name="2.0", registered_model_id="model-123"),
        ]

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelRegistryClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.get_registered_model = AsyncMock(return_value=model)
            mock_client.get_model_versions = AsyncMock(return_value=versions)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_registered_model"](
                "model-123", include_versions=True
            )

        assert "versions" in result
        assert len(result["versions"]) == 2

    async def test_get_model_not_found(self, mock_server: MagicMock) -> None:
        """Test getting a model that doesn't exist."""
        from rhoai_mcp.domains.model_registry.errors import ModelNotFoundError
        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelRegistryClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.get_registered_model = AsyncMock(
                side_effect=ModelNotFoundError("Not found")
            )
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_registered_model"]("nonexistent")

        assert "error" in result
        assert "not found" in result["error"].lower()


class TestGetModelArtifacts:
    """Test get_model_artifacts tool."""

    @pytest.fixture
    def mock_server(self) -> MagicMock:
        """Create a mock server."""
        server = MagicMock()
        server.config.model_registry_enabled = True
        server.config.model_registry_url = "http://registry:8080"
        server.config.model_registry_timeout = 30
        return server

    async def test_get_artifacts_success(self, mock_server: MagicMock) -> None:
        """Test getting artifacts successfully."""
        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        artifacts = [
            ModelArtifact(
                id="artifact-1",
                name="weights",
                uri="s3://bucket/model/weights.bin",
                model_format_name="pytorch",
            ),
        ]

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelRegistryClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.get_model_artifacts = AsyncMock(return_value=artifacts)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_model_artifacts"]("version-123")

        assert result["version_id"] == "version-123"
        assert result["count"] == 1
        assert len(result["artifacts"]) == 1
        assert result["artifacts"][0]["uri"] == "s3://bucket/model/weights.bin"


class TestGetModelBenchmarks:
    """Test get_model_benchmarks tool."""

    @pytest.fixture
    def mock_server(self) -> MagicMock:
        """Create a mock server."""
        server = MagicMock()
        server.config.model_registry_enabled = True
        server.config.model_registry_url = "http://registry:8080"
        server.config.model_registry_timeout = 30
        return server

    async def test_get_benchmarks_disabled(self, mock_server: MagicMock) -> None:
        """Test getting benchmarks when registry is disabled."""
        mock_server.config.model_registry_enabled = False

        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        result = await registered_tools["get_model_benchmarks"]("llama-2-7b")
        assert "error" in result
        assert "disabled" in result["error"]

    async def test_get_benchmarks_success(self, mock_server: MagicMock) -> None:
        """Test getting benchmarks successfully."""
        from rhoai_mcp.domains.model_registry.models import BenchmarkData
        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        benchmark = BenchmarkData(
            model_name="llama-2-7b",
            model_version="v1.0",
            gpu_type="A100",
            p50_latency_ms=45.0,
            tokens_per_second=1500.0,
        )

        with (
            patch(
                "rhoai_mcp.domains.model_registry.tools.ModelRegistryClient"
            ) as mock_client_class,
            patch(
                "rhoai_mcp.domains.model_registry.tools.BenchmarkExtractor"
            ) as mock_extractor_class,
        ):
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            mock_extractor = AsyncMock()
            mock_extractor.get_benchmark_for_model = AsyncMock(return_value=benchmark)
            mock_extractor_class.return_value = mock_extractor

            result = await registered_tools["get_model_benchmarks"]("llama-2-7b")

        assert result["model_name"] == "llama-2-7b"
        assert result["gpu_type"] == "A100"
        assert result["p50_latency_ms"] == 45.0

    async def test_get_benchmarks_not_found(self, mock_server: MagicMock) -> None:
        """Test getting benchmarks when no data found."""
        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        with (
            patch(
                "rhoai_mcp.domains.model_registry.tools.ModelRegistryClient"
            ) as mock_client_class,
            patch(
                "rhoai_mcp.domains.model_registry.tools.BenchmarkExtractor"
            ) as mock_extractor_class,
        ):
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            mock_extractor = AsyncMock()
            mock_extractor.get_benchmark_for_model = AsyncMock(return_value=None)
            mock_extractor_class.return_value = mock_extractor

            result = await registered_tools["get_model_benchmarks"]("nonexistent")

        assert "error" in result
        assert "No benchmark data found" in result["error"]


class TestGetValidationMetrics:
    """Test get_validation_metrics tool."""

    @pytest.fixture
    def mock_server(self) -> MagicMock:
        """Create a mock server."""
        server = MagicMock()
        server.config.model_registry_enabled = True
        server.config.model_registry_url = "http://registry:8080"
        server.config.model_registry_timeout = 30
        return server

    async def test_get_validation_metrics_disabled(self, mock_server: MagicMock) -> None:
        """Test getting validation metrics when registry is disabled."""
        mock_server.config.model_registry_enabled = False

        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        result = await registered_tools["get_validation_metrics"]("llama-2-7b", "v1.0")
        assert "error" in result
        assert "disabled" in result["error"]

    async def test_get_validation_metrics_model_not_found(self, mock_server: MagicMock) -> None:
        """Test getting validation metrics when model not found."""
        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelRegistryClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.get_registered_model_by_name = AsyncMock(return_value=None)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_validation_metrics"]("nonexistent", "v1.0")

        assert "error" in result
        assert "Model not found" in result["error"]

    async def test_get_validation_metrics_version_not_found(self, mock_server: MagicMock) -> None:
        """Test getting validation metrics when version not found."""
        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        model = RegisteredModel(id="model-1", name="llama-2-7b", state="LIVE")
        version = ModelVersion(id="v1", name="v1.0", registered_model_id="model-1")

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelRegistryClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.get_registered_model_by_name = AsyncMock(return_value=model)
            mock_client.get_model_versions = AsyncMock(return_value=[version])
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_validation_metrics"]("llama-2-7b", "v2.0")

        assert "error" in result
        assert "Version not found" in result["error"]

    async def test_get_validation_metrics_success(self, mock_server: MagicMock) -> None:
        """Test getting validation metrics successfully."""
        from rhoai_mcp.domains.model_registry.models import ValidationMetrics
        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        model = RegisteredModel(id="model-1", name="llama-2-7b", state="LIVE")
        version = ModelVersion(
            id="v1",
            name="v1.0",
            registered_model_id="model-1",
            custom_properties=CustomProperties(
                properties={"p50_latency_ms": "45.0", "gpu_type": "A100"}
            ),
        )

        metrics = ValidationMetrics(
            model_name="llama-2-7b",
            model_version="v1.0",
            p50_latency_ms=45.0,
            gpu_type="A100",
        )

        with (
            patch(
                "rhoai_mcp.domains.model_registry.tools.ModelRegistryClient"
            ) as mock_client_class,
            patch(
                "rhoai_mcp.domains.model_registry.tools.BenchmarkExtractor"
            ) as mock_extractor_class,
        ):
            mock_client = AsyncMock()
            mock_client.get_registered_model_by_name = AsyncMock(return_value=model)
            mock_client.get_model_versions = AsyncMock(return_value=[version])
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            mock_extractor = MagicMock()
            mock_extractor.extract_validation_metrics.return_value = metrics
            mock_extractor_class.return_value = mock_extractor

            result = await registered_tools["get_validation_metrics"]("llama-2-7b", "v1.0")

        assert result["model_name"] == "llama-2-7b"
        assert result["model_version"] == "v1.0"


class TestFindBenchmarksByGpu:
    """Test find_benchmarks_by_gpu tool."""

    @pytest.fixture
    def mock_server(self) -> MagicMock:
        """Create a mock server."""
        server = MagicMock()
        server.config.model_registry_enabled = True
        server.config.model_registry_url = "http://registry:8080"
        server.config.model_registry_timeout = 30
        return server

    async def test_find_benchmarks_disabled(self, mock_server: MagicMock) -> None:
        """Test finding benchmarks when registry is disabled."""
        mock_server.config.model_registry_enabled = False

        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        result = await registered_tools["find_benchmarks_by_gpu"]("A100")
        assert "error" in result
        assert "disabled" in result["error"]

    async def test_find_benchmarks_success(self, mock_server: MagicMock) -> None:
        """Test finding benchmarks successfully."""
        from rhoai_mcp.domains.model_registry.models import BenchmarkData
        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        benchmarks = [
            BenchmarkData(
                model_name="llama-2-7b",
                model_version="v1.0",
                gpu_type="A100",
                p50_latency_ms=45.0,
            ),
            BenchmarkData(
                model_name="mistral-7b",
                model_version="v2.0",
                gpu_type="A100",
                p50_latency_ms=40.0,
            ),
        ]

        with (
            patch(
                "rhoai_mcp.domains.model_registry.tools.ModelRegistryClient"
            ) as mock_client_class,
            patch(
                "rhoai_mcp.domains.model_registry.tools.BenchmarkExtractor"
            ) as mock_extractor_class,
        ):
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            mock_extractor = AsyncMock()
            mock_extractor.find_benchmarks_by_gpu = AsyncMock(return_value=benchmarks)
            mock_extractor_class.return_value = mock_extractor

            result = await registered_tools["find_benchmarks_by_gpu"]("A100")

        assert result["gpu_type"] == "A100"
        assert result["count"] == 2
        assert len(result["benchmarks"]) == 2
        assert result["benchmarks"][0]["model_name"] == "llama-2-7b"
        assert result["benchmarks"][1]["model_name"] == "mistral-7b"

    async def test_find_benchmarks_empty(self, mock_server: MagicMock) -> None:
        """Test finding benchmarks with no results."""
        from rhoai_mcp.domains.model_registry.tools import register_tools

        mcp = MagicMock()
        registered_tools: dict[str, Any] = {}

        def capture_tool() -> Any:
            def decorator(func: Any) -> Any:
                registered_tools[func.__name__] = func
                return func

            return decorator

        mcp.tool = capture_tool
        register_tools(mcp, mock_server)

        with (
            patch(
                "rhoai_mcp.domains.model_registry.tools.ModelRegistryClient"
            ) as mock_client_class,
            patch(
                "rhoai_mcp.domains.model_registry.tools.BenchmarkExtractor"
            ) as mock_extractor_class,
        ):
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            mock_extractor = AsyncMock()
            mock_extractor.find_benchmarks_by_gpu = AsyncMock(return_value=[])
            mock_extractor_class.return_value = mock_extractor

            result = await registered_tools["find_benchmarks_by_gpu"]("TPU")

        assert result["gpu_type"] == "TPU"
        assert result["count"] == 0
        assert result["benchmarks"] == []


# --- Format catalog model tests ---


class TestFormatCatalogModel:
    """Test _format_catalog_model includes artifacts at standard verbosity."""

    def test_standard_verbosity_includes_artifacts(self) -> None:
        """Artifacts should be included at standard verbosity for deployment URIs."""
        from rhoai_mcp.domains.model_registry.catalog_models import (
            CatalogModelArtifact,
        )
        from rhoai_mcp.domains.model_registry.tools import (
            Verbosity,
            _format_catalog_model,
        )

        artifact = CatalogModelArtifact(
            uri="oci://registry.example.com/models/granite-3b:v1",
            format="safetensors",
            size="6.5 GB",
        )
        model = CatalogModel(
            name="granite-3b",
            source_label="Red Hat AI validated",
            source_id="rhoai",
            artifacts=[artifact],
        )

        result = _format_catalog_model(model, Verbosity.STANDARD)

        assert "artifacts" in result
        assert len(result["artifacts"]) == 1
        assert result["artifacts"][0]["uri"] == "oci://registry.example.com/models/granite-3b:v1"

    def test_standard_verbosity_no_artifacts_when_empty(self) -> None:
        """No artifacts key when model has no artifacts."""
        from rhoai_mcp.domains.model_registry.tools import (
            Verbosity,
            _format_catalog_model,
        )

        model = CatalogModel(
            name="granite-3b",
            source_label="Red Hat AI validated",
        )

        result = _format_catalog_model(model, Verbosity.STANDARD)

        assert "artifacts" not in result

    def test_artifact_uri_strips_credentials(self) -> None:
        """Artifact URIs should have userinfo and query params stripped."""
        from rhoai_mcp.domains.model_registry.catalog_models import (
            CatalogModelArtifact,
        )
        from rhoai_mcp.domains.model_registry.tools import (
            Verbosity,
            _format_catalog_model,
        )

        artifact = CatalogModelArtifact(
            uri="https://user:token@registry.example.com/models/granite:v1?sig=secret",
            format="safetensors",
        )
        model = CatalogModel(
            name="granite-3b",
            source_label="imported",
            source_id="custom",
            artifacts=[artifact],
        )

        result = _format_catalog_model(model, Verbosity.STANDARD)

        assert result["artifacts"][0]["uri"] == "https://registry.example.com/models/granite:v1"


class TestSanitizeArtifactUri:
    """Test _sanitize_artifact_uri strips sensitive components."""

    def test_strips_userinfo(self) -> None:
        from rhoai_mcp.domains.model_registry.tools import _sanitize_artifact_uri

        assert (
            _sanitize_artifact_uri("https://user:pass@registry.io/model:v1")
            == "https://registry.io/model:v1"
        )

    def test_strips_query_and_fragment(self) -> None:
        from rhoai_mcp.domains.model_registry.tools import _sanitize_artifact_uri

        assert (
            _sanitize_artifact_uri("https://registry.io/model:v1?token=abc#ref")
            == "https://registry.io/model:v1"
        )

    def test_preserves_oci_scheme(self) -> None:
        from rhoai_mcp.domains.model_registry.tools import _sanitize_artifact_uri

        assert (
            _sanitize_artifact_uri("oci://quay.io/org/model:latest")
            == "oci://quay.io/org/model:latest"
        )

    def test_preserves_port(self) -> None:
        from rhoai_mcp.domains.model_registry.tools import _sanitize_artifact_uri

        assert (
            _sanitize_artifact_uri("https://registry.io:8443/model:v1")
            == "https://registry.io:8443/model:v1"
        )


# --- Catalog path tests ---

SAMPLE_CATALOG_README = """# Granite 3.1 8B Instruct

## Model Details

An 8B parameter model.

## Evaluation Results

| Benchmark | Score |
|-----------|-------|
| MMLU      | 72.3  |

## Performance

| GPU Type | Throughput (tokens/s) |
|----------|----------------------|
| A100     | 1500                 |

## License

Apache 2.0
"""


def _setup_catalog_cache() -> None:
    """Set module-level cache to force catalog path."""
    tools_module._cached_api_type = "model_catalog"
    tools_module._cached_discovery_url = "https://catalog.example.com"
    tools_module._cached_requires_auth = True


def _reset_cache() -> None:
    """Reset module-level cache."""
    tools_module._cached_api_type = None
    tools_module._cached_discovery_url = None
    tools_module._cached_requires_auth = False


def _make_catalog_model(
    name: str = "granite-3.1-8b-instruct",
    provider: str = "IBM",
    readme: str | None = SAMPLE_CATALOG_README,
) -> CatalogModel:
    """Create a CatalogModel for testing."""
    return CatalogModel(name=name, provider=provider, readme=readme)


def _register_tools(mock_server: MagicMock) -> dict[str, Any]:
    """Register tools and return the captured tool functions."""
    from rhoai_mcp.domains.model_registry.tools import register_tools

    mcp = MagicMock()
    registered_tools: dict[str, Any] = {}

    def capture_tool() -> Any:
        def decorator(func: Any) -> Any:
            registered_tools[func.__name__] = func
            return func

        return decorator

    mcp.tool = capture_tool
    register_tools(mcp, mock_server)
    return registered_tools


class TestGetModelBenchmarksCatalog:
    """Test get_model_benchmarks tool with Model Catalog API."""

    @pytest.fixture
    def mock_server(self) -> MagicMock:
        """Create a mock server."""
        server = MagicMock()
        server.config.model_registry_enabled = True
        server.config.model_registry_url = "http://registry:8080"
        server.config.model_registry_timeout = 30
        return server

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self) -> Any:
        """Set up catalog cache and reset after each test."""
        _setup_catalog_cache()
        yield
        _reset_cache()

    async def test_catalog_benchmarks_success(self, mock_server: MagicMock) -> None:
        """Test getting benchmarks from catalog model with README."""
        registered_tools = _register_tools(mock_server)
        model = _make_catalog_model()

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.list_models = AsyncMock(return_value=[model])
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_model_benchmarks"]("granite-3.1-8b-instruct")

        assert "error" not in result
        assert result["model_name"] == "granite-3.1-8b-instruct"
        assert result["source"] == "model_catalog"
        assert result["has_benchmark_content"] is True
        assert len(result["sections"]) >= 2

    async def test_catalog_benchmarks_model_not_found(self, mock_server: MagicMock) -> None:
        """Test getting benchmarks when catalog model not found."""
        registered_tools = _register_tools(mock_server)

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.list_models = AsyncMock(return_value=[])
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_model_benchmarks"]("nonexistent")

        assert "error" in result
        assert "not found" in result["error"].lower()

    async def test_catalog_benchmarks_no_benchmark_sections(self, mock_server: MagicMock) -> None:
        """Test getting benchmarks when README has no benchmark sections."""
        registered_tools = _register_tools(mock_server)
        model = _make_catalog_model(readme="# Model\n\n## Usage\n\nJust use it.\n")

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.list_models = AsyncMock(return_value=[model])
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_model_benchmarks"]("granite-3.1-8b-instruct")

        assert result["has_benchmark_content"] is False
        assert result["sections"] == []

    async def test_catalog_benchmarks_with_gpu_filter(self, mock_server: MagicMock) -> None:
        """Test getting benchmarks with GPU type filter on catalog."""
        registered_tools = _register_tools(mock_server)
        model = _make_catalog_model()

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.list_models = AsyncMock(return_value=[model])
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_model_benchmarks"](
                "granite-3.1-8b-instruct", gpu_type="A100"
            )

        assert result["gpu_mentioned"] is True

    async def test_catalog_benchmarks_gpu_filter_not_mentioned(
        self, mock_server: MagicMock
    ) -> None:
        """Test GPU filter when GPU type is not mentioned in README."""
        registered_tools = _register_tools(mock_server)
        model = _make_catalog_model()

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.list_models = AsyncMock(return_value=[model])
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_model_benchmarks"](
                "granite-3.1-8b-instruct", gpu_type="TPU"
            )

        assert result["gpu_mentioned"] is False

    async def test_catalog_benchmarks_points_to_structured_tool(
        self, mock_server: MagicMock
    ) -> None:
        """README benchmarks carry a note pointing to the structured perf tool."""
        registered_tools = _register_tools(mock_server)
        model = _make_catalog_model()

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.list_models = AsyncMock(return_value=[model])
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_model_benchmarks"]("granite-3.1-8b-instruct")

        assert "note" in result
        assert "get_model_perf_metrics" in result["note"]


def _make_perf_row(
    hardware_type: str = "H100",
    hardware_count: int = 2,
    ttft_p95: float = 200.0,
    itl_p95: float = 15.0,
    e2e_p95: float = 3000.0,
    tps_mean: float = 1500.0,
    requests_per_second: float = 7.0,
    vllm_args: list[str] | None = None,
    config_id: str = "cfg-1",
) -> CatalogPerfArtifact:
    """Create a CatalogPerfArtifact for testing."""
    return CatalogPerfArtifact(
        model_id="RedHatAI/test-model",
        hardware_type=hardware_type,
        hardware_count=hardware_count,
        hardware_configuration=f"{hardware_type} x {hardware_count}",
        framework_type="vllm",
        framework_version="3.5.0-ea.2",
        mean_input_tokens=512.0,
        mean_output_tokens=256.0,
        requests_per_second=requests_per_second,
        use_case="chat",
        deployment_type="local",
        scenario_id="scenario-1",
        config_id=config_id,
        cold_start_time_to_load_seconds=258.9,
        ttft_p95=ttft_p95,
        itl_p95=itl_p95,
        e2e_p95=e2e_p95,
        tps_mean=tps_mean,
        vllm_args=vllm_args or ["--tensor-parallel-size=2"],
        server_image="registry.redhat.io/rhaii-early-access/vllm-cuda-rhel9:3.5.0-ea.2",
    )


def _make_deployment_config(
    perf_artifacts: list[CatalogPerfArtifact] | None = None,
) -> CatalogDeploymentConfig:
    """Create a CatalogDeploymentConfig for testing."""
    return CatalogDeploymentConfig(
        model_name="RedHatAI/test-model",
        storage_uri="oci://registry.redhat.io/rhai/modelcar-test:3.0",
        size="26.5B params",
        tensor_type="BF16",
        min_vram_gb=59.4,
        tasks=["text-generation"],
        perf_artifacts=perf_artifacts or [],
    )


class TestGetModelPerfMetrics:
    """Test get_model_perf_metrics tool (Story 5, RHAI-150852)."""

    @pytest.fixture
    def mock_server(self) -> MagicMock:
        """Create a mock server."""
        server = MagicMock()
        server.config.model_registry_enabled = True
        server.config.model_registry_url = "http://registry:8080"
        server.config.model_registry_timeout = 30
        return server

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self) -> Any:
        """Set up catalog cache and reset after each test."""
        _setup_catalog_cache()
        yield
        _reset_cache()

    def _make_client_mock(
        self, deployment_config: CatalogDeploymentConfig | None
    ) -> MagicMock:
        """Create a mocked ModelCatalogClient returning the given config."""
        mock_client = AsyncMock()
        mock_client.get_model_deployment_config = AsyncMock(return_value=deployment_config)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        return mock_client

    async def test_perf_metrics_disabled(self, mock_server: MagicMock) -> None:
        """Disabled model registry yields an error."""
        mock_server.config.model_registry_enabled = False
        registered_tools = _register_tools(mock_server)

        result = await registered_tools["get_model_perf_metrics"]("any-model")

        assert "error" in result

    async def test_perf_metrics_requires_model_catalog(
        self, mock_server: MagicMock
    ) -> None:
        """A standard Model Registry api_type yields a clear requirement error."""
        registered_tools = _register_tools(mock_server)
        tools_module._cached_api_type = "model_registry"

        result = await registered_tools["get_model_perf_metrics"]("any-model")

        assert "error" in result
        assert "Model Catalog" in result["error"]

    async def test_perf_metrics_model_not_found(self, mock_server: MagicMock) -> None:
        """A model absent from the catalog yields an error."""
        registered_tools = _register_tools(mock_server)

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client_class.return_value = self._make_client_mock(None)

            result = await registered_tools["get_model_perf_metrics"]("nonexistent")

        assert "error" in result
        assert "not found" in result["error"].lower()

    async def test_perf_metrics_no_data_response(self, mock_server: MagicMock) -> None:
        """A model without perf artifacts gets a clear no-data response."""
        registered_tools = _register_tools(mock_server)
        config = _make_deployment_config(perf_artifacts=[])

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client_class.return_value = self._make_client_mock(config)

            result = await registered_tools["get_model_perf_metrics"]("RedHatAI/test-model")

        assert "error" not in result
        assert result["has_perf_data"] is False
        assert result["model_name"] == "RedHatAI/test-model"
        assert "get_model_benchmarks" in result["message"]

    async def test_perf_metrics_grouped_summary(self, mock_server: MagicMock) -> None:
        """Without a hardware filter, rows are grouped into a per-combo summary."""
        registered_tools = _register_tools(mock_server)
        rows = [
            _make_perf_row(hardware_type="H100", hardware_count=2, ttft_p95=200.0,
                           config_id="cfg-1"),
            _make_perf_row(hardware_type="H100", hardware_count=2, ttft_p95=400.0,
                           config_id="cfg-2"),
            _make_perf_row(hardware_type="A100-80", hardware_count=1, ttft_p95=300.0,
                           config_id="cfg-3"),
        ]
        config = _make_deployment_config(perf_artifacts=rows)

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client_class.return_value = self._make_client_mock(config)

            result = await registered_tools["get_model_perf_metrics"]("RedHatAI/test-model")

        assert "error" not in result
        assert result["has_perf_data"] is True
        assert result["model_name"] == "RedHatAI/test-model"
        assert result["source"] == "model_catalog"
        combos = result["hardware_summary"]
        assert len(combos) == 2
        h100 = next(c for c in combos if c["hardware_type"] == "H100" and c["hardware_count"] == 2)
        assert h100["configs"] == 2
        assert h100["ttft_p95"]["min"] == 200.0
        assert h100["ttft_p95"]["max"] == 400.0
        assert h100["ttft_p95"]["mean"] == 300.0
        assert "hardware_type" in result.get("detail_hint", "") or result.get("detail_hint")

    async def test_perf_metrics_hardware_filter_detail(
        self, mock_server: MagicMock
    ) -> None:
        """With a hardware filter, matching rows return in full detail."""
        registered_tools = _register_tools(mock_server)
        rows = [
            _make_perf_row(hardware_type="H100", hardware_count=2, config_id="cfg-1"),
            _make_perf_row(hardware_type="A100-80", hardware_count=1, config_id="cfg-2"),
        ]
        config = _make_deployment_config(perf_artifacts=rows)

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client_class.return_value = self._make_client_mock(config)

            result = await registered_tools["get_model_perf_metrics"](
                "RedHatAI/test-model", hardware_type="H100"
            )

        assert "error" not in result
        assert result["has_perf_data"] is True
        assert result["hardware_type"] == "H100"
        benchmarks = result["benchmarks"]
        assert len(benchmarks) == 1
        row = benchmarks[0]
        assert row["hardware_type"] == "H100"
        assert row["hardware_count"] == 2
        assert row["ttft_p95"] == 200.0
        assert row["itl_p95"] == 15.0
        assert row["tps_mean"] == 1500.0
        assert row["vllm_args"] == ["--tensor-parallel-size=2"]
        assert row["server_image"] == (
            "registry.redhat.io/rhaii-early-access/vllm-cuda-rhel9:3.5.0-ea.2"
        )
        assert row["config_id"] == "cfg-1"

    async def test_perf_metrics_hardware_filter_no_match(
        self, mock_server: MagicMock
    ) -> None:
        """A hardware filter with no matching rows is reported clearly."""
        registered_tools = _register_tools(mock_server)
        rows = [_make_perf_row(hardware_type="H100", hardware_count=2)]
        config = _make_deployment_config(perf_artifacts=rows)

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client_class.return_value = self._make_client_mock(config)

            result = await registered_tools["get_model_perf_metrics"](
                "RedHatAI/test-model", hardware_type="TPU"
            )

        assert "error" not in result
        assert result["has_perf_data"] is True
        assert result["hardware_type"] == "TPU"
        assert result["benchmarks"] == []
        assert "message" in result


class TestGetValidationMetricsCatalog:
    """Test get_validation_metrics tool with Model Catalog API."""

    @pytest.fixture
    def mock_server(self) -> MagicMock:
        """Create a mock server."""
        server = MagicMock()
        server.config.model_registry_enabled = True
        server.config.model_registry_url = "http://registry:8080"
        server.config.model_registry_timeout = 30
        return server

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self) -> Any:
        """Set up catalog cache and reset after each test."""
        _setup_catalog_cache()
        yield
        _reset_cache()

    async def test_catalog_validation_metrics_success(self, mock_server: MagicMock) -> None:
        """Test getting validation metrics from catalog model."""
        registered_tools = _register_tools(mock_server)
        model = _make_catalog_model()

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.list_models = AsyncMock(return_value=[model])
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_validation_metrics"](
                "granite-3.1-8b-instruct", "v1.0"
            )

        assert "error" not in result
        assert result["model_name"] == "granite-3.1-8b-instruct"
        assert result["source"] == "model_catalog"
        assert result["has_benchmark_content"] is True

    async def test_catalog_validation_metrics_model_not_found(self, mock_server: MagicMock) -> None:
        """Test getting validation metrics when catalog model not found."""
        registered_tools = _register_tools(mock_server)

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.list_models = AsyncMock(return_value=[])
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["get_validation_metrics"]("nonexistent", "v1.0")

        assert "error" in result
        assert "not found" in result["error"].lower()


class TestFindBenchmarksByGpuCatalog:
    """Test find_benchmarks_by_gpu tool with Model Catalog API."""

    @pytest.fixture
    def mock_server(self) -> MagicMock:
        """Create a mock server."""
        server = MagicMock()
        server.config.model_registry_enabled = True
        server.config.model_registry_url = "http://registry:8080"
        server.config.model_registry_timeout = 30
        return server

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self) -> Any:
        """Set up catalog cache and reset after each test."""
        _setup_catalog_cache()
        yield
        _reset_cache()

    async def test_catalog_find_by_gpu_success(self, mock_server: MagicMock) -> None:
        """Test finding benchmark data by GPU type in catalog."""
        registered_tools = _register_tools(mock_server)
        model1 = _make_catalog_model(name="model-1", readme=SAMPLE_CATALOG_README)
        model2 = _make_catalog_model(
            name="model-2", readme="# Model\n\n## Usage\n\nNo benchmarks.\n"
        )

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.list_models = AsyncMock(return_value=[model1, model2])
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["find_benchmarks_by_gpu"]("A100")

        assert result["gpu_type"] == "A100"
        assert result["source"] == "model_catalog"
        assert result["count"] == 1
        assert result["models"][0]["model_name"] == "model-1"

    async def test_catalog_find_by_gpu_no_matches(self, mock_server: MagicMock) -> None:
        """Test finding benchmarks by GPU with no matches."""
        registered_tools = _register_tools(mock_server)
        model = _make_catalog_model()

        with patch(
            "rhoai_mcp.domains.model_registry.tools.ModelCatalogClient"
        ) as mock_client_class:
            mock_client = AsyncMock()
            mock_client.list_models = AsyncMock(return_value=[model])
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await registered_tools["find_benchmarks_by_gpu"]("TPU")

        assert result["gpu_type"] == "TPU"
        assert result["count"] == 0
        assert result["models"] == []
