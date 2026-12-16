"""MCP Tools for Model Registry operations."""

import logging
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

from mcp.server.mcpserver import Context, MCPServer

from rhoai_mcp.domains.model_registry.benchmarks import (
    BenchmarkExtractor,
    CatalogBenchmarkExtractor,
)
from rhoai_mcp.domains.model_registry.catalog_client import ModelCatalogClient
from rhoai_mcp.domains.model_registry.catalog_models import (
    CatalogBenchmarkContent,
    CatalogModel,
    CatalogModelArtifact,
    CatalogPerfArtifact,
    CatalogSource,
)
from rhoai_mcp.domains.model_registry.client import ModelRegistryClient
from rhoai_mcp.domains.model_registry.discovery import (
    DiscoveredModelRegistry,
    ModelRegistryDiscovery,
    probe_api_type,
)
from rhoai_mcp.domains.model_registry.errors import (
    ModelNotFoundError,
    ModelRegistryConnectionError,
    ModelRegistryError,
)
from rhoai_mcp.utils.response import (
    PaginatedResponse,
    Verbosity,
    paginate,
)

if TYPE_CHECKING:
    from rhoai_mcp.server import RHOAIServer

logger = logging.getLogger(__name__)

# Cache for discovered API type to avoid probing on every call
_cached_api_type: str | None = None
_cached_discovery_url: str | None = None
_cached_requires_auth: bool = False


def _create_cached_catalog_discovery(url: str) -> DiscoveredModelRegistry:
    """Create a cached discovery result for Model Catalog API.

    Used when we already know the API type from probing and need to
    create a discovery result for the ModelCatalogClient.

    Args:
        url: The discovered Model Catalog URL.

    Returns:
        A DiscoveredModelRegistry configured for Model Catalog.
    """
    return DiscoveredModelRegistry(
        url=url,
        namespace="unknown",
        service_name="model-catalog",
        port=443,
        source="cached",
        requires_auth=True,
        api_type="model_catalog",
    )


def _create_cached_registry_discovery(
    url: str, requires_auth: bool = False
) -> DiscoveredModelRegistry:
    """Create a cached discovery result for standard Model Registry API.

    Used when we already know the API type from probing and need to
    create a discovery result for the ModelRegistryClient.

    Args:
        url: The discovered Model Registry URL.
        requires_auth: Whether the endpoint requires authentication.

    Returns:
        A DiscoveredModelRegistry configured for standard Model Registry.
    """
    return DiscoveredModelRegistry(
        url=url,
        namespace="unknown",
        service_name="model-registry",
        port=443,
        source="cached",
        requires_auth=requires_auth,
        api_type="model_registry",
    )


def register_tools(mcp: MCPServer, server: "RHOAIServer") -> None:
    """Register Model Registry tools with the MCP server."""

    async def _get_api_type(ctx: Context | None = None) -> tuple[str, str, bool]:
        """Get the detected API type, URL, and auth requirement, with caching.

        Returns:
            Tuple of (api_type, url, requires_auth) where api_type is one of:
            "model_catalog", "model_registry", or "unknown".
        """
        global _cached_api_type, _cached_discovery_url, _cached_requires_auth

        # Use cached value if available (don't cache "unknown" results)
        if _cached_api_type is not None and _cached_discovery_url is not None:
            return _cached_api_type, _cached_discovery_url, _cached_requires_auth

        # Try discovery first
        from rhoai_mcp.config import ModelRegistryDiscoveryMode

        url = server.config.model_registry_url
        requires_auth = False

        if server.config.model_registry_discovery_mode == ModelRegistryDiscoveryMode.AUTO:
            discovery = ModelRegistryDiscovery(server.get_k8s(ctx))
            # Use async discovery with port-forward for outside-cluster access
            result = await discovery.discover_with_port_forward(fallback_url=url)
            if result:
                url = result.url
                requires_auth = result.requires_auth
                # If discovery already detected the API type, use it
                if result.api_type != "unknown":
                    _cached_api_type = result.api_type
                    _cached_discovery_url = url
                    _cached_requires_auth = requires_auth
                    return result.api_type, url, requires_auth

        # Probe the API type
        api_type = await probe_api_type(url, server.config, requires_auth)
        # Only cache definitive results, not "unknown"
        if api_type != "unknown":
            _cached_api_type = api_type
            _cached_discovery_url = url
            _cached_requires_auth = requires_auth
        return api_type, url, requires_auth

    async def _require_model_registry(
        hint: str = "",
    ) -> tuple[dict[str, str] | None, DiscoveredModelRegistry | None]:
        """Require standard Model Registry, returning error if Model Catalog.

        This helper centralizes the API type check for tools that only work
        with the standard Kubeflow Model Registry (not Model Catalog).

        Args:
            hint: Additional context for the error message (e.g., "which does
                not support model versions.").

        Returns:
            Tuple of (error, discovery) where exactly one is None:
            - If cluster has Model Catalog: (error_dict, None)
            - If cluster has Model Registry: (None, discovery_result)
        """
        api_type, url, requires_auth = await _get_api_type()
        if api_type == "model_catalog":
            base_msg = (
                "This tool requires a standard Model Registry. The cluster has a Model Catalog"
            )
            if hint:
                base_msg += f" {hint}"
            else:
                base_msg += "."
            return {"error": base_msg}, None
        return None, _create_cached_registry_discovery(url, requires_auth)

    @mcp.tool()
    async def list_registered_models(
        limit: int | None = None,
        offset: int = 0,
        verbosity: str = "standard",
        source_label: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Browse available models in the Model Catalog or Model Registry with pagination.

        Lists models from the Red Hat AI Model Catalog (curated, validated
        models organized by source) or a standard Kubeflow Model Registry,
        depending on what the cluster provides. The API type is detected
        automatically.

        Args:
            limit: Maximum number of items to return (None for all).
            offset: Starting offset for pagination (default: 0).
            verbosity: Response detail level - "minimal", "standard", or "full".
                Use "minimal" for quick status checks.
            source_label: (Model Catalog only) Filter by source label,
                e.g., "Red Hat AI validated".

        Returns:
            Paginated list of models with metadata. The response includes
            an api_type field indicating whether the data came from
            "model_catalog" or "model_registry".
        """
        if not server.config.model_registry_enabled:
            return {"error": "Model Registry is disabled"}

        try:
            # Detect which API is available
            api_type, url, requires_auth = await _get_api_type(ctx)

            all_items: list[dict[str, Any]] = []

            if api_type == "model_catalog":
                # Use Model Catalog client
                discovery_result = _create_cached_catalog_discovery(url)
                async with ModelCatalogClient(server.config, discovery_result) as catalog_client:
                    catalog_models = await catalog_client.list_models(source_label=source_label)
                    all_items = [
                        _format_catalog_model(m, Verbosity.from_str(verbosity))
                        for m in catalog_models
                    ]
            else:
                # Use standard Model Registry client
                discovery_result = _create_cached_registry_discovery(url, requires_auth)
                async with ModelRegistryClient(server.config, discovery_result) as registry_client:
                    registry_models = await registry_client.list_registered_models()
                    all_items = [
                        _format_model(m, Verbosity.from_str(verbosity)) for m in registry_models
                    ]
                if source_label:
                    logger.warning(
                        "source_label filter is only supported with Model Catalog, ignoring"
                    )

        except ModelRegistryConnectionError as e:
            return {"error": f"Connection failed: {e}"}
        except ModelRegistryError as e:
            return {"error": str(e)}

        # Apply config limits
        effective_limit = limit
        if effective_limit is not None:
            effective_limit = min(effective_limit, server.config.max_list_limit)
        elif server.config.default_list_limit is not None:
            effective_limit = server.config.default_list_limit

        # Paginate
        paginated, total = paginate(all_items, offset, effective_limit)

        result = PaginatedResponse.build(paginated, total, offset, effective_limit)
        result["api_type"] = api_type
        return result

    @mcp.tool()
    async def get_registered_model(
        model_id: str,
        include_versions: bool = False,
    ) -> dict[str, Any]:
        """Get detailed information about a registered model.

        Args:
            model_id: The model ID in the registry.
            include_versions: If True, also fetch all versions for this model.

        Returns:
            Model details including name, description, owner, and optionally versions.
        """
        if not server.config.model_registry_enabled:
            return {"error": "Model Registry is disabled"}

        try:
            error, discovery = await _require_model_registry(
                "which uses different APIs. Use list_registered_models to browse catalog models."
            )
            if error:
                return error
            async with ModelRegistryClient(server.config, discovery) as client:
                model = await client.get_registered_model(model_id)
                result = _format_model(model, Verbosity.FULL)

                if include_versions:
                    versions = await client.get_model_versions(model_id)
                    result["versions"] = [_format_version(v, Verbosity.STANDARD) for v in versions]

                return result
        except ModelNotFoundError:
            return {"error": f"Model not found: {model_id}"}
        except ModelRegistryConnectionError as e:
            return {"error": f"Connection failed: {e}"}
        except ModelRegistryError as e:
            return {"error": str(e)}

    @mcp.tool()
    async def list_model_versions(
        model_id: str,
        limit: int | None = None,
        offset: int = 0,
        verbosity: str = "standard",
    ) -> dict[str, Any]:
        """List all versions of a registered model with pagination.

        Each version represents a specific iteration of the model with its own
        artifacts and metadata.

        Args:
            model_id: The parent model ID.
            limit: Maximum number of items to return (None for all).
            offset: Starting offset for pagination (default: 0).
            verbosity: Response detail level - "minimal", "standard", or "full".

        Returns:
            Paginated list of model versions.
        """
        if not server.config.model_registry_enabled:
            return {"error": "Model Registry is disabled"}

        try:
            error, discovery = await _require_model_registry(
                "which does not support model versions."
            )
            if error:
                return error
            async with ModelRegistryClient(server.config, discovery) as client:
                versions = await client.get_model_versions(model_id)
                all_items = [_format_version(v, Verbosity.from_str(verbosity)) for v in versions]
        except ModelRegistryConnectionError as e:
            return {"error": f"Connection failed: {e}"}
        except ModelRegistryError as e:
            return {"error": str(e)}

        # Apply config limits
        effective_limit = limit
        if effective_limit is not None:
            effective_limit = min(effective_limit, server.config.max_list_limit)
        elif server.config.default_list_limit is not None:
            effective_limit = server.config.default_list_limit

        # Paginate
        paginated, total = paginate(all_items, offset, effective_limit)

        return PaginatedResponse.build(paginated, total, offset, effective_limit)

    @mcp.tool()
    async def get_model_version(version_id: str) -> dict[str, Any]:
        """Get detailed information about a specific model version.

        Args:
            version_id: The version ID.

        Returns:
            Version details including state, author, and custom properties.
        """
        if not server.config.model_registry_enabled:
            return {"error": "Model Registry is disabled"}

        try:
            error, discovery = await _require_model_registry(
                "which does not support model versions."
            )
            if error:
                return error
            async with ModelRegistryClient(server.config, discovery) as client:
                version = await client.get_model_version(version_id)
                return _format_version(version, Verbosity.FULL)
        except ModelNotFoundError:
            return {"error": f"Version not found: {version_id}"}
        except ModelRegistryConnectionError as e:
            return {"error": f"Connection failed: {e}"}
        except ModelRegistryError as e:
            return {"error": str(e)}

    @mcp.tool()
    async def get_model_artifacts(
        version_id: str,
        verbosity: str = "standard",
    ) -> dict[str, Any]:
        """Get artifacts (storage URIs) for a model version.

        Artifacts contain the actual model files stored in object storage.
        Use this to find the storage location for model deployment.

        Args:
            version_id: The model version ID.
            verbosity: Response detail level - "minimal", "standard", or "full".

        Returns:
            List of artifacts with storage URIs and format information.
        """
        if not server.config.model_registry_enabled:
            return {"error": "Model Registry is disabled"}

        try:
            error, discovery = await _require_model_registry(
                "- use get_catalog_model_artifacts instead."
            )
            if error:
                return error
            async with ModelRegistryClient(server.config, discovery) as client:
                artifacts = await client.get_model_artifacts(version_id)
                formatted_artifacts = [
                    _format_artifact(a, Verbosity.from_str(verbosity)) for a in artifacts
                ]
        except ModelRegistryConnectionError as e:
            return {"error": f"Connection failed: {e}"}
        except ModelRegistryError as e:
            return {"error": str(e)}

        return {
            "version_id": version_id,
            "artifacts": formatted_artifacts,
            "count": len(formatted_artifacts),
        }

    @mcp.tool()
    async def get_model_benchmarks(
        model_name: str,
        version_name: str | None = None,
        gpu_type: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Get benchmark data for a model.

        Automatically detects whether the cluster has a standard Kubeflow
        Model Registry or Red Hat AI Model Catalog and uses the appropriate
        approach:

        - **Model Registry**: Returns structured benchmark metrics (latency,
          throughput, GPU memory) from model version custom properties.
        - **Model Catalog**: Extracts benchmark-relevant sections from the
          model's README markdown for the agent to interpret. NOTE: for
          catalog models, structured performance benchmarks (latency and
          throughput percentiles, validated vLLM args) are preferred via
          get_model_perf_metrics; this README extraction is a fallback for
          models without performance-metrics artifacts.

        Args:
            model_name: Name of the registered model.
            version_name: Optional specific version name. If not provided,
                returns benchmarks for the latest version. Applies to Model
                Registry only; Model Catalog does not have versions.
            gpu_type: Optional GPU type filter (e.g., "A100", "H100").
                For Model Registry, filters by structured GPU type property.
                For Model Catalog, reports whether the GPU is mentioned in
                the README.

        Returns:
            Benchmark data including latency, throughput, and resource metrics
            (Model Registry), or extracted README sections with benchmark
            content (Model Catalog).
        """
        if not server.config.model_registry_enabled:
            return {"error": "Model Registry is disabled"}

        try:
            api_type, url, requires_auth = await _get_api_type(ctx)

            if api_type == "model_catalog":
                discovery_result = _create_cached_catalog_discovery(url)
                async with ModelCatalogClient(server.config, discovery_result) as catalog_client:
                    models = await catalog_client.list_models()
                    model = _find_catalog_model(models, model_name)
                    if not model:
                        return {"error": f"Model not found in catalog: {model_name}"}

                    extractor = CatalogBenchmarkExtractor()
                    content = extractor.extract_for_model(model)
                    result = _format_catalog_benchmark_content(content)

                    if gpu_type and model.readme:
                        result["gpu_mentioned"] = extractor.readme_mentions_gpu(
                            model.readme, gpu_type
                        )
                    elif gpu_type:
                        result["gpu_mentioned"] = False

                    return result
            else:
                discovery_result = _create_cached_registry_discovery(url, requires_auth)
                async with ModelRegistryClient(server.config, discovery_result) as client:
                    reg_extractor = BenchmarkExtractor(client)
                    benchmark = await reg_extractor.get_benchmark_for_model(
                        model_name=model_name,
                        version_name=version_name,
                        gpu_type=gpu_type,
                    )
        except ModelRegistryConnectionError as e:
            return {"error": f"Connection failed: {e}"}
        except ModelRegistryError as e:
            return {"error": str(e)}

        if benchmark is None:
            return {"error": f"No benchmark data found for model: {model_name}"}

        return _format_benchmark(benchmark)

    @mcp.tool()
    async def get_validation_metrics(
        model_name: str,
        version_name: str,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Get validation metrics for a specific model version.

        Automatically detects whether the cluster has a standard Kubeflow
        Model Registry or Red Hat AI Model Catalog and uses the appropriate
        approach:

        - **Model Registry**: Returns structured validation metrics (latency
          percentiles, throughput, resource usage, quality metrics) from
          model version custom properties.
        - **Model Catalog**: Extracts benchmark-relevant sections from the
          model's README markdown. The version_name parameter is noted but
          does not filter results, as the catalog does not have versioned
          metrics.

        Args:
            model_name: Name of the registered model.
            version_name: Name of the model version. Used for Model Registry
                lookups; noted but not used for filtering in Model Catalog.

        Returns:
            Validation metrics including latency, throughput, resources,
            test conditions, and quality metrics (Model Registry), or
            extracted README sections (Model Catalog).
        """
        if not server.config.model_registry_enabled:
            return {"error": "Model Registry is disabled"}

        try:
            api_type, url, requires_auth = await _get_api_type(ctx)

            if api_type == "model_catalog":
                discovery_result = _create_cached_catalog_discovery(url)
                async with ModelCatalogClient(server.config, discovery_result) as catalog_client:
                    models = await catalog_client.list_models()
                    model = _find_catalog_model(models, model_name)
                    if not model:
                        return {"error": f"Model not found in catalog: {model_name}"}

                    extractor = CatalogBenchmarkExtractor()
                    content = extractor.extract_for_model(model)
                    result = _format_catalog_benchmark_content(content)
                    result["version_name_requested"] = version_name
                    result["note"] = (
                        "Model Catalog does not have versioned metrics. "
                        "Showing benchmark content from model README."
                    )
                    return result
            else:
                discovery_result = _create_cached_registry_discovery(url, requires_auth)
                async with ModelRegistryClient(server.config, discovery_result) as client:
                    # Find the model
                    reg_model = await client.get_registered_model_by_name(model_name)
                    if not reg_model:
                        return {"error": f"Model not found: {model_name}"}

                    # Find the version
                    versions = await client.get_model_versions(reg_model.id)
                    target_version = None
                    for v in versions:
                        if v.name == version_name:
                            target_version = v
                            break

                    if not target_version:
                        return {"error": f"Version not found: {version_name}"}

                    reg_extractor = BenchmarkExtractor(client)
                    metrics = reg_extractor.extract_validation_metrics(target_version, model_name)
                    return _format_validation_metrics(metrics)
        except ModelRegistryConnectionError as e:
            return {"error": f"Connection failed: {e}"}
        except ModelRegistryError as e:
            return {"error": str(e)}

    @mcp.tool()
    async def find_benchmarks_by_gpu(
        gpu_type: str,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Find all benchmarks for a specific GPU type.

        Automatically detects whether the cluster has a standard Kubeflow
        Model Registry or Red Hat AI Model Catalog and uses the appropriate
        approach:

        - **Model Registry**: Searches structured benchmark custom properties
          across all model versions for the specified GPU type.
        - **Model Catalog**: Searches model READMEs for mentions of the GPU
          type and returns benchmark-relevant sections from matching models.

        Args:
            gpu_type: GPU type to filter by (e.g., "A100", "H100", "L40S").

        Returns:
            List of benchmark data for models tested on the specified GPU
            (Model Registry), or list of catalog models whose READMEs
            mention the GPU type and contain benchmark content (Model
            Catalog).
        """
        if not server.config.model_registry_enabled:
            return {"error": "Model Registry is disabled"}

        try:
            api_type, url, requires_auth = await _get_api_type(ctx)

            if api_type == "model_catalog":
                discovery_result = _create_cached_catalog_discovery(url)
                async with ModelCatalogClient(server.config, discovery_result) as catalog_client:
                    all_models = await catalog_client.list_models()

                    cat_extractor = CatalogBenchmarkExtractor()
                    matching: list[dict[str, Any]] = []
                    for m in all_models:
                        if not m.readme:
                            continue
                        if not cat_extractor.readme_mentions_gpu(m.readme, gpu_type):
                            continue
                        content = cat_extractor.extract_for_model(m)
                        if content.has_benchmark_content:
                            matching.append(_format_catalog_benchmark_content(content))

                    return {
                        "gpu_type": gpu_type,
                        "source": "model_catalog",
                        "models": matching,
                        "count": len(matching),
                    }
            else:
                discovery_result = _create_cached_registry_discovery(url, requires_auth)
                async with ModelRegistryClient(server.config, discovery_result) as client:
                    reg_extractor = BenchmarkExtractor(client)
                    benchmarks = await reg_extractor.find_benchmarks_by_gpu(gpu_type)
                    formatted_benchmarks = [_format_benchmark(b) for b in benchmarks]
        except ModelRegistryConnectionError as e:
            return {"error": f"Connection failed: {e}"}
        except ModelRegistryError as e:
            return {"error": str(e)}

        return {
            "gpu_type": gpu_type,
            "benchmarks": formatted_benchmarks,
            "count": len(formatted_benchmarks),
        }

    @mcp.tool()
    async def list_catalog_sources(ctx: Context | None = None) -> dict[str, Any]:
        """List available sources in the Model Catalog.

        Sources are categories or providers of models in the Red Hat AI
        Model Catalog, such as 'Red Hat AI validated' or 'Community'.

        This tool only works when the cluster has a Model Catalog
        (not a standard Kubeflow Model Registry).

        Returns:
            List of sources with names, labels, and model counts.
        """
        if not server.config.model_registry_enabled:
            return {"error": "Model Registry is disabled"}

        try:
            api_type, url, requires_auth = await _get_api_type(ctx)

            if api_type != "model_catalog":
                return {
                    "error": "This tool requires the Red Hat AI Model Catalog. "
                    f"The cluster appears to have a standard Model Registry (api_type={api_type})."
                }

            discovery_result = _create_cached_catalog_discovery(url)
            async with ModelCatalogClient(server.config, discovery_result) as client:
                sources = await client.get_sources()
                formatted_sources = [_format_catalog_source(s) for s in sources]

        except ModelRegistryConnectionError as e:
            return {"error": f"Connection failed: {e}"}
        except ModelRegistryError as e:
            return {"error": str(e)}

        return {
            "sources": formatted_sources,
            "count": len(formatted_sources),
        }

    @mcp.tool()
    async def get_model_perf_metrics(
        model_name: str,
        hardware_type: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Get structured performance benchmarks for a Model Catalog model.

        Returns validated benchmark rows (model x hardware x workload) with
        TTFT/ITL/E2E latency and tokens-per-second percentiles, plus the
        validated vLLM serving args and server image from the Red Hat AI
        validation runs.

        Without a hardware filter, returns a grouped summary per
        (hardware_type, hardware_count) combination. Pass hardware_type
        (e.g., "H100") for per-config detail rows with all percentiles.

        This is the preferred source of benchmark data — get_model_benchmarks
        README extraction is a fallback for models without
        performance-metrics artifacts.

        This tool only works when the cluster has a Model Catalog
        (not a standard Kubeflow Model Registry).

        Args:
            model_name: Name of the catalog model (e.g.,
                "RedHatAI/gemma-4-26B-A4B-it").
            hardware_type: Optional hardware filter (e.g., "H100", "A100-80").

        Returns:
            Grouped hardware summary (default) or detail rows
            (hardware_type given), with a clear no-data response for models
            without performance-metrics artifacts.
        """
        if not server.config.model_registry_enabled:
            return {"error": "Model Registry is disabled"}

        try:
            api_type, url, requires_auth = await _get_api_type(ctx)

            if api_type != "model_catalog":
                return {
                    "error": "This tool requires the Red Hat AI Model Catalog. "
                    f"The cluster appears to have a standard Model Registry (api_type={api_type})."
                }

            discovery_result = _create_cached_catalog_discovery(url)
            async with ModelCatalogClient(server.config, discovery_result) as client:
                config = await client.get_model_deployment_config(model_name)

        except ModelRegistryConnectionError as e:
            return {"error": f"Connection failed: {e}"}
        except ModelRegistryError as e:
            return {"error": str(e)}

        if config is None:
            return {"error": f"Model not found in catalog: {model_name}"}

        if not config.perf_artifacts:
            return {
                "model_name": model_name,
                "has_perf_data": False,
                "message": (
                    "No performance-metrics artifacts published for this model. "
                    "README-derived benchmarks may be available via "
                    "get_model_benchmarks."
                ),
            }

        rows = config.perf_artifacts
        if hardware_type is not None:
            matching = [row for row in rows if row.hardware_type == hardware_type]
            return {
                "model_name": model_name,
                "hardware_type": hardware_type,
                "has_perf_data": True,
                "source": "model_catalog",
                "count": len(matching),
                "benchmarks": [_format_perf_row(row) for row in matching],
                **(
                    {"message": f"No rows match hardware_type '{hardware_type}'."}
                    if not matching
                    else {}
                ),
            }

        return {
            "model_name": model_name,
            "has_perf_data": True,
            "source": "model_catalog",
            "total_configs": len(rows),
            "hardware_summary": _format_perf_summary(rows),
            "detail_hint": (
                "Pass hardware_type (e.g., 'H100') for per-config rows with "
                "all percentiles and validated vLLM args."
            ),
        }

    @mcp.tool()
    async def get_catalog_model_artifacts(
        model_name: str,
        source_id: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Get artifacts (storage URIs) for a model in the Model Catalog.

        Artifacts contain the storage locations and format details for
        downloading or deploying a model from the catalog.

        This tool only works when the cluster has a Model Catalog
        (not a standard Kubeflow Model Registry).

        Args:
            model_name: Name of the model (e.g., 'RedHatAI/granite-3.1-8b-instruct').
            source_id: Optional source ID. If not provided, will be looked up
                from the model. Use list_catalog_sources to see available sources.

        Returns:
            List of artifacts with storage URIs and format information.
        """
        if not server.config.model_registry_enabled:
            return {"error": "Model Registry is disabled"}

        try:
            api_type, url, requires_auth = await _get_api_type(ctx)

            if api_type != "model_catalog":
                return {
                    "error": "This tool requires the Red Hat AI Model Catalog. "
                    f"The cluster appears to have a standard Model Registry (api_type={api_type})."
                }

            discovery_result = _create_cached_catalog_discovery(url)
            async with ModelCatalogClient(server.config, discovery_result) as client:
                # If source_id not provided, look it up from the model
                effective_source_id = source_id
                if not effective_source_id:
                    # Find the model to get its source_id
                    models = await client.list_models()
                    for model in models:
                        if model.name == model_name:
                            effective_source_id = model.source_id
                            break
                    if not effective_source_id:
                        return {"error": f"Model not found: {model_name}"}

                artifacts = await client.get_model_artifacts(effective_source_id, model_name)
                formatted_artifacts = [_format_catalog_artifact(a) for a in artifacts]

        except ModelNotFoundError:
            return {"error": f"Model not found: {model_name}"}
        except ModelRegistryConnectionError as e:
            return {"error": f"Connection failed: {e}"}
        except ModelRegistryError as e:
            return {"error": str(e)}

        return {
            "source_id": effective_source_id,
            "model_name": model_name,
            "artifacts": formatted_artifacts,
            "count": len(formatted_artifacts),
        }


def _format_catalog_model(model: CatalogModel, verbosity: Verbosity) -> dict[str, Any]:
    """Format a catalog model for response."""
    if verbosity == Verbosity.MINIMAL:
        return {
            "name": model.name,
            "provider": model.provider,
            "source_id": model.source_id,
        }

    result: dict[str, Any] = {
        "name": model.name,
        "description": model.description,
        "provider": model.provider,
        "source_id": model.source_id,
        "source_label": model.source_label,
        "task_type": model.task_type,
        "size": model.size,
        "license": model.license,
    }

    if model.artifacts:
        result["artifacts"] = [_format_catalog_artifact(a) for a in model.artifacts]

    if verbosity == Verbosity.FULL:
        result["tags"] = model.tags
        result["long_description"] = model.long_description
        result["readme"] = model.readme

    return result


def _format_catalog_source(source: CatalogSource) -> dict[str, Any]:
    """Format a catalog source for response."""
    return {
        "id": source.id,
        "name": source.name,
        "label": source.label,
        "model_count": source.model_count,
        "description": source.description,
    }


def _sanitize_artifact_uri(uri: str) -> str:
    """Strip userinfo and query/fragment from an artifact URI.

    Model registry artifacts may contain imported URIs with embedded
    credentials or signed tokens. Remove these before returning to clients.
    """
    parsed = urlsplit(uri)
    hostname = parsed.hostname or ""
    try:
        port = f":{parsed.port}" if parsed.port else ""
    except ValueError:
        port = ""
    netloc = f"{hostname}{port}" if hostname else parsed.netloc.split("@")[-1]
    return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def _format_catalog_artifact(artifact: CatalogModelArtifact) -> dict[str, Any]:
    """Format a catalog artifact for response."""
    return {
        "uri": _sanitize_artifact_uri(artifact.uri) if artifact.uri else artifact.uri,
        "format": artifact.format,
        "size": artifact.size,
        "quantization": artifact.quantization,
    }


def _find_catalog_model(models: list[CatalogModel], name: str) -> CatalogModel | None:
    """Find a catalog model by name.

    Args:
        models: List of catalog models to search.
        name: Model name to find.

    Returns:
        The matching CatalogModel, or None if not found.
    """
    for model in models:
        if model.name == name:
            return model
    return None


def _format_catalog_benchmark_content(
    content: CatalogBenchmarkContent,
) -> dict[str, Any]:
    """Format catalog benchmark content for tool response.

    Args:
        content: Extracted benchmark content from catalog model README.

    Returns:
        Formatted dict for tool response.
    """
    return {
        "model_name": content.model_name,
        "provider": content.provider,
        "source": content.source,
        "has_benchmark_content": content.has_benchmark_content,
        "sections": content.sections,
        "note": (
            "README-derived benchmarks are a fallback. Structured performance "
            "benchmarks (per-hardware latency/throughput percentiles and validated "
            "vLLM args) are preferred — see get_model_perf_metrics(model_name=...)."
        ),
    }


def _format_perf_row(row: CatalogPerfArtifact) -> dict[str, Any]:
    """Format one performance-metrics row for tool response (full detail)."""
    return {
        "model_id": row.model_id,
        "hardware_type": row.hardware_type,
        "hardware_count": row.hardware_count,
        "hardware_configuration": row.hardware_configuration,
        "framework_type": row.framework_type,
        "framework_version": row.framework_version,
        "mean_input_tokens": row.mean_input_tokens,
        "mean_output_tokens": row.mean_output_tokens,
        "requests_per_second": row.requests_per_second,
        "use_case": row.use_case,
        "deployment_type": row.deployment_type,
        "config_id": row.config_id,
        "cold_start_time_to_load_seconds": row.cold_start_time_to_load_seconds,
        "ttft_mean": row.ttft_mean,
        "ttft_p90": row.ttft_p90,
        "ttft_p95": row.ttft_p95,
        "ttft_p99": row.ttft_p99,
        "itl_mean": row.itl_mean,
        "itl_p90": row.itl_p90,
        "itl_p95": row.itl_p95,
        "itl_p99": row.itl_p99,
        "e2e_mean": row.e2e_mean,
        "e2e_p90": row.e2e_p90,
        "e2e_p95": row.e2e_p95,
        "e2e_p99": row.e2e_p99,
        "tps_mean": row.tps_mean,
        "tps_p90": row.tps_p90,
        "tps_p95": row.tps_p95,
        "tps_p99": row.tps_p99,
        "vllm_args": row.vllm_args,
        "max_model_len": row.max_model_len,
        "server_image": row.server_image,
    }


def _summarize(values: list[float | None]) -> dict[str, float | None]:
    """Compute min/mean/max over non-None values (None-safe)."""
    present = [v for v in values if v is not None]
    if not present:
        return {"min": None, "mean": None, "max": None}
    return {"min": min(present), "mean": sum(present) / len(present), "max": max(present)}


def _format_perf_summary(rows: list[CatalogPerfArtifact]) -> list[dict[str, Any]]:
    """Group perf rows into a per-(hardware_type, hardware_count) summary.

    Keeps default responses small: a model with 123 rows across 8 hardware
    combos summarizes to 8 entries instead of 123 detail rows.
    """
    grouped: dict[tuple[str, int], list[CatalogPerfArtifact]] = {}
    for row in rows:
        grouped.setdefault((row.hardware_type, row.hardware_count), []).append(row)

    summary: list[dict[str, Any]] = []
    for (hardware_type, hardware_count), combo_rows in sorted(
        grouped.items(), key=lambda item: (item[0][0], item[0][1])
    ):
        rps_present = [r.requests_per_second for r in combo_rows]
        summary.append(
            {
                "hardware_type": hardware_type,
                "hardware_count": hardware_count,
                "hardware_configuration": combo_rows[0].hardware_configuration,
                "configs": len(combo_rows),
                "ttft_p95": _summarize([r.ttft_p95 for r in combo_rows]),
                "itl_p95": _summarize([r.itl_p95 for r in combo_rows]),
                "e2e_p95": _summarize([r.e2e_p95 for r in combo_rows]),
                "tps_mean": _summarize([r.tps_mean for r in combo_rows]),
                "requests_per_second": _summarize(rps_present),
            }
        )
    return summary


def _format_model(model: Any, verbosity: Verbosity) -> dict[str, Any]:
    """Format a registered model for response."""
    if verbosity == Verbosity.MINIMAL:
        return {
            "id": model.id,
            "name": model.name,
            "state": model.state,
        }

    result: dict[str, Any] = {
        "id": model.id,
        "name": model.name,
        "state": model.state,
        "owner": model.owner,
        "description": model.description,
    }

    if verbosity == Verbosity.FULL:
        result["custom_properties"] = model.custom_properties.properties
        if model.create_time:
            result["create_time"] = model.create_time.isoformat()
        if model.update_time:
            result["update_time"] = model.update_time.isoformat()

    return result


def _format_version(version: Any, verbosity: Verbosity) -> dict[str, Any]:
    """Format a model version for response."""
    if verbosity == Verbosity.MINIMAL:
        return {
            "id": version.id,
            "name": version.name,
            "state": version.state,
        }

    result: dict[str, Any] = {
        "id": version.id,
        "name": version.name,
        "registered_model_id": version.registered_model_id,
        "state": version.state,
        "author": version.author,
        "description": version.description,
    }

    if verbosity == Verbosity.FULL:
        result["custom_properties"] = version.custom_properties.properties
        if version.create_time:
            result["create_time"] = version.create_time.isoformat()
        if version.update_time:
            result["update_time"] = version.update_time.isoformat()

    return result


def _format_artifact(artifact: Any, verbosity: Verbosity) -> dict[str, Any]:
    """Format a model artifact for response."""
    if verbosity == Verbosity.MINIMAL:
        return {
            "id": artifact.id,
            "name": artifact.name,
            "uri": artifact.uri,
        }

    result: dict[str, Any] = {
        "id": artifact.id,
        "name": artifact.name,
        "uri": artifact.uri,
        "model_format_name": artifact.model_format_name,
        "model_format_version": artifact.model_format_version,
    }

    if verbosity == Verbosity.FULL:
        result["description"] = artifact.description
        result["storage_key"] = artifact.storage_key
        result["storage_path"] = artifact.storage_path
        result["service_account_name"] = artifact.service_account_name
        result["custom_properties"] = artifact.custom_properties.properties
        if artifact.create_time:
            result["create_time"] = artifact.create_time.isoformat()
        if artifact.update_time:
            result["update_time"] = artifact.update_time.isoformat()

    return result


def _format_benchmark(benchmark: Any) -> dict[str, Any]:
    """Format benchmark data for response."""
    result: dict[str, Any] = {
        "model_name": benchmark.model_name,
        "model_version": benchmark.model_version,
        "gpu_type": benchmark.gpu_type,
        "gpu_count": benchmark.gpu_count,
        # Latency
        "p50_latency_ms": benchmark.p50_latency_ms,
        "p95_latency_ms": benchmark.p95_latency_ms,
        "p99_latency_ms": benchmark.p99_latency_ms,
        # Throughput
        "tokens_per_second": benchmark.tokens_per_second,
        "requests_per_second": benchmark.requests_per_second,
        # Resources
        "gpu_memory_gb": benchmark.gpu_memory_gb,
        "gpu_utilization_percent": benchmark.gpu_utilization_percent,
        # Test conditions
        "input_tokens": benchmark.input_tokens,
        "output_tokens": benchmark.output_tokens,
        "batch_size": benchmark.batch_size,
        "concurrency": benchmark.concurrency,
        # Metadata
        "source": benchmark.source,
    }

    if benchmark.benchmark_date:
        result["benchmark_date"] = benchmark.benchmark_date.isoformat()

    return result


def _format_validation_metrics(metrics: Any) -> dict[str, Any]:
    """Format validation metrics for response."""
    result: dict[str, Any] = {
        "model_name": metrics.model_name,
        "model_version": metrics.model_version,
    }

    # Optional fields - only include if set
    if metrics.run_id:
        result["run_id"] = metrics.run_id

    # Latency metrics
    latency: dict[str, float] = {}
    if metrics.p50_latency_ms is not None:
        latency["p50_ms"] = metrics.p50_latency_ms
    if metrics.p95_latency_ms is not None:
        latency["p95_ms"] = metrics.p95_latency_ms
    if metrics.p99_latency_ms is not None:
        latency["p99_ms"] = metrics.p99_latency_ms
    if metrics.mean_latency_ms is not None:
        latency["mean_ms"] = metrics.mean_latency_ms
    if latency:
        result["latency"] = latency

    # Throughput metrics
    throughput: dict[str, float] = {}
    if metrics.tokens_per_second is not None:
        throughput["tokens_per_second"] = metrics.tokens_per_second
    if metrics.requests_per_second is not None:
        throughput["requests_per_second"] = metrics.requests_per_second
    if throughput:
        result["throughput"] = throughput

    # Resource metrics
    resources: dict[str, float] = {}
    if metrics.gpu_memory_gb is not None:
        resources["gpu_memory_gb"] = metrics.gpu_memory_gb
    if metrics.gpu_utilization_percent is not None:
        resources["gpu_utilization_percent"] = metrics.gpu_utilization_percent
    if metrics.peak_memory_gb is not None:
        resources["peak_memory_gb"] = metrics.peak_memory_gb
    if resources:
        result["resources"] = resources

    # Test conditions
    test_conditions: dict[str, Any] = {}
    if metrics.gpu_type:
        test_conditions["gpu_type"] = metrics.gpu_type
    if metrics.gpu_count != 1:
        test_conditions["gpu_count"] = metrics.gpu_count
    if metrics.input_tokens != 512:
        test_conditions["input_tokens"] = metrics.input_tokens
    if metrics.output_tokens != 256:
        test_conditions["output_tokens"] = metrics.output_tokens
    if metrics.batch_size != 1:
        test_conditions["batch_size"] = metrics.batch_size
    if metrics.concurrency != 1:
        test_conditions["concurrency"] = metrics.concurrency
    if metrics.tensor_parallel_size != 1:
        test_conditions["tensor_parallel_size"] = metrics.tensor_parallel_size
    if test_conditions:
        result["test_conditions"] = test_conditions

    # Quality metrics
    quality: dict[str, float] = {}
    if metrics.accuracy is not None:
        quality["accuracy"] = metrics.accuracy
    if metrics.perplexity is not None:
        quality["perplexity"] = metrics.perplexity
    if quality:
        result["quality"] = quality

    # Metadata
    if metrics.benchmark_date:
        result["benchmark_date"] = metrics.benchmark_date.isoformat()
    if metrics.notes:
        result["notes"] = metrics.notes

    return result
