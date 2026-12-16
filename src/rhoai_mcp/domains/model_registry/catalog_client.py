"""Red Hat AI Model Catalog REST API client.

This client communicates with the Model Catalog API which uses a different
endpoint structure (/api/model_catalog/v1alpha1) than the standard Kubeflow
Model Registry (/api/model_registry/v1alpha3).
"""

from __future__ import annotations

import json
import logging
import shlex
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import httpx2

from rhoai_mcp.domains.model_registry.auth import build_auth_headers, get_tls_verify
from rhoai_mcp.domains.model_registry.catalog_models import (
    CatalogDeploymentConfig,
    CatalogModel,
    CatalogModelArtifact,
    CatalogPerfArtifact,
    CatalogSource,
)
from rhoai_mcp.domains.model_registry.client import _format_connection_error
from rhoai_mcp.domains.model_registry.errors import (
    ModelNotFoundError,
    ModelRegistryConnectionError,
    ModelRegistryError,
)

if TYPE_CHECKING:
    from rhoai_mcp.config import RHOAIConfig
    from rhoai_mcp.domains.model_registry.discovery import DiscoveredModelRegistry

logger = logging.getLogger(__name__)

# Default source when a model payload carries no source_id (planner 0.3.3
# uses the same default).
_DEFAULT_SOURCE_ID = "redhat_ai_validated_models"

# Artifacts page size — the planner client uses 200; the live TMM catalog
# carries 118-139 metrics artifacts on some models, so unpaginated calls
# silently truncate (Story 1 evidence, RHAI-150848).
_ARTIFACT_PAGE_SIZE = 200


# ---------------------------------------------------------------------------
# customProperties unwrapping — values arrive as proto-style wrapped dicts:
# {"metadataType": "MetadataStringValue", "string_value": "..."} (and
# double_value / int_value). int_value is sometimes a string ("2").
# ---------------------------------------------------------------------------


def _prop_str(props: dict[str, Any], key: str, default: str = "") -> str:
    """Extract a string value from a customProperties map."""
    entry = props.get(key)
    return entry.get("string_value", default) if isinstance(entry, dict) else default


def _prop_str_opt(props: dict[str, Any], key: str) -> str | None:
    """Extract an optional string; empty/absent values become None."""
    value = _prop_str(props, key)
    return value if value else None


def _prop_float_opt(props: dict[str, Any], key: str) -> float | None:
    """Extract an optional float from double_value/int_value."""
    entry = props.get(key)
    if not isinstance(entry, dict):
        return None
    value = entry.get("double_value", entry.get("int_value"))
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _prop_int(props: dict[str, Any], key: str, default: int = 0) -> int:
    """Extract an int from int_value/double_value (int_value may be a string)."""
    entry = props.get(key)
    if not isinstance(entry, dict):
        return default
    value = entry.get("int_value", entry.get("double_value"))
    if value is None:
        return default
    try:
        return int(float(str(value)))
    except (ValueError, TypeError):
        return default


def _parse_vllm_args(command: str | None) -> tuple[list[str], int | None]:
    """Parse a validated vLLM invocation into CLI args plus max model length.

    Drops the leading verb (`vllm serve …` / `python3 -m vllm…`) and any
    positional model path before the first flag; keeps flags and their
    values verbatim. Extracts --max-model-len in both `--flag value` and
    `--flag=value` forms; -1 (model default) and unparseable values yield
    None.

    Args:
        command: The artifact's inference_command (or runtime_command) string.

    Returns:
        Tuple of (vllm_args, max_model_len).
    """
    if not command or not command.strip():
        return [], None
    # The catalog stores commands with backslash-newline continuations
    # ("\n  --flag \\\n  --flag"), which shlex keeps as literal newline
    # tokens in POSIX mode — normalize them to spaces first.
    normalized = command.replace("\\\n", " ")
    try:
        tokens = shlex.split(normalized)
    except ValueError:
        tokens = normalized.split()
    first_flag = next((i for i, t in enumerate(tokens) if t.startswith("--")), None)
    if first_flag is None:
        return [], None
    args = [t for t in tokens[first_flag:] if t and not t.isspace()]

    max_model_len: int | None = None
    for i, token in enumerate(args):
        if token == "--max-model-len" and i + 1 < len(args):
            try:
                max_model_len = int(float(args[i + 1]))
            except (ValueError, TypeError):
                max_model_len = None
            break
        if token.startswith("--max-model-len="):
            try:
                max_model_len = int(float(token.split("=", 1)[1]))
            except (ValueError, TypeError):
                max_model_len = None
            break
    if max_model_len is not None and max_model_len < 0:
        max_model_len = None  # -1 means "use the model default"
    return args, max_model_len


def _parse_model_container(raw: str | None) -> tuple[str | None, str | None]:
    """Parse the model_container JSON string into (image, entrypoint).

    Malformed or non-dict payloads yield (None, None) — never an exception.
    """
    if not raw:
        return None, None
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None, None
    if not isinstance(data, dict):
        return None, None
    image = data.get("image")
    entrypoint = data.get("entrypoint")
    return (str(image) if image else None, str(entrypoint) if entrypoint else None)


def _parse_validated_on(raw: str | None) -> list[str] | None:
    """Parse validated_on — a JSON list string ('["RHOAI 3.5", …]') or plain text."""
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
        if isinstance(parsed, str):
            return [parsed]
    except (json.JSONDecodeError, TypeError):
        pass
    return [raw]


class ModelCatalogClient:
    """Client for Red Hat AI Model Catalog REST API.

    This client communicates with the Model Catalog service using HTTP REST
    calls. The Model Catalog provides a curated set of validated AI models
    from Red Hat.

    Usage:
        async with ModelCatalogClient(config, discovery_result) as client:
            models = await client.list_models()
    """

    def __init__(
        self,
        config: RHOAIConfig,
        discovery_result: DiscoveredModelRegistry | None = None,
    ) -> None:
        """Initialize client.

        Args:
            config: RHOAI configuration with Model Registry settings.
            discovery_result: Optional discovery result with URL and auth info.
        """
        self._config = config
        self._discovery = discovery_result
        self._http_client: httpx2.AsyncClient | None = None

    def _get_base_url(self) -> str:
        """Get the base URL for API calls."""
        if self._discovery:
            return self._discovery.url
        return self._config.model_registry_url

    def _get_auth_headers(self) -> dict[str, str]:
        """Get authentication headers based on config and discovery.

        Returns:
            Dict of headers to include in requests.
        """
        requires_auth_override = self._discovery.requires_auth if self._discovery else False
        return build_auth_headers(self._config, requires_auth_override=requires_auth_override)

    async def _get_client(self) -> httpx2.AsyncClient:
        """Get or create HTTP client with appropriate auth and SSL settings."""
        if self._http_client is None:
            headers = self._get_auth_headers()
            base_url = self._get_base_url()
            verify = get_tls_verify(self._config, base_url)

            self._http_client = httpx2.AsyncClient(
                base_url=base_url,
                timeout=self._config.model_registry_timeout,
                headers=headers,
                verify=verify,
            )
        return self._http_client

    async def close(self) -> None:
        """Close HTTP client."""
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None

    async def probe_availability(self) -> bool:
        """Test if the Model Catalog API is available.

        Returns:
            True if the API responds successfully, False otherwise.
        """
        client = await self._get_client()
        try:
            response = await client.get(
                "/api/model_catalog/v1alpha1/models",
                params={"pageSize": 1},
            )
            return response.status_code == 200
        except Exception as e:
            logger.debug(f"Model Catalog probe failed: {e}")
            return False

    async def list_models(
        self,
        page_size: int = 50,
        source_label: str | None = None,
    ) -> list[CatalogModel]:
        """List all models in the catalog.

        Automatically paginates through all pages using the API's
        nextPageToken mechanism.

        Args:
            page_size: Number of models to fetch per API page.
            source_label: Optional source label filter (e.g., 'Red Hat AI validated').

        Returns:
            List of all catalog models matching the filter.

        Raises:
            ModelRegistryError: If the API request fails.
            ModelRegistryConnectionError: If connection fails.
        """
        all_models: list[CatalogModel] = []
        next_page_token: str | None = None
        seen_tokens: set[str] = set()

        while True:
            models, next_page_token = await self._list_models_page(
                page_size=page_size,
                page_token=next_page_token,
                source_label=source_label,
            )
            all_models.extend(models)
            if not next_page_token:
                break
            if next_page_token in seen_tokens:
                raise ModelRegistryError("Model Catalog returned a repeated nextPageToken")
            seen_tokens.add(next_page_token)

        return all_models

    async def _list_models_page(
        self,
        page_size: int = 50,
        page_token: str | None = None,
        source_label: str | None = None,
    ) -> tuple[list[CatalogModel], str | None]:
        """Fetch a single page of models from the catalog API.

        Args:
            page_size: Number of models to request per page.
            page_token: Token for the next page (from previous response).
            source_label: Optional source label filter.

        Returns:
            Tuple of (models, next_page_token). next_page_token is None
            on the last page.

        Raises:
            ModelRegistryError: If the API request fails.
            ModelRegistryConnectionError: If connection fails.
        """
        client = await self._get_client()
        params: dict[str, str | int] = {"pageSize": page_size}
        if page_token:
            params["nextPageToken"] = page_token
        if source_label:
            params["sourceLabel"] = source_label

        try:
            response = await client.get(
                "/api/model_catalog/v1alpha1/models",
                params=params,
            )
            response.raise_for_status()
            data = response.json()

            models = []
            for item in data.get("models", data.get("items", [])):
                models.append(self._parse_catalog_model(item))

            next_token = data.get("nextPageToken") or None
            return models, next_token

        except httpx2.ConnectError as e:
            raise ModelRegistryConnectionError(
                _format_connection_error(self._get_base_url(), e)
            ) from e
        except httpx2.TimeoutException as e:
            raise ModelRegistryConnectionError(
                f"Timeout connecting to Model Catalog at {self._get_base_url()}: {e}"
            ) from e
        except httpx2.HTTPStatusError as e:
            raise ModelRegistryError(f"Failed to list catalog models: {e}") from e

    async def get_sources(self) -> list[CatalogSource]:
        """List available sources in the catalog.

        Sources are categories or providers of models, such as
        'Red Hat AI validated' or 'Community'.

        Returns:
            List of catalog sources.

        Raises:
            ModelRegistryError: If the API request fails.
            ModelRegistryConnectionError: If connection fails.
        """
        client = await self._get_client()

        try:
            response = await client.get("/api/model_catalog/v1alpha1/sources")
            response.raise_for_status()
            data = response.json()

            sources = []
            for item in data.get("sources", data.get("items", [])):
                sources.append(self._parse_catalog_source(item))
            return sources

        except httpx2.ConnectError as e:
            raise ModelRegistryConnectionError(
                _format_connection_error(self._get_base_url(), e)
            ) from e
        except httpx2.TimeoutException as e:
            raise ModelRegistryConnectionError(
                f"Timeout connecting to Model Catalog at {self._get_base_url()}: {e}"
            ) from e
        except httpx2.HTTPStatusError as e:
            raise ModelRegistryError(f"Failed to list catalog sources: {e}") from e

    async def _get_raw_model_artifacts(
        self,
        source: str,
        model_name: str,
    ) -> list[dict[str, Any]]:
        """Fetch all raw artifact dicts for a model, paginating via nextPageToken.

        Args:
            source: Source label (e.g., 'rhoai' or the source name).
            model_name: Name of the model.

        Returns:
            List of raw artifact payloads (unparsed dicts).

        Raises:
            ModelNotFoundError: If the model doesn't exist.
            ModelRegistryError: If the API request fails.
            ModelRegistryConnectionError: If connection fails.
        """
        client = await self._get_client()
        encoded_source = quote(source, safe="")
        encoded_name = quote(model_name, safe="")
        url = (
            f"/api/model_catalog/v1alpha1/sources/{encoded_source}/models/{encoded_name}/artifacts"
        )

        all_items: list[dict[str, Any]] = []
        next_token: str | None = None
        seen_tokens: set[str] = set()

        while True:
            params: dict[str, str | int] = {"pageSize": _ARTIFACT_PAGE_SIZE}
            if next_token:
                params["nextPageToken"] = next_token
            try:
                response = await client.get(url, params=params)
                if response.status_code == 404:
                    raise ModelNotFoundError(f"Model not found: {source}/{model_name}")
                response.raise_for_status()
                data = response.json()
            except httpx2.ConnectError as e:
                raise ModelRegistryConnectionError(
                    _format_connection_error(self._get_base_url(), e)
                ) from e
            except httpx2.TimeoutException as e:
                raise ModelRegistryConnectionError(
                    f"Timeout connecting to Model Catalog at {self._get_base_url()}: {e}"
                ) from e
            except httpx2.HTTPStatusError as e:
                raise ModelRegistryError(f"Failed to get model artifacts: {e}") from e

            all_items.extend(data.get("artifacts", data.get("items", [])))
            next_token = data.get("nextPageToken") or None
            if not next_token:
                break
            if next_token in seen_tokens:
                raise ModelRegistryError("Model Catalog returned a repeated nextPageToken")
            seen_tokens.add(next_token)

        return all_items

    async def get_model_artifacts(
        self,
        source: str,
        model_name: str,
    ) -> list[CatalogModelArtifact]:
        """Get model artifacts (storage URIs) for a specific model.

        Metrics artifacts are excluded — this API returns only artifacts
        that carry a model payload. Artifacts without an explicit
        artifactType are treated as model artifacts for backward
        compatibility with older API shapes.

        Args:
            source: Source label (e.g., 'rhoai' or the source name).
            model_name: Name of the model.

        Returns:
            List of model artifacts with storage URIs.

        Raises:
            ModelNotFoundError: If the model doesn't exist.
            ModelRegistryError: If the API request fails.
            ModelRegistryConnectionError: If connection fails.
        """
        raw_artifacts = await self._get_raw_model_artifacts(source, model_name)
        return [
            self._parse_catalog_artifact(item)
            for item in raw_artifacts
            if item.get("artifactType") != "metrics-artifact"
        ]

    async def get_model_perf_artifacts(self, model_name: str) -> list[CatalogPerfArtifact]:
        """Get performance-metrics artifacts (structured benchmark rows) for a model.

        Each row is one benchmarked (model, hardware, config) triple with
        latency/throughput percentiles and the validated vLLM serving args.

        Args:
            model_name: Name of the model (e.g., 'RedHatAI/gemma-4-26B-A4B-it').

        Returns:
            List of parsed perf artifacts; empty when the model is unknown
            or has no performance-metrics artifacts.

        Raises:
            ModelRegistryError: If the API request fails.
            ModelRegistryConnectionError: If connection fails.
        """
        model = await self._find_model(model_name)
        if model is None:
            return []
        source = model.source_id or _DEFAULT_SOURCE_ID
        raw_artifacts = await self._get_raw_model_artifacts(source, model_name)
        return [
            self._parse_perf_artifact(item)
            for item in raw_artifacts
            if item.get("artifactType") == "metrics-artifact"
            and item.get("metricsType") == "performance-metrics"
        ]

    async def get_model_deployment_config(
        self,
        model_name: str,
        hardware: str | None = None,
    ) -> CatalogDeploymentConfig | None:
        """Get deployment-relevant data for a catalog model.

        Aggregates model-level customProperties (size, min_vram_gb,
        tensor_type, validated_on, variant_group_id) with the validated
        serving args (vllm_args, server_image, max_model_len) from the
        model's performance-metrics artifacts.

        Args:
            model_name: Name of the model (e.g., 'RedHatAI/gemma-4-26B-A4B-it').
            hardware: Optional hardware type filter (e.g., 'H100') — selects
                which perf row supplies vllm_args/server_image. Defaults to
                the first row when not given or no row matches.

        Returns:
            CatalogDeploymentConfig for the model, or None when the model
            is not in the catalog (callers fall back to heuristics).
            Sparse models yield a config with per-field None values.

        Raises:
            ModelNotFoundError: If the model exists but artifacts 404.
            ModelRegistryError: If the API request fails.
            ModelRegistryConnectionError: If connection fails.
        """
        model = await self._find_model(model_name)
        if model is None:
            return None

        source = model.source_id or _DEFAULT_SOURCE_ID
        raw_artifacts = await self._get_raw_model_artifacts(source, model_name)

        storage_uri: str | None = None
        perf_rows: list[CatalogPerfArtifact] = []
        for item in raw_artifacts:
            artifact_type = item.get("artifactType")
            metrics_type = item.get("metricsType")
            if artifact_type == "metrics-artifact" and metrics_type == "performance-metrics":
                perf_rows.append(self._parse_perf_artifact(item))
            elif storage_uri is None and artifact_type != "metrics-artifact" and item.get("uri"):
                storage_uri = item.get("uri")

        selected: CatalogPerfArtifact | None = None
        if hardware is not None:
            selected = next((row for row in perf_rows if row.hardware_type == hardware), None)
        if selected is None and perf_rows:
            selected = perf_rows[0]

        props = model.custom_properties
        return CatalogDeploymentConfig(
            model_name=model_name,
            storage_uri=storage_uri,
            size=_prop_str_opt(props, "size") or model.size,
            tensor_type=_prop_str_opt(props, "tensor_type"),
            min_vram_gb=_prop_float_opt(props, "min_vram_gb"),
            variant_group_id=_prop_str_opt(props, "variant_group_id"),
            validated_on=_parse_validated_on(_prop_str(props, "validated_on")),
            tasks=model.tasks,
            validated_tasks=model.validated_tasks,
            vllm_args=selected.vllm_args if selected else None,
            max_model_len=selected.max_model_len if selected else None,
            server_image=selected.server_image if selected else None,
            perf_artifacts=perf_rows,
        )

    async def _find_model(self, model_name: str) -> CatalogModel | None:
        """Find a catalog model by exact name."""
        models = await self.list_models()
        return next((m for m in models if m.name == model_name), None)

    def _parse_perf_artifact(self, data: dict[str, Any]) -> CatalogPerfArtifact:
        """Parse a performance-metrics artifact payload into CatalogPerfArtifact."""
        props = data.get("customProperties", {}) or {}
        vllm_args, max_model_len = _parse_vllm_args(_prop_str(props, "inference_command"))
        server_image, entrypoint = _parse_model_container(_prop_str(props, "model_container"))

        percentiles: dict[str, float | None] = {}
        for prefix in ("ttft", "itl", "e2e", "tps"):
            for suffix in ("mean", "p90", "p95", "p99"):
                percentiles[f"{prefix}_{suffix}"] = _prop_float_opt(props, f"{prefix}_{suffix}")

        return CatalogPerfArtifact(
            model_id=_prop_str(props, "model_id"),
            hardware_type=_prop_str(props, "hardware_type"),
            hardware_count=_prop_int(props, "hardware_count"),
            hardware_configuration=_prop_str_opt(props, "hardware_configuration"),
            framework_type=_prop_str_opt(props, "framework_type"),
            framework_version=_prop_str_opt(props, "framework_version"),
            mean_input_tokens=_prop_float_opt(props, "mean_input_tokens"),
            mean_output_tokens=_prop_float_opt(props, "mean_output_tokens"),
            requests_per_second=_prop_float_opt(props, "requests_per_second"),
            use_case=_prop_str_opt(props, "use_case"),
            deployment_type=_prop_str_opt(props, "deployment_type"),
            scenario_id=_prop_str_opt(props, "scenario_id"),
            config_id=_prop_str_opt(props, "config_id"),
            cold_start_time_to_load_seconds=_prop_float_opt(
                props, "cold_start_time_to_load_seconds"
            ),
            vllm_args=vllm_args or None,
            max_model_len=max_model_len,
            server_image=server_image,
            entrypoint=entrypoint,
            **percentiles,
        )

    def _parse_catalog_model(self, data: dict[str, Any]) -> CatalogModel:
        """Parse a catalog model from API response."""
        # Handle artifacts if present
        artifacts = []
        for artifact_data in data.get("artifacts", []):
            artifacts.append(self._parse_catalog_artifact(artifact_data))

        # Extract size from customProperties if not at top level
        size = data.get("size")
        if not size:
            custom_props = data.get("customProperties", {})
            size_prop = custom_props.get("size", {})
            if isinstance(size_prop, dict):
                size = size_prop.get("string_value")

        return CatalogModel(
            name=data.get("name", ""),
            description=data.get("description"),
            provider=data.get("provider"),
            source_id=data.get("sourceId", data.get("source_id", "")),
            source_label=data.get("sourceLabel", data.get("source_label", "")),
            task_type=data.get("taskType", data.get("task_type")),
            tags=data.get("tags", []),
            size=size,
            license=data.get("license"),
            artifacts=artifacts,
            long_description=data.get("longDescription", data.get("long_description")),
            readme=data.get("readme"),
            tasks=data.get("tasks", []) or [],
            validated_tasks=data.get("validatedTasks", data.get("validated_tasks", [])) or [],
            custom_properties=data.get("customProperties", {}) or {},
        )

    def _parse_catalog_source(self, data: dict[str, Any]) -> CatalogSource:
        """Parse a catalog source from API response."""
        # The API returns 'id' as the source identifier for API calls
        # and 'name' as the display name, with optional 'labels' array
        labels = data.get("labels", [])
        label = labels[0] if labels else data.get("label", data.get("name", ""))
        return CatalogSource(
            id=data.get("id", ""),
            name=data.get("name", ""),
            label=label,
            model_count=data.get("modelCount", data.get("model_count", 0)),
            description=data.get("description"),
        )

    def _parse_catalog_artifact(self, data: dict[str, Any]) -> CatalogModelArtifact:
        """Parse a catalog artifact from API response."""
        return CatalogModelArtifact(
            uri=data.get("uri", ""),
            format=data.get("format"),
            size=data.get("size"),
            quantization=data.get("quantization"),
        )

    async def __aenter__(self) -> ModelCatalogClient:
        """Async context manager entry."""
        return self

    async def __aexit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        """Async context manager exit."""
        await self.close()
