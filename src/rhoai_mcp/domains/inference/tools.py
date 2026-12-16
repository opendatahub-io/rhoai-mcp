"""MCP Tools for Model Serving (InferenceService) operations."""

import logging
import math
import re
import shlex
from typing import TYPE_CHECKING, Any

from mcp.server.mcpserver import Context, MCPServer

from rhoai_mcp.domains.inference.client import InferenceClient
from rhoai_mcp.domains.inference.models import InferenceServiceCreate
from rhoai_mcp.utils.errors import NotManagedByMCPError
from rhoai_mcp.utils.response import (
    PaginatedResponse,
    ResponseBuilder,
    Verbosity,
    paginate,
)

if TYPE_CHECKING:
    from rhoai_mcp.config import RHOAIConfig
    from rhoai_mcp.server import RHOAIServer

logger = logging.getLogger(__name__)


async def _resolve_catalog_storage_uri(
    config: "RHOAIConfig", k8s: Any, model_id: str
) -> str | None:
    """Try to resolve a model's storage URI from the Model Catalog.

    Looks up the model by name in the catalog and returns the URI of its
    first artifact if found. Performs discovery if the catalog hasn't been
    probed yet.

    Args:
        config: Server configuration with model registry settings.
        k8s: K8s client for discovery.
        model_id: Model identifier (e.g., "ibm-granite/granite-3.1-8b-instruct").

    Returns:
        The artifact URI if found, or None.
    """
    if not config.model_registry_enabled:
        return None

    try:
        from rhoai_mcp.domains.model_registry.catalog_client import ModelCatalogClient
        from rhoai_mcp.domains.model_registry.discovery import (
            ModelRegistryDiscovery,
            probe_api_type,
        )
        from rhoai_mcp.domains.model_registry.tools import (
            _cached_api_type,
            _cached_discovery_url,
            _create_cached_catalog_discovery,
        )

        api_type = _cached_api_type
        url = _cached_discovery_url

        # If cache isn't populated, run discovery
        if api_type is None or url is None:
            import rhoai_mcp.domains.model_registry.tools as mr_tools
            from rhoai_mcp.config import ModelRegistryDiscoveryMode

            url = config.model_registry_url
            requires_auth = False

            if config.model_registry_discovery_mode == ModelRegistryDiscoveryMode.AUTO:
                discovery = ModelRegistryDiscovery(k8s)
                result = await discovery.discover_with_port_forward(fallback_url=url)
                if result:
                    url = result.url
                    requires_auth = result.requires_auth
                    if result.api_type != "unknown":
                        api_type = result.api_type

            if not api_type or api_type == "unknown":
                api_type = await probe_api_type(url, config, requires_auth)

            # Populate the cache so subsequent calls are fast
            if api_type != "unknown" and url:
                mr_tools._cached_api_type = api_type
                mr_tools._cached_discovery_url = url
                mr_tools._cached_requires_auth = requires_auth

        if api_type != "model_catalog" or not url:
            return None

        discovery_result = _create_cached_catalog_discovery(url)

        async with ModelCatalogClient(config, discovery_result) as client:
            models = await client.list_models()
            for model in models:
                if model.name == model_id and model.artifacts:
                    return model.artifacts[0].uri

            # If no match by exact name, try getting artifacts via source lookup
            for model in models:
                if model.name == model_id and model.source_id:
                    artifacts = await client.get_model_artifacts(model.source_id, model_id)
                    if artifacts:
                        return artifacts[0].uri
    except Exception as e:
        logger.warning(
            "Could not resolve storage_uri from catalog for model '%s': %s",
            model_id,
            e,
        )

    return None


async def _get_catalog_deployment_config(
    config: "RHOAIConfig", k8s: Any, model_id: str, hardware: str | None = None
) -> Any:
    """Best-effort Model Catalog deployment-config lookup for a model.

    Wraps discovery, API-type probing, and
    ModelCatalogClient.get_model_deployment_config(). Returns the
    CatalogDeploymentConfig when the model is in the catalog, or None in
    every other case (catalog disabled, non-catalog API, model unknown,
    transient failure) so callers fall back to heuristics.

    Args:
        config: Server configuration with model registry settings.
        k8s: K8s client for discovery.
        model_id: Model identifier (e.g., "RedHatAI/gemma-4-26B-A4B-it").
        hardware: Optional hardware filter selecting which perf row
            supplies the validated vLLM args (e.g., "H100").

    Returns:
        CatalogDeploymentConfig or None.
    """
    if not config.model_registry_enabled:
        return None

    try:
        import rhoai_mcp.domains.model_registry.tools as mr_tools
        from rhoai_mcp.config import ModelRegistryDiscoveryMode
        from rhoai_mcp.domains.model_registry.catalog_client import ModelCatalogClient
        from rhoai_mcp.domains.model_registry.discovery import (
            ModelRegistryDiscovery,
            probe_api_type,
        )
        from rhoai_mcp.domains.model_registry.tools import (
            _cached_api_type,
            _cached_discovery_url,
            _create_cached_catalog_discovery,
        )

        api_type = _cached_api_type
        url = _cached_discovery_url
        requires_auth = False

        # If cache isn't populated, run discovery (same flow as
        # _resolve_catalog_storage_uri, whose cache this shares)
        if api_type is None or url is None:
            url = config.model_registry_url

            if config.model_registry_discovery_mode == ModelRegistryDiscoveryMode.AUTO:
                discovery = ModelRegistryDiscovery(k8s)
                result = await discovery.discover_with_port_forward(fallback_url=url)
                if result:
                    url = result.url
                    requires_auth = result.requires_auth
                    if result.api_type != "unknown":
                        api_type = result.api_type

            if not api_type or api_type == "unknown":
                api_type = await probe_api_type(url, config, requires_auth)

            # Populate the cache so subsequent calls are fast
            if api_type not in (None, "unknown") and url:
                mr_tools._cached_api_type = api_type
                mr_tools._cached_discovery_url = url
                mr_tools._cached_requires_auth = requires_auth

        if api_type != "model_catalog" or not url:
            return None

        discovery_result = _create_cached_catalog_discovery(url)

        async with ModelCatalogClient(config, discovery_result) as client:
            return await client.get_model_deployment_config(model_id, hardware=hardware)
    except Exception as e:
        logger.warning(
            "Could not resolve catalog deployment config for model '%s': %s",
            model_id,
            e,
        )
        return None


def _extract_oci_registry(uri: str) -> str | None:
    """Extract the registry hostname from an OCI or docker URI.

    Args:
        uri: URI like "oci://quay.io/org/image:tag" or "docker://registry.redhat.io/image:tag".

    Returns:
        Registry hostname (e.g., "quay.io", "localhost:5000") or None if unparseable.
    """
    # Strip scheme
    for prefix in ("oci://", "docker://"):
        if uri.startswith(prefix):
            uri = uri[len(prefix) :]
            break

    # First path component is the registry host (possibly with port)
    parts = uri.split("/")
    if not parts or not parts[0]:
        return None
    host = parts[0]
    # Accept hostnames with a dot (quay.io), a port suffix (localhost:5000), or "localhost"
    # A colon followed by digits indicates a port; colon with non-digits is a tag (image:latest)
    has_port = ":" in host and host.split(":")[-1].isdigit()
    if "." in host or has_port or host == "localhost":
        return host
    return None


def _check_pull_secrets(k8s: Any, namespace: str, registry: str, warnings: list[str]) -> None:
    """Check if a namespace has pull secrets for an OCI registry.

    Checks the default service account's imagePullSecrets. If none are
    configured, adds a warning with remediation instructions.
    """
    try:
        sa = k8s.core_v1.read_namespaced_service_account(name="default", namespace=namespace)
        pull_secrets = sa.image_pull_secrets or []
        if not pull_secrets:
            safe_registry = shlex.quote(registry)
            safe_namespace = shlex.quote(namespace)
            warnings.append(
                f"No image pull secrets configured in namespace '{namespace}' for "
                f"registry '{registry}'. Create a pull secret and link it to the "
                f"default service account: "
                f"oc create secret docker-registry <secret-name> "
                f"--docker-server={safe_registry} --docker-username=<user> "
                f"--docker-password=<token> -n {safe_namespace} && "
                f"oc secrets link default <secret-name> --for=pull -n {safe_namespace}"
            )
    except Exception as e:
        logger.warning("Could not check pull secrets for %s: %s", namespace, e)
        warnings.append(
            f"Could not verify pull secrets for registry '{registry}' in "
            f"namespace '{namespace}': {e}"
        )


# Model size estimates by parameter count (in billions)
MODEL_SIZE_ESTIMATES: dict[tuple[int, int], int] = {
    (0, 1): 2,  # < 1B params -> ~2GB
    (1, 3): 6,  # 1-3B params -> ~6GB
    (3, 7): 14,  # 3-7B params -> ~14GB
    (7, 13): 26,  # 7-13B params -> ~26GB
    (13, 30): 60,  # 13-30B params -> ~60GB
    (30, 70): 140,  # 30-70B params -> ~140GB
    (70, 200): 400,  # 70-200B params -> ~400GB
}


def register_tools(mcp: MCPServer, server: "RHOAIServer") -> None:
    """Register model serving tools with the MCP server."""

    @mcp.tool()
    def list_inference_services(
        namespace: str,
        limit: int | None = None,
        offset: int = 0,
        verbosity: str = "standard",
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """List deployed models in a Data Science Project with pagination.

        Returns InferenceService resources representing deployed models
        that can serve predictions.

        Args:
            namespace: The project (namespace) name.
            limit: Maximum number of items to return (None for all).
            offset: Starting offset for pagination (default: 0).
            verbosity: Response detail level - "minimal", "standard", or "full".
                Use "minimal" for quick status checks.

        Returns:
            Paginated list of deployed models with metadata.
        """
        client = InferenceClient(server.get_k8s(ctx))
        all_items = client.list_inference_services(namespace)

        # Apply config limits
        effective_limit = limit
        if effective_limit is not None:
            effective_limit = min(effective_limit, server.config.max_list_limit)
        elif server.config.default_list_limit is not None:
            effective_limit = server.config.default_list_limit

        # Paginate
        paginated, total = paginate(all_items, offset, effective_limit)

        # Format with verbosity
        v = Verbosity.from_str(verbosity)
        items = [ResponseBuilder.inference_service_list_item(isvc, v) for isvc in paginated]

        return PaginatedResponse.build(items, total, offset, effective_limit)

    @mcp.tool()
    def get_inference_service(
        name: str,
        namespace: str,
        verbosity: str = "full",
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Get detailed information about a deployed model.

        Args:
            name: The InferenceService name.
            namespace: The project (namespace) name.
            verbosity: Response detail level - "minimal", "standard", or "full".
                Use "minimal" for quick status checks.

        Returns:
            Model deployment information at the requested verbosity level.
        """
        client = InferenceClient(server.get_k8s(ctx))
        isvc = client.get_inference_service(name, namespace)

        v = Verbosity.from_str(verbosity)
        return ResponseBuilder.inference_service_detail(isvc, v)

    @mcp.tool()
    def deploy_model(
        name: str,
        namespace: str,
        runtime: str,
        model_format: str,
        storage_uri: str,
        display_name: str | None = None,
        min_replicas: int = 1,
        max_replicas: int = 1,
        cpu_request: str = "1",
        cpu_limit: str = "2",
        memory_request: str = "4Gi",
        memory_limit: str = "8Gi",
        gpu_count: int = 0,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Deploy a model as an InferenceService.

        Creates a KServe InferenceService to serve model predictions.

        Args:
            name: Deployment name (must be DNS-compatible).
            namespace: Project (namespace) name.
            runtime: Serving runtime to use (use list_serving_runtimes to see options).
            model_format: Model format (onnx, pytorch, tensorflow, sklearn, etc.).
            storage_uri: Model location (s3://bucket/path or pvc://pvc-name/path).
            display_name: Human-readable display name.
            min_replicas: Minimum number of replicas (0 for scale-to-zero).
            max_replicas: Maximum number of replicas.
            cpu_request: CPU request per replica.
            cpu_limit: CPU limit per replica.
            memory_request: Memory request per replica.
            memory_limit: Memory limit per replica.
            gpu_count: Number of GPUs per replica.

        Returns:
            Created InferenceService information.
        """
        # Check if operation is allowed
        allowed, reason = server.config.is_operation_allowed("create")
        if not allowed:
            return {"error": reason}

        client = InferenceClient(server.get_k8s(ctx))
        request = InferenceServiceCreate(
            name=name,
            namespace=namespace,
            display_name=display_name,
            runtime=runtime,
            model_format=model_format,
            storage_uri=storage_uri,
            min_replicas=min_replicas,
            max_replicas=max_replicas,
            cpu_request=cpu_request,
            cpu_limit=cpu_limit,
            memory_request=memory_request,
            memory_limit=memory_limit,
            gpu_count=gpu_count,
        )
        isvc = client.deploy_model(request)

        return {
            "name": isvc.metadata.name,
            "namespace": isvc.metadata.namespace,
            "status": isvc.status.value,
            "message": f"Model '{name}' deployment initiated. It may take a few minutes to become ready.",
            "_source": isvc.metadata.to_source_dict(),
        }

    @mcp.tool()
    def delete_inference_service(
        name: str,
        namespace: str,
        confirm: bool = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Delete a deployed model.

        Args:
            name: The InferenceService name.
            namespace: The project (namespace) name.
            confirm: Must be True to actually delete.

        Returns:
            Confirmation of deletion.
        """
        if server.config.read_only_mode:
            return {"error": "Read-only mode is enabled"}

        if not confirm:
            return {
                "error": "Deletion not confirmed",
                "message": f"To delete model deployment '{name}', set confirm=True.",
            }

        client = InferenceClient(server.get_k8s(ctx))
        try:
            client.delete_inference_service(name, namespace)
        except NotManagedByMCPError as e:
            return {"error": str(e)}

        return {
            "name": name,
            "namespace": namespace,
            "deleted": True,
            "message": f"Model deployment '{name}' deleted",
            "_source": {
                "kind": "InferenceService",
                "api_version": "serving.kserve.io/v1beta1",
                "name": name,
                "namespace": namespace,
                "uid": None,
            },
        }

    @mcp.tool()
    def list_serving_runtimes(
        namespace: str,
        include_templates: bool = True,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """List available model serving runtimes.

        Serving runtimes define the model server that will be used to serve
        predictions (e.g., OpenVINO, vLLM, TGIS, etc.).

        This includes both:
        - Existing ServingRuntimes in the namespace
        - Available templates from the platform that can be instantiated

        Args:
            namespace: The project (namespace) name.
            include_templates: Include available runtime templates from the
                platform namespace (default: True).

        Returns:
            List of available serving runtimes with supported model formats.
            Runtimes from templates will have 'requires_instantiation: true'.
        """
        client = InferenceClient(server.get_k8s(ctx))
        runtimes = client.list_serving_runtimes(namespace, include_templates)

        # Separate existing and template-based runtimes for clarity
        existing = [r for r in runtimes if r.get("source") == "namespace"]
        from_templates = [r for r in runtimes if r.get("source") == "template"]

        return {
            "result": runtimes,
            "existing_count": len(existing),
            "template_count": len(from_templates),
            "note": (
                "Runtimes with 'requires_instantiation: true' must be created "
                "using create_serving_runtime before use."
                if from_templates
                else None
            ),
        }

    @mcp.tool()
    def create_serving_runtime(
        namespace: str,
        template_name: str,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Create a serving runtime from a platform template.

        Instantiates a serving runtime template (e.g., vLLM, TGIS) from the
        platform namespace into the target project namespace.

        Use list_serving_runtimes to see available templates
        (those with 'requires_instantiation: true').

        Args:
            namespace: The project (namespace) where the runtime will be created.
            template_name: Name of the template to instantiate
                (e.g., 'vllm-cuda-runtime-template').

        Returns:
            Information about the created ServingRuntime.
        """
        # Check if operation is allowed
        allowed, reason = server.config.is_operation_allowed("create")
        if not allowed:
            return {"error": reason}

        client = InferenceClient(server.get_k8s(ctx))
        try:
            result = client.instantiate_serving_runtime_template(
                template_name=template_name,
                target_namespace=namespace,
            )
            return {
                "success": True,
                "runtime_name": result["runtime"]["name"],
                "display_name": result["runtime"]["display_name"],
                "supported_formats": result["runtime"]["supported_formats"],
                "namespace": namespace,
                "message": (
                    f"ServingRuntime '{result['runtime']['name']}' created from "
                    f"template '{template_name}'. You can now use this runtime "
                    "to deploy models."
                ),
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "template_name": template_name,
                "namespace": namespace,
            }

    @mcp.tool()
    def get_model_endpoint(name: str, namespace: str, ctx: Context | None = None) -> dict[str, Any]:
        """Get the inference endpoint URL for a deployed model.

        Returns the URL that can be used to send prediction requests
        to the model.

        Args:
            name: The InferenceService name.
            namespace: The project (namespace) name.

        Returns:
            Model endpoint information including URL and status.
        """
        client = InferenceClient(server.get_k8s(ctx))
        result = client.get_model_endpoint(name, namespace)

        if result["status"] == "Ready":
            result["message"] = "Model is ready to accept prediction requests"
        else:
            result["message"] = f"Model is {result['status']} - endpoint may not be available"

        return result

    @mcp.tool()
    async def prepare_model_deployment(
        namespace: str,
        model_id: str,
        storage_uri: str | None = None,
        model_format: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Complete pre-flight preparation for model deployment in one call.

        This composite tool combines runtime discovery, compatibility checking,
        resource estimation, and storage validation. Use this before calling
        deploy_model() to ensure everything is ready.

        If storage_uri is not provided, attempts to resolve it automatically
        from the Model Catalog (when available).

        Args:
            namespace: The project (namespace) name.
            model_id: Model identifier (e.g., "meta-llama/Llama-2-7b-hf").
            storage_uri: Model location (s3://, pvc://, or oci://). If not provided,
                will attempt to look up from the Model Catalog.
            model_format: Model format. Auto-detected from model_id if None.

        Returns:
            Complete preparation result with:
            - ready: Whether deployment can proceed
            - issues: List of problems found
            - model_info: Model format and size estimates
            - recommended_runtime: Runtime to use
            - resource_requirements: GPU/memory requirements
            - storage_valid: Whether storage is accessible
            - suggested_deploy_params: Parameters for deploy_model() call
        """
        issues: list[str] = []
        warnings: list[str] = []

        # Step 1: Estimate model info
        model_info = _estimate_model_info(model_id)
        if model_format:
            model_info["format"] = model_format
        else:
            model_format = model_info.get("format", "pytorch")

        # Step 1b: Catalog deployment config — overrides heuristics when present
        catalog_config = await _get_catalog_deployment_config(
            server.config, server.get_k8s(ctx), model_id
        )
        if catalog_config:
            if catalog_config.size:
                size_match = re.search(r"([\d.]+)\s*[Bb]\b", catalog_config.size)
                if size_match:
                    model_info["params_billion"] = float(size_match.group(1))
            if catalog_config.tasks:
                model_info["is_llm"] = any(
                    t in ("text-generation", "text-to-text") for t in catalog_config.tasks
                )

        # Step 2: Get available runtimes (including templates)
        client = InferenceClient(server.get_k8s(ctx))
        runtimes = client.list_serving_runtimes(namespace, include_templates=True)

        if not runtimes:
            issues.append("No serving runtimes available in namespace or platform")

        # Step 3: Find compatible runtime
        recommended_runtime = None
        recommended_runtime_info: dict[str, Any] | None = None
        compatible_runtimes: list[str] = []
        requires_instantiation = False
        template_to_instantiate: str | None = None

        for runtime in runtimes:
            supported = runtime.get("supported_formats", [])
            # Check format compatibility
            if model_format.lower() in [f.lower() for f in supported]:
                compatible_runtimes.append(runtime["name"])
                if recommended_runtime is None:
                    recommended_runtime = runtime["name"]
                    recommended_runtime_info = runtime
            # Check for LLM-specific runtimes (only if they also support the format)
            is_llm_runtime = "vllm" in runtime["name"].lower() or "tgis" in runtime["name"].lower()
            if (
                is_llm_runtime
                and model_info.get("is_llm")
                and runtime["name"] in compatible_runtimes
            ):
                recommended_runtime = runtime["name"]
                recommended_runtime_info = runtime

        # Check if the recommended runtime needs to be instantiated from a template
        if recommended_runtime_info and recommended_runtime_info.get("requires_instantiation"):
            requires_instantiation = True
            template_to_instantiate = recommended_runtime_info.get("template_name")
            warnings.append(
                f"Runtime '{recommended_runtime}' must be created first using "
                f"create_serving_runtime(namespace='{namespace}', "
                f"template_name='{template_to_instantiate}')"
            )

        if not compatible_runtimes:
            issues.append(f"No runtime supports format '{model_format}'")
            if runtimes:
                all_formats = set()
                for rt in runtimes:
                    all_formats.update(rt.get("supported_formats", []))
                warnings.append(f"Available formats: {', '.join(all_formats)}")

        # Step 4: Resource estimation
        resource_requirements = _estimate_serving_resources(model_info)
        # Catalog VRAM is measured, not estimated: use it in preference to the
        # size-table heuristic (Story 4, RHAI-150851)
        if catalog_config and catalog_config.min_vram_gb:
            resource_requirements["min_gpu_memory_gb"] = int(catalog_config.min_vram_gb)
            resource_requirements["gpu"] = max(
                1,
                math.ceil(catalog_config.min_vram_gb / 80),  # H100-class VRAM baseline
            )

        # Step 5: Check GPU availability
        try:
            from rhoai_mcp.domains.cluster.client import ClusterClient

            cluster_resources = ClusterClient(server.get_k8s(ctx)).get_cluster_resources()
            if cluster_resources.gpu_info:
                if cluster_resources.gpu_info.available < resource_requirements.get("gpu", 0):
                    warnings.append(
                        f"Insufficient GPUs: {cluster_resources.gpu_info.available} available, "
                        f"{resource_requirements.get('gpu', 0)} recommended"
                    )
            elif resource_requirements.get("gpu", 0) > 0:
                issues.append("Model requires GPU but no GPUs available in cluster")
        except Exception as e:
            warnings.append(f"Could not check GPU availability: {type(e).__name__}")

        # Step 6: Resolve storage_uri from the catalog config (same fetch as
        # step 1b) or the legacy URI-only lookup when no config was found
        if not storage_uri and catalog_config:
            storage_uri = catalog_config.storage_uri

        # Step 7: Validate storage if provided
        storage_valid = True
        if storage_uri:
            if storage_uri.startswith("pvc://"):
                from rhoai_mcp.utils.errors import NotFoundError

                pvc_name = storage_uri.replace("pvc://", "").split("/")[0]
                try:
                    pvc = server.get_k8s(ctx).get_pvc(pvc_name, namespace)
                    pvc_phase = pvc.status.phase if pvc.status else "Unknown"
                    if pvc_phase != "Bound":
                        issues.append(f"PVC '{pvc_name}' is not bound (status: {pvc_phase})")
                        storage_valid = False
                except NotFoundError:
                    issues.append(f"PVC '{pvc_name}' not found")
                    storage_valid = False
            elif storage_uri.startswith("s3://"):
                # S3 validation would require checking data connections
                warnings.append("Ensure S3 credentials are configured via data connection")
            elif storage_uri.startswith("oci://") or storage_uri.startswith("docker://"):
                registry = _extract_oci_registry(storage_uri)
                if registry:
                    _check_pull_secrets(server.get_k8s(ctx), namespace, registry, warnings)
                else:
                    issues.append(
                        f"Could not determine OCI registry from storage_uri: {storage_uri}"
                    )
                    storage_valid = False
        else:
            warnings.append("No storage_uri provided - you'll need to specify model location")

        # Build suggested parameters
        suggested_params: dict[str, Any] = {
            "name": _generate_deployment_name(model_id),
            "namespace": namespace,
            "runtime": recommended_runtime,
            "model_format": model_format,
            "storage_uri": storage_uri,
            "min_replicas": 1,
            "max_replicas": 1,
            "gpu_count": resource_requirements.get("gpu", 0),
            "tensor_parallel": resource_requirements.get("gpu", 0),
            "memory_request": resource_requirements.get("memory", "4Gi"),
            "memory_limit": resource_requirements.get("memory_limit", "8Gi"),
        }

        # Determine readiness - if runtime needs instantiation, that's the next step
        ready = (
            len(issues) == 0
            and recommended_runtime is not None
            and storage_uri is not None
            and not requires_instantiation
        )

        # Determine next action
        if requires_instantiation:
            next_action = "create_serving_runtime"
        elif ready:
            next_action = "deploy_model"
        else:
            next_action = "fix_issues"

        return {
            "ready": ready,
            "issues": issues if issues else None,
            "warnings": warnings if warnings else None,
            "model_info": model_info,
            "recommended_runtime": recommended_runtime,
            "compatible_runtimes": compatible_runtimes,
            "resource_requirements": resource_requirements,
            "storage_valid": storage_valid,
            "requires_runtime_creation": requires_instantiation,
            "template_to_instantiate": template_to_instantiate,
            "next_action": next_action,
            "suggested_deploy_params": suggested_params,
            **(
                {
                    "catalog_data": {
                        "validated_on": catalog_config.validated_on,
                        "tensor_type": catalog_config.tensor_type,
                        "min_vram_gb": catalog_config.min_vram_gb,
                        "server_image": catalog_config.server_image,
                        "validated_configs": len(catalog_config.perf_artifacts),
                    }
                }
                if catalog_config
                else {}
            ),
        }

    @mcp.tool()
    def check_deployment_prerequisites(
        namespace: str,
        model_format: str,
        storage_uri: str,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Pre-flight checks before model deployment.

        Validates cluster connectivity, GPU availability, runtime availability,
        storage accessibility, and namespace permissions.

        Args:
            namespace: The project (namespace) name.
            model_format: Model format (pytorch, onnx, tensorflow, etc.).
            storage_uri: Model storage location (s3:// or pvc://).

        Returns:
            Pre-flight check results with any issues found.
        """
        checks: list[dict[str, Any]] = []
        actions_needed: list[str] = []
        all_passed = True

        # Check 1: Namespace exists
        try:
            server.get_k8s(ctx).core_v1.read_namespace(namespace)
            checks.append(
                {
                    "name": "Namespace",
                    "passed": True,
                    "message": f"Namespace '{namespace}' exists",
                }
            )
        except Exception as e:
            # Import here to avoid circular imports
            from kubernetes.client import ApiException  # type: ignore[import-untyped]

            if isinstance(e, ApiException) and e.status == 404:
                checks.append(
                    {
                        "name": "Namespace",
                        "passed": False,
                        "message": f"Namespace '{namespace}' not found",
                    }
                )
                actions_needed.append(f"Create namespace '{namespace}'")
            else:
                # Auth/network errors should be reported differently
                error_msg = e.reason if isinstance(e, ApiException) else str(e)
                checks.append(
                    {
                        "name": "Namespace",
                        "passed": False,
                        "message": f"Failed to check namespace: {error_msg}",
                    }
                )
            all_passed = False

        # Check 2: Serving runtime availability
        client = InferenceClient(server.get_k8s(ctx))
        runtimes = client.list_serving_runtimes(namespace)

        compatible = [
            r
            for r in runtimes
            if model_format.lower() in [f.lower() for f in r.get("supported_formats", [])]
        ]

        if compatible:
            checks.append(
                {
                    "name": "Serving runtime",
                    "passed": True,
                    "message": f"{len(compatible)} runtime(s) support {model_format}",
                }
            )
        else:
            checks.append(
                {
                    "name": "Serving runtime",
                    "passed": False,
                    "message": f"No runtime supports format '{model_format}'",
                }
            )
            all_passed = False
            actions_needed.append("Verify model format or check available runtimes")

        # Check 3: Storage accessibility
        if storage_uri.startswith("pvc://"):
            from rhoai_mcp.utils.errors import NotFoundError

            pvc_name = storage_uri.replace("pvc://", "").split("/")[0]
            try:
                pvc = server.get_k8s(ctx).get_pvc(pvc_name, namespace)
                pvc_phase = pvc.status.phase if pvc.status else "Unknown"
                if pvc_phase == "Bound":
                    checks.append(
                        {
                            "name": "Storage",
                            "passed": True,
                            "message": f"PVC '{pvc_name}' is bound",
                        }
                    )
                else:
                    checks.append(
                        {
                            "name": "Storage",
                            "passed": False,
                            "message": f"PVC '{pvc_name}' is {pvc_phase}",
                        }
                    )
                    all_passed = False
            except NotFoundError:
                checks.append(
                    {
                        "name": "Storage",
                        "passed": False,
                        "message": f"PVC '{pvc_name}' not found",
                    }
                )
                all_passed = False
                actions_needed.append(f"Create PVC '{pvc_name}' with model files")
        elif storage_uri.startswith("s3://"):
            checks.append(
                {
                    "name": "Storage",
                    "passed": True,
                    "message": "S3 storage configured (ensure data connection exists)",
                }
            )
        elif storage_uri.startswith("oci://") or storage_uri.startswith("docker://"):
            registry = _extract_oci_registry(storage_uri)
            warnings: list[str] = []
            if registry:
                _check_pull_secrets(server.get_k8s(ctx), namespace, registry, warnings)
                checks.append(
                    {
                        "name": "Storage",
                        "passed": True,
                        "message": f"OCI registry storage ({registry})",
                    }
                )
            else:
                checks.append(
                    {
                        "name": "Storage",
                        "passed": False,
                        "message": f"Could not determine OCI registry from storage_uri:"
                        f" {storage_uri}",
                    }
                )
                all_passed = False
                actions_needed.append("Use an OCI/docker URI that includes a registry hostname")
            if warnings:
                actions_needed.extend(warnings)
        else:
            checks.append(
                {
                    "name": "Storage",
                    "passed": False,
                    "message": f"Unknown storage scheme: {storage_uri}",
                }
            )
            all_passed = False

        return {
            "all_passed": all_passed,
            "checks": checks,
            "actions_needed": actions_needed if actions_needed else None,
            "ready_to_deploy": all_passed,
        }

    @mcp.tool()
    def estimate_serving_resources(
        model_id: str,
        target_throughput: int | None = None,
        target_latency_ms: int | None = None,
    ) -> dict[str, Any]:
        """Estimate GPU/memory/CPU requirements for model serving.

        Calculates approximate resource requirements based on model size
        and performance targets.

        Args:
            model_id: Model identifier (e.g., "meta-llama/Llama-2-7b-hf").
            target_throughput: Target requests per second (optional).
            target_latency_ms: Target latency in milliseconds (optional).

        Returns:
            Resource estimates including GPU memory and recommendations.
        """
        model_info = _estimate_model_info(model_id)
        resources = _estimate_serving_resources(model_info)

        # Adjust for performance targets
        if target_throughput and target_throughput > 10:
            # High throughput might need more replicas
            resources["recommended_replicas"] = max(1, target_throughput // 10)

        if target_latency_ms and target_latency_ms < 100:
            # Low latency might need better GPU
            resources["notes"] = resources.get("notes", [])
            resources["notes"].append("Low latency target may require high-end GPU")

        return {
            "model_id": model_id,
            "model_size_gb": model_info.get("size_gb", 0),
            "estimated_params_billion": model_info.get("params_billion", 0),
            "min_gpu_memory_gb": resources.get("min_gpu_memory_gb", 0),
            "gpu_count": resources.get("gpu", 0),
            "memory_request": resources.get("memory", "4Gi"),
            "cpu_request": resources.get("cpu", "1"),
            "recommended_replicas": resources.get("recommended_replicas", 1),
            "recommended_gpu_type": resources.get("recommended_gpu_type", "NVIDIA T4"),
            "resource_config": {
                "gpu_count": resources.get("gpu", 0),
                "memory_request": resources.get("memory", "4Gi"),
                "memory_limit": resources.get("memory_limit", "8Gi"),
                "cpu_request": resources.get("cpu", "1"),
                "cpu_limit": resources.get("cpu_limit", "2"),
            },
        }

    @mcp.tool()
    def recommend_serving_runtime(
        namespace: str,
        model_format: str,
        model_size_gb: float | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Recommend the best serving runtime for a model.

        Analyzes available runtimes and recommends the best one based on
        model format and size.

        Args:
            namespace: The project (namespace) name.
            model_format: Model format (pytorch, onnx, tensorflow, etc.).
            model_size_gb: Model size in GB (optional, for better recommendations).

        Returns:
            Runtime recommendation with alternatives.
        """
        client = InferenceClient(server.get_k8s(ctx))
        runtimes = client.list_serving_runtimes(namespace)

        if not runtimes:
            return {
                "error": "No serving runtimes available",
                "recommended": None,
                "alternatives": [],
            }

        compatible: list[dict] = []
        for runtime in runtimes:
            supported = [f.lower() for f in runtime.get("supported_formats", [])]
            if model_format.lower() in supported:
                compatible.append(runtime)

        if not compatible:
            return {
                "recommended": None,
                "alternatives": [],
                "error": f"No runtime supports format '{model_format}'",
                "available_formats": list(
                    {f for rt in runtimes for f in rt.get("supported_formats", [])}
                ),
            }

        # Score runtimes
        recommended = compatible[0]
        notes = []

        # Prefer vLLM/TGIS for large LLMs
        if model_size_gb and model_size_gb > 10:
            for rt in compatible:
                if "vllm" in rt["name"].lower():
                    recommended = rt
                    notes.append("vLLM recommended for large LLMs")
                    break
                if "tgis" in rt["name"].lower():
                    recommended = rt
                    notes.append("TGIS recommended for large models")

        return {
            "recommended": recommended["name"],
            "recommended_display": recommended.get("display_name", recommended["name"]),
            "alternatives": [r["name"] for r in compatible if r != recommended],
            "compatibility_notes": notes[0] if notes else "Standard runtime selected",
            "total_compatible": len(compatible),
        }

    @mcp.tool()
    def test_model_endpoint(
        name: str,
        namespace: str,
        sample_input: dict[str, Any] | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Test a deployed model's inference endpoint.

        Checks if the model endpoint is accessible and provides example
        request format.

        Args:
            name: The InferenceService name.
            namespace: The project (namespace) name.
            sample_input: Optional sample input for testing.

        Returns:
            Endpoint test results with accessibility status.
        """
        client = InferenceClient(server.get_k8s(ctx))

        try:
            isvc = client.get_inference_service(name, namespace)
        except Exception as e:
            return {
                "accessible": False,
                "error": f"Failed to get InferenceService: {e}",
            }

        result: dict[str, Any] = {
            "name": name,
            "namespace": namespace,
            "accessible": isvc.status.value == "Ready",
            "status": isvc.status.value,
            "url": isvc.url,
            "internal_url": isvc.internal_url,
            "issues": [],
        }

        if isvc.status.value != "Ready":
            result["issues"].append(f"Model not ready: {isvc.status.value}")

        if not isvc.url:
            result["issues"].append("No external URL available")
            result["accessible"] = False

        # Provide example request format
        result["example_request"] = {
            "method": "POST",
            "url": f"{isvc.url}/v1/models/{name}:predict" if isvc.url else None,
            "headers": {"Content-Type": "application/json"},
            "body": sample_input or {"instances": [{"input": "example"}]},
        }

        result["api_format"] = "KServe V1 Inference Protocol"

        return result


def _estimate_model_info(model_id: str) -> dict[str, Any]:
    """Estimate model information from model ID."""
    if len(model_id) > 255:
        raise ValueError("model_id must be at most 255 characters")

    model_lower = model_id.lower()

    # Extract parameter count
    params_billion = 7.0  # Default
    patterns = [
        r"(\d+(?:\.\d+)?)\s*b(?:illion)?",
        r"-(\d+(?:\.\d+)?)b-",
        r"(\d+(?:\.\d+)?)b$",
    ]
    for pattern in patterns:
        match = re.search(pattern, model_lower)
        if match:
            params_billion = float(match.group(1))
            break

    # Estimate size
    size_gb = 14.0  # Default for 7B
    for (min_p, max_p), size in MODEL_SIZE_ESTIMATES.items():
        if min_p <= params_billion < max_p:
            size_gb = float(size)
            break

    # Detect format
    model_format = "pytorch"
    if "onnx" in model_lower:
        model_format = "onnx"
    elif "tensorflow" in model_lower or "tf-" in model_lower:
        model_format = "tensorflow"
    elif "gguf" in model_lower or "ggml" in model_lower:
        model_format = "gguf"

    # Detect if LLM
    is_llm = any(
        name in model_lower
        for name in [
            "llama",
            "mistral",
            "qwen",
            "falcon",
            "gpt",
            "bloom",
            "opt",
            "phi",
            "gemma",
            "instruct",
            "chat",
        ]
    )

    return {
        "model_id": model_id,
        "params_billion": params_billion,
        "size_gb": size_gb,
        "format": model_format,
        "is_llm": is_llm,
    }


def _estimate_serving_resources(model_info: dict[str, Any]) -> dict[str, Any]:
    """Estimate serving resources from model info."""
    size_gb = model_info.get("size_gb", 14.0)
    params_billion = model_info.get("params_billion", 7.0)

    # GPU requirements
    gpu_count = 0
    min_gpu_memory_gb = 0

    if size_gb > 2:
        gpu_count = 1
        min_gpu_memory_gb = int(size_gb * 1.2)  # 20% overhead

    if size_gb > 40:
        gpu_count = 2
    if size_gb > 80:
        gpu_count = 4

    # Memory requirements
    if size_gb < 5:
        memory = "4Gi"
        memory_limit = "8Gi"
    elif size_gb < 15:
        memory = "8Gi"
        memory_limit = "16Gi"
    elif size_gb < 40:
        memory = "16Gi"
        memory_limit = "32Gi"
    else:
        memory = "32Gi"
        memory_limit = "64Gi"

    # GPU type recommendation
    if min_gpu_memory_gb <= 16:
        recommended_gpu = "NVIDIA T4 (16GB)"
    elif min_gpu_memory_gb <= 24:
        recommended_gpu = "NVIDIA A10 (24GB)"
    elif min_gpu_memory_gb <= 40:
        recommended_gpu = "NVIDIA A100-40GB"
    elif min_gpu_memory_gb <= 80:
        recommended_gpu = "NVIDIA A100-80GB"
    else:
        recommended_gpu = "NVIDIA H100 or multiple GPUs"

    return {
        "gpu": gpu_count,
        "min_gpu_memory_gb": min_gpu_memory_gb,
        "memory": memory,
        "memory_limit": memory_limit,
        "cpu": "2" if params_billion > 3 else "1",
        "cpu_limit": "4" if params_billion > 3 else "2",
        "recommended_gpu_type": recommended_gpu,
        "recommended_replicas": 1,
    }


def _generate_deployment_name(model_id: str) -> str:
    """Generate a deployment name from model ID."""
    # Extract model name from org/model format
    name = model_id.split("/")[-1] if "/" in model_id else model_id
    # Sanitize for Kubernetes DNS-1123 subdomain
    name = re.sub(r"[^a-z0-9-]", "-", name.lower())
    name = re.sub(r"-+", "-", name).strip("-")
    # Handle edge case: empty or invalid result after sanitization
    if not name:
        name = "model"
    # K8s DNS-1123 names must start with a letter
    elif not name[0].isalpha():
        name = f"model-{name}"
    # Limit length (max 63 for K8s labels, use 50 for safety margin)
    return name[:50]
