"""MCP tool for Planner model recommendations."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING, Any

from mcp.server.mcpserver import Context, MCPServer

from rhoai_mcp.composites.planner.client import (
    CATEGORY_MAP,
    PlannerAPIError,
    PlannerClient,
    PlannerConnectionError,
)
from rhoai_mcp.composites.planner.local_client import LocalPlannerClient
from rhoai_mcp.composites.planner.models import ModelRecommendation
from rhoai_mcp.config import PlannerMode

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from rhoai_mcp.server import RHOAIServer

VALID_USE_CASES: set[str] = {
    "chatbot_conversational",
    "code_completion",
    "code_generation_detailed",
    "translation",
    "content_generation",
    "summarization_short",
    "document_analysis_rag",
    "long_document_summarization",
    "research_legal_analysis",
}

VALID_GPU_TYPES: set[str] = {"L4", "A100-40", "A100-80", "H100", "H200", "B200"}
VALID_PERCENTILES: set[str] = {"p90", "p95", "p99"}
MAX_TEXT_CHARS = 4000

OPTIMIZATION_PROFILES: dict[str, dict[str, int]] = {
    "balanced": {"quality": 4, "price": 4, "latency": 2},
    "optimize_latency": {"quality": 2, "price": 2, "latency": 8},
    "optimize_cost": {"quality": 2, "price": 8, "latency": 1},
    "optimize_quality": {"quality": 8, "price": 2, "latency": 1},
}

VALID_CATEGORIES: set[str] = set(CATEGORY_MAP)
_K8S_NAMESPACE_RE = re.compile(r"^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?$")


def _format_recommendation(rec: ModelRecommendation, slot: str) -> dict[str, Any]:
    """Format a single recommendation compactly for LLM context."""
    compact: dict[str, Any] = {}
    if rec.model_name:
        compact["model"] = rec.model_name
    elif rec.model_id:
        compact["model"] = rec.model_id
    if rec.model_id:
        compact["model_id"] = rec.model_id
    if rec.gpu_config:
        gpu = rec.gpu_config
        compact["gpu"] = f"{gpu.gpu_count}x {gpu.gpu_type}"
    if rec.predicted_ttft_p95_ms is not None:
        compact["ttft_p95_ms"] = rec.predicted_ttft_p95_ms
    if rec.predicted_e2e_p95_ms is not None:
        compact["e2e_p95_ms"] = rec.predicted_e2e_p95_ms
    if rec.cost_per_month_usd is not None:
        compact["cost_usd_month"] = rec.cost_per_month_usd
    compact["meets_slo"] = rec.meets_slo
    if rec.scores:
        compact["quality_score"] = rec.scores.quality_score
    if slot == "top_balanced" and rec.scores:
        compact["score"] = rec.scores.balanced_score
    if slot == "top_quality" and rec.scores:
        compact["score"] = rec.scores.quality_score
    if rec.reasoning:
        compact["reasoning"] = rec.reasoning
    return compact


def register_tools(mcp: MCPServer, server: RHOAIServer) -> None:
    """Register Planner composite tools with the MCP server."""
    _local_client: LocalPlannerClient | None = None
    _local_client_lock = asyncio.Lock()

    async def _get_client() -> PlannerClient | LocalPlannerClient:
        nonlocal _local_client
        if server.config.planner_mode == PlannerMode.REMOTE:
            return PlannerClient(
                server.config.planner_url,
                timeout=float(server.config.planner_timeout),
            )

        async with _local_client_lock:
            if _local_client is None:
                _local_client = await asyncio.to_thread(
                    LocalPlannerClient,
                    model_catalog_url=server.config.planner_model_catalog_url,
                )
            return _local_client

    @mcp.tool()
    async def recommend_model(
        text: str,
        use_case: str | None = None,
        user_count: int | None = None,
        preferred_gpu_types: list[str] | None = None,
        ttft_max_ms: int | None = None,
        itl_max_ms: int | None = None,
        e2e_max_ms: int | None = None,
        min_quality: int | None = None,
        max_cost_per_month: float | None = None,
        optimization_profile: str | None = None,
        percentile: str | None = None,
    ) -> dict[str, Any]:
        """Get LLM model recommendations from Planner.

        Runs the full Planner recommendation flow: extracts intent from
        natural language, builds technical specifications, and returns
        four named recommendations: top_performance (lowest latency),
        top_cost (cheapest), top_balanced (weighted composite), and
        top_quality (highest quality score).

        Args:
            text: Natural language description of the use case
                (e.g., "I need a chatbot for 5000 users with low latency").
            use_case: Override the extracted use case. Valid values:
                chatbot_conversational, code_completion, code_generation_detailed,
                translation, content_generation, summarization_short,
                document_analysis_rag, long_document_summarization,
                research_legal_analysis.
            user_count: Override the extracted user count.
            preferred_gpu_types: Override GPU preferences.
                Valid: L4, A100-40, A100-80, H100, H200, B200.
            ttft_max_ms: Maximum time-to-first-token in milliseconds.
                Overrides the default SLO target for the use case.
            itl_max_ms: Maximum inter-token latency in milliseconds.
                Overrides the default SLO target for the use case.
            e2e_max_ms: Maximum end-to-end latency in milliseconds.
                Overrides the default SLO target for the use case.
            min_quality: Minimum model quality score (0-100).
                Filters out models below this quality threshold.
            max_cost_per_month: Maximum monthly cost in USD.
                Filters out configurations exceeding this budget.
            optimization_profile: Scoring profile that controls how
                recommendations are ranked. Valid values:
                balanced (default), optimize_latency, optimize_cost,
                optimize_quality.
            percentile: Percentile for SLO evaluation. Valid values:
                p90, p95 (default), p99.

        Returns:
            Four top model recommendations (top_performance, top_cost,
            top_balanced, top_quality) with assembled specification,
            or error dict if the request fails.
        """
        # Validate text input
        if not text or not text.strip():
            return {"error": "text must be a non-empty prompt"}

        if len(text) > MAX_TEXT_CHARS:
            return {"error": f"text exceeds max length ({MAX_TEXT_CHARS} chars)"}

        # Validate use_case if provided
        if use_case is not None and use_case not in VALID_USE_CASES:
            valid = ", ".join(sorted(VALID_USE_CASES))
            return {
                "error": f"Invalid use_case '{use_case}'. Valid values: {valid}",
            }

        # Validate percentile
        if percentile is not None and percentile not in VALID_PERCENTILES:
            valid = ", ".join(sorted(VALID_PERCENTILES))
            return {"error": f"Invalid percentile '{percentile}'. Valid values: {valid}"}

        # Validate user_count
        if user_count is not None and user_count <= 0:
            return {"error": "user_count must be > 0"}

        # Validate SLO targets
        for field_name, value in {
            "ttft_max_ms": ttft_max_ms,
            "itl_max_ms": itl_max_ms,
            "e2e_max_ms": e2e_max_ms,
        }.items():
            if value is not None and value <= 0:
                return {"error": f"{field_name} must be > 0"}

        # Validate min_quality
        if min_quality is not None and not 0 <= min_quality <= 100:
            return {"error": "min_quality must be between 0 and 100"}

        # Validate max_cost_per_month
        if max_cost_per_month is not None and max_cost_per_month < 0:
            return {"error": "max_cost_per_month must be >= 0"}

        # Validate preferred_gpu_types
        if preferred_gpu_types:
            invalid = sorted(set(preferred_gpu_types) - VALID_GPU_TYPES)
            if invalid:
                valid = ", ".join(sorted(VALID_GPU_TYPES))
                return {
                    "error": f"Invalid preferred_gpu_types {invalid}. Valid values: {valid}",
                }

        # Validate optimization_profile if provided
        if optimization_profile is not None and optimization_profile not in OPTIMIZATION_PROFILES:
            valid = ", ".join(sorted(OPTIMIZATION_PROFILES))
            return {
                "error": f"Invalid optimization_profile '{optimization_profile}'. "
                f"Valid values: {valid}",
            }

        weights = OPTIMIZATION_PROFILES.get(optimization_profile) if optimization_profile else None

        try:
            result = await (await _get_client()).recommend(
                text,
                use_case_override=use_case,
                user_count_override=user_count,
                gpu_types_override=preferred_gpu_types,
                ttft_override_ms=ttft_max_ms,
                itl_override_ms=itl_max_ms,
                e2e_override_ms=e2e_max_ms,
                min_quality=min_quality,
                max_cost=max_cost_per_month,
                percentile_override=percentile,
                priority_weights=weights,
            )
        except PlannerConnectionError as e:
            logger.warning("Planner connection error")
            logger.debug("Planner connection error detail: %s", e)
            return {
                "error": "Planner unavailable",
                "hint": "Planner may be warming up. Retry shortly.",
            }
        except PlannerAPIError as e:
            logger.warning("Planner API error status=%s", e.status_code)
            logger.debug("Planner API error detail (truncated): %s", str(e.detail)[:512])
            return {
                "error": "Planner API error",
                "status_code": e.status_code,
            }

        # Format recommendations as 4 named categories
        recommendations: dict[str, Any] = {}
        for key, rec in [
            ("top_performance", result.top_performance),
            ("top_cost", result.top_cost),
            ("top_balanced", result.top_balanced),
            ("top_quality", result.top_quality),
        ]:
            if rec is not None:
                recommendations[key] = _format_recommendation(rec, slot=key)

        response: dict[str, Any] = {
            "specification": result.specification,
            "recommendations": recommendations,
        }

        if not recommendations:
            response["message"] = "No configurations matched the requirements"

        return response

    @mcp.tool()
    async def get_deployment_config(
        category: str,
        use_case: str,
        user_count: int,
        prompt_tokens: int,
        output_tokens: int,
        expected_qps: float,
        ttft_target_ms: int,
        itl_target_ms: int,
        e2e_target_ms: int,
        namespace: str = "default",
        optimization_profile: str | None = None,
        preferred_gpu_types: list[str] | None = None,
        min_quality: int | None = None,
        max_cost_per_month: float | None = None,
        percentile: str | None = None,
    ) -> dict[str, Any]:
        """Generate Kubernetes deployment YAML configs for a recommended model.

        Takes the specification values from recommend_model output plus a
        category name, and returns InferenceService, HPA, and ServiceMonitor
        YAML configurations.

        Typical workflow:
        1. Call recommend_model to get recommendations with specification
        2. Call get_deployment_config with specification values + category
        3. Review or apply the generated YAML configs

        Args:
            category: Which recommendation to deploy. Valid values:
                balanced, cost, performance, quality.
            use_case: Use case from recommend_model specification.
                Valid values: chatbot_conversational, code_completion,
                code_generation_detailed, translation, content_generation,
                summarization_short, document_analysis_rag,
                long_document_summarization, research_legal_analysis.
            user_count: User count from recommend_model specification.
            prompt_tokens: Prompt tokens from recommend_model specification.
            output_tokens: Output tokens from recommend_model specification.
            expected_qps: Expected QPS from recommend_model specification.
            ttft_target_ms: TTFT target (ms) from recommend_model specification.
            itl_target_ms: ITL target (ms) from recommend_model specification.
            e2e_target_ms: E2E target (ms) from recommend_model specification.
            namespace: Kubernetes namespace for the generated config.
            optimization_profile: Scoring profile for ranking. Valid values:
                balanced, optimize_latency, optimize_cost, optimize_quality.
            preferred_gpu_types: GPU type filter.
                Valid: L4, A100-40, A100-80, H100, H200, B200.
            min_quality: Minimum quality score (0-100).
            max_cost_per_month: Maximum monthly cost in USD.
            percentile: Percentile for SLO evaluation.
                Valid: p90, p95, p99.

        Returns:
            Deployment config with deployment_id, namespace, model name,
            and YAML configs (inferenceservice, autoscaling, servicemonitor),
            or error dict if the request fails.
        """
        # Validate category
        if category not in VALID_CATEGORIES:
            valid = ", ".join(sorted(VALID_CATEGORIES))
            return {"error": f"Invalid category '{category}'. Valid values: {valid}"}

        # Validate use_case
        if use_case not in VALID_USE_CASES:
            valid = ", ".join(sorted(VALID_USE_CASES))
            return {"error": f"Invalid use_case '{use_case}'. Valid values: {valid}"}

        # Validate user_count
        if user_count <= 0:
            return {"error": "user_count must be > 0"}

        # Validate token counts
        for field_name, value in {
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
        }.items():
            if value <= 0:
                return {"error": f"{field_name} must be > 0"}

        # Validate expected_qps
        if expected_qps <= 0:
            return {"error": "expected_qps must be > 0"}

        # Validate SLO targets
        for field_name, value in {
            "ttft_target_ms": ttft_target_ms,
            "itl_target_ms": itl_target_ms,
            "e2e_target_ms": e2e_target_ms,
        }.items():
            if value <= 0:
                return {"error": f"{field_name} must be > 0"}

        # Validate namespace (must be a valid DNS-1123 label)
        if not _K8S_NAMESPACE_RE.match(namespace):
            return {
                "error": "namespace must be a valid DNS-1123 label "
                "(lowercase alphanumeric or '-', 1-63 chars, start/end alphanumeric)",
            }

        # Validate percentile
        if percentile is not None and percentile not in VALID_PERCENTILES:
            valid = ", ".join(sorted(VALID_PERCENTILES))
            return {"error": f"Invalid percentile '{percentile}'. Valid values: {valid}"}

        # Validate min_quality
        if min_quality is not None and not 0 <= min_quality <= 100:
            return {"error": "min_quality must be between 0 and 100"}

        # Validate max_cost_per_month
        if max_cost_per_month is not None and max_cost_per_month < 0:
            return {"error": "max_cost_per_month must be >= 0"}

        # Validate preferred_gpu_types
        if preferred_gpu_types:
            invalid = sorted(set(preferred_gpu_types) - VALID_GPU_TYPES)
            if invalid:
                valid = ", ".join(sorted(VALID_GPU_TYPES))
                return {
                    "error": f"Invalid preferred_gpu_types {invalid}. Valid values: {valid}",
                }

        # Resolve optimization_profile to weights
        if optimization_profile is not None and optimization_profile not in OPTIMIZATION_PROFILES:
            valid = ", ".join(sorted(OPTIMIZATION_PROFILES))
            return {
                "error": f"Invalid optimization_profile '{optimization_profile}'. "
                f"Valid values: {valid}",
            }

        weights = OPTIMIZATION_PROFILES.get(optimization_profile) if optimization_profile else None

        try:
            result = await (await _get_client()).generate_config(
                category=category,
                use_case=use_case,
                user_count=user_count,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                expected_qps=expected_qps,
                ttft_target_ms=ttft_target_ms,
                itl_target_ms=itl_target_ms,
                e2e_target_ms=e2e_target_ms,
                namespace=namespace,
                preferred_gpu_types=preferred_gpu_types,
                min_quality=min_quality,
                max_cost=max_cost_per_month,
                percentile=percentile,
                priority_weights=weights,
            )
        except PlannerConnectionError as e:
            logger.warning("Planner connection error")
            logger.debug("Planner connection error detail: %s", e)
            return {
                "error": "Planner unavailable",
                "hint": "Planner may be warming up. Retry shortly.",
            }
        except PlannerAPIError as e:
            logger.warning("Planner API error status=%s", e.status_code)
            logger.debug("Planner API error detail (truncated): %s", str(e.detail)[:512])
            return {
                "error": "Planner API error",
                "status_code": e.status_code,
            }

        response: dict[str, Any] = {
            "deployment_id": result.deployment_id,
            "namespace": result.namespace,
            "configs": result.configs,
        }
        if result.model_name:
            response["model"] = result.model_name
        if result.model_id:
            response["model_id"] = result.model_id
        if result.model_uri:
            response["model_uri"] = result.model_uri
        if result.gpu_config:
            response["gpu_config"] = result.gpu_config

        return response

    @mcp.tool()
    async def get_use_case_defaults(use_case: str) -> dict[str, Any]:
        """Get SLO targets and workload profile for a use case.

        Returns the benchmark-backed defaults that the planner uses when
        building deployment specifications for a given use case. Useful for
        showing customers the derived workload profile before running
        recommendations, so they can review and adjust SLO targets.

        Args:
            use_case: The use case identifier. Valid values:
                chatbot_conversational, code_completion, code_generation_detailed,
                translation, content_generation, summarization_short,
                document_analysis_rag, long_document_summarization,
                research_legal_analysis.

        Returns:
            Combined SLO targets (TTFT, ITL, E2E with min/max/default) and
            workload profile (prompt tokens, output tokens, active fraction,
            requests per user per minute) for the use case.
        """
        if use_case not in VALID_USE_CASES:
            valid = ", ".join(sorted(VALID_USE_CASES))
            return {"error": f"Invalid use_case '{use_case}'. Valid values: {valid}"}

        client = await _get_client()
        try:
            slo_data = await client.get_slo_defaults(use_case)
            workload_data = await client.get_workload_profile(use_case)
        except PlannerConnectionError:
            logger.warning("Planner connection error")
            return {
                "error": "Planner unavailable",
                "hint": "Planner may be warming up. Retry shortly.",
            }
        except PlannerAPIError as e:
            logger.warning("Planner API error status=%s", e.status_code)
            return {"error": "Planner API error", "status_code": e.status_code}

        slo_defaults = slo_data.get("slo_defaults", {})
        workload_profile = workload_data.get("workload_profile", {})

        return {
            "use_case": use_case,
            "description": slo_defaults.get("description", workload_data.get("description", "")),
            "slo_targets": {
                "ttft_ms": slo_defaults.get("ttft_ms", {}),
                "itl_ms": slo_defaults.get("itl_ms", {}),
                "e2e_ms": slo_defaults.get("e2e_ms", {}),
            },
            "workload": {
                "prompt_tokens": workload_profile.get("prompt_tokens"),
                "output_tokens": workload_profile.get("output_tokens"),
                "active_fraction": workload_profile.get("active_fraction"),
                "requests_per_active_user_per_min": workload_profile.get(
                    "requests_per_active_user_per_min"
                ),
            },
        }

    @mcp.tool()
    async def get_expected_rps(use_case: str, user_count: int) -> dict[str, Any]:
        """Calculate expected and peak requests per second for a use case and user count.

        Uses the planner's research-backed workload distribution parameters
        (active fraction, request rate per active user) to estimate the traffic
        the deployment will need to handle. Useful for validating the workload
        profile before getting recommendations.

        Args:
            use_case: The use case identifier. Valid values:
                chatbot_conversational, code_completion, code_generation_detailed,
                translation, content_generation, summarization_short,
                document_analysis_rag, long_document_summarization,
                research_legal_analysis.
            user_count: Number of concurrent users.

        Returns:
            Expected RPS, peak RPS, and expected concurrent users.
        """
        if use_case not in VALID_USE_CASES:
            valid = ", ".join(sorted(VALID_USE_CASES))
            return {"error": f"Invalid use_case '{use_case}'. Valid values: {valid}"}

        if user_count <= 0:
            return {"error": "user_count must be > 0"}

        client = await _get_client()
        try:
            data = await client.get_expected_rps(use_case, user_count)
        except PlannerConnectionError:
            logger.warning("Planner connection error")
            return {
                "error": "Planner unavailable",
                "hint": "Planner may be warming up. Retry shortly.",
            }
        except PlannerAPIError as e:
            logger.warning("Planner API error status=%s", e.status_code)
            return {"error": "Planner API error", "status_code": e.status_code}

        return {
            "use_case": use_case,
            "user_count": user_count,
            "expected_rps": data.get("expected_rps"),
            "peak_rps": data.get("peak_rps"),
            "expected_concurrent_users": data.get("expected_concurrent_users"),
        }

    @mcp.tool()
    async def list_use_cases() -> dict[str, Any]:
        """List all supported use cases with plain-English descriptions.

        Returns the 9 use case identifiers the planner recognizes, with
        descriptions that explain what kind of workload each covers.
        Useful for confirming use case mappings with the customer before
        running recommendations.

        Returns:
            List of use case objects with id and description fields,
            plus a count.
        """
        client = await _get_client()
        try:
            data = await client.list_use_cases()
        except PlannerConnectionError:
            logger.warning("Planner connection error")
            return {
                "error": "Planner unavailable",
                "hint": "Planner may be warming up. Retry shortly.",
            }
        except PlannerAPIError as e:
            logger.warning("Planner API error status=%s", e.status_code)
            return {"error": "Planner API error", "status_code": e.status_code}

        use_cases_raw = data.get("use_cases", {})
        use_cases = [
            {"id": uc_id, "description": uc.get("description", "")}
            for uc_id, uc in use_cases_raw.items()
        ]

        return {"use_cases": use_cases, "count": len(use_cases)}

    @mcp.tool()
    async def plan_deployment(
        category: str,
        namespace: str,
        use_case: str,
        user_count: int,
        prompt_tokens: int,
        output_tokens: int,
        expected_qps: float,
        ttft_target_ms: int,
        itl_target_ms: int,
        e2e_target_ms: int,
        preferred_gpu_types: list[str] | None = None,
        optimization_profile: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Generate a deployment plan for the chosen recommendation.

        Calls the Planner to produce the full deployment configuration for
        the selected category, then validates cluster readiness: checks that
        a vLLM serving runtime is available (or identifies which template to
        create), and surfaces any pre-conditions the customer must resolve
        before deployment can proceed.

        Call this after the customer confirms their preferred configuration
        from recommend_model. The returned plan is for human review before
        execute_deployment is called.

        Args:
            category: Chosen recommendation slot. Valid values:
                balanced, cost, performance, quality.
            namespace: Target RHOAI project namespace.
            use_case: Use case from the recommend_model specification.
            user_count: User count from the recommend_model specification.
            prompt_tokens: Prompt tokens from the recommend_model specification.
            output_tokens: Output tokens from the recommend_model specification.
            expected_qps: Expected QPS from the recommend_model specification.
            ttft_target_ms: TTFT SLO target in milliseconds.
            itl_target_ms: ITL SLO target in milliseconds.
            e2e_target_ms: E2E SLO target in milliseconds.
            preferred_gpu_types: GPU type filter (cluster GPU types from Phase 3).
                Valid: L4, A100-40, A100-80, H100, H200, B200.
            optimization_profile: Scoring profile. Valid values:
                balanced, optimize_latency, optimize_cost, optimize_quality.

        Returns:
            Deployment plan with model, GPU config, runtime readiness,
            storage URI (if resolvable), YAML configs for review, and
            any issues or warnings that must be addressed before deploying.
        """
        # Validate category
        if category not in VALID_CATEGORIES:
            valid = ", ".join(sorted(VALID_CATEGORIES))
            return {"error": f"Invalid category '{category}'. Valid values: {valid}"}

        # Validate use_case
        if use_case not in VALID_USE_CASES:
            valid = ", ".join(sorted(VALID_USE_CASES))
            return {"error": f"Invalid use_case '{use_case}'. Valid values: {valid}"}

        if user_count <= 0:
            return {"error": "user_count must be > 0"}

        for field_name, value in {
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
        }.items():
            if value <= 0:
                return {"error": f"{field_name} must be > 0"}

        if expected_qps <= 0:
            return {"error": "expected_qps must be > 0"}

        for field_name, value in {
            "ttft_target_ms": ttft_target_ms,
            "itl_target_ms": itl_target_ms,
            "e2e_target_ms": e2e_target_ms,
        }.items():
            if value <= 0:
                return {"error": f"{field_name} must be > 0"}

        if not _K8S_NAMESPACE_RE.match(namespace):
            return {
                "error": "namespace must be a valid DNS-1123 label "
                "(lowercase alphanumeric or '-', 1-63 chars, start/end alphanumeric)",
            }

        if preferred_gpu_types:
            invalid = sorted(set(preferred_gpu_types) - VALID_GPU_TYPES)
            if invalid:
                valid = ", ".join(sorted(VALID_GPU_TYPES))
                return {
                    "error": f"Invalid preferred_gpu_types {invalid}. Valid values: {valid}",
                }

        if optimization_profile is not None and optimization_profile not in OPTIMIZATION_PROFILES:
            valid = ", ".join(sorted(OPTIMIZATION_PROFILES))
            return {
                "error": f"Invalid optimization_profile '{optimization_profile}'. "
                f"Valid values: {valid}",
            }

        weights = OPTIMIZATION_PROFILES.get(optimization_profile) if optimization_profile else None

        try:
            config_result = await (await _get_client()).generate_config(
                category=category,
                use_case=use_case,
                user_count=user_count,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                expected_qps=expected_qps,
                ttft_target_ms=ttft_target_ms,
                itl_target_ms=itl_target_ms,
                e2e_target_ms=e2e_target_ms,
                namespace=namespace,
                preferred_gpu_types=preferred_gpu_types,
                priority_weights=weights,
            )
        except PlannerConnectionError:
            logger.warning("Planner connection error")
            return {
                "error": "Planner unavailable",
                "hint": "Planner may be warming up. Retry shortly.",
            }
        except PlannerAPIError as e:
            logger.warning("Planner API error status=%s", e.status_code)
            return {"error": "Planner API error", "status_code": e.status_code}

        # Extract GPU config
        gpu_config = config_result.gpu_config or {}
        gpu_count = gpu_config.get("gpu_count", 1) if isinstance(gpu_config, dict) else 1
        raw_gpu_type = (
            gpu_config.get("gpu_type", "unknown") if isinstance(gpu_config, dict) else "unknown"
        )
        gpu_type = (
            raw_gpu_type.removeprefix("NVIDIA-") if isinstance(raw_gpu_type, str) else raw_gpu_type
        )
        tensor_parallel = (
            gpu_config.get("tensor_parallel", 1) if isinstance(gpu_config, dict) else 1
        )
        replicas = gpu_config.get("replicas", 1) if isinstance(gpu_config, dict) else 1

        # Estimate memory per replica from GPU type
        memory_per_replica = _gpu_memory_for_type(gpu_type, gpu_count)

        # Resolve storage URI from model_uri returned by planner
        storage_uri: str | None = config_result.model_uri

        # Check serving runtime availability in the namespace
        issues: list[str] = []
        warnings: list[str] = []
        runtime: str | None = None
        runtime_needs_creation = False
        template_to_instantiate: str | None = None

        try:
            from rhoai_mcp.domains.inference.client import InferenceClient

            inference_client = InferenceClient(server.get_k8s(ctx))
            runtimes = inference_client.list_serving_runtimes(namespace, include_templates=True)

            # Look for a vLLM runtime
            for rt in runtimes:
                name = rt.get("name", "")
                if "vllm" in name.lower():
                    runtime = name
                    if rt.get("requires_instantiation"):
                        runtime_needs_creation = True
                        template_to_instantiate = rt.get("template_name", name)
                    break

            if runtime is None:
                issues.append(
                    f"No vLLM serving runtime found in namespace '{namespace}'. "
                    "Use list_serving_runtimes to check available options."
                )
        except Exception as e:
            logger.warning("Could not check serving runtimes: %s", type(e).__name__)
            warnings.append(f"Could not verify runtime availability: {type(e).__name__}")

        if config_result.model_id is None:
            issues.append("Planner did not return a model_id. Cannot proceed with deployment.")

        if storage_uri is None:
            warnings.append(
                "Model storage URI could not be resolved automatically. "
                "You will need to provide storage_uri (s3://, pvc://, or oci://) "
                "when calling execute_deployment."
            )

        ready = len(issues) == 0 and runtime is not None

        suggested_deploy_params: dict[str, Any] | None = None
        if config_result.model_id and runtime and storage_uri:
            suggested_deploy_params = {
                "model_id": config_result.model_id,
                "namespace": namespace,
                "runtime": runtime,
                "storage_uri": storage_uri,
                "gpu_count": gpu_count,
                "gpu_type": gpu_type,
                "tensor_parallel": tensor_parallel,
                "replicas": replicas,
            }

        return {
            "ready": ready,
            "model_name": config_result.model_name,
            "model_id": config_result.model_id,
            "namespace": namespace,
            "runtime": runtime,
            "runtime_needs_creation": runtime_needs_creation,
            "template_to_instantiate": template_to_instantiate,
            "storage_uri": storage_uri,
            "gpu_count": gpu_count,
            "gpu_type": gpu_type,
            "tensor_parallel": tensor_parallel,
            "replicas": replicas,
            "memory_per_replica": memory_per_replica,
            "issues": issues if issues else None,
            "warnings": warnings if warnings else None,
            "configs": config_result.configs,
            "suggested_deploy_params": suggested_deploy_params,
        }

    @mcp.tool()
    async def execute_deployment(
        model_id: str,
        namespace: str,
        runtime: str,
        storage_uri: str | None = None,
        gpu_count: int = 1,
        gpu_type: str = "H100",
        tensor_parallel: int = 1,
        replicas: int = 1,
        display_name: str | None = None,
        extra_vllm_args: list[str] | None = None,
        use_catalog: bool = True,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Deploy the chosen model configuration to RHOAI.

        Creates a KServe InferenceService using the parameters resolved
        by plan_deployment. Should only be called after the customer has
        reviewed and confirmed the deployment plan.

        When the model is in the Red Hat AI Model Catalog (and
        use_catalog=True, the default), the deployment is informed by the
        catalog: validated vLLM serving args from the model's
        performance-metrics artifacts, the modelcar storage URI when
        storage_uri is omitted, and a VRAM cross-check against the
        model's validated min_vram_gb. Explicit extra_vllm_args override
        matching catalog flags. Models not in the catalog deploy exactly
        as before.

        The InferenceService may take several minutes to reach Ready state.
        After calling this tool, use get_inference_service to monitor
        progress and get_model_endpoint once the model is ready.

        Args:
            model_id: HuggingFace model ID (e.g., "meta-llama/Llama-3.1-8B-Instruct").
                Used to generate the deployment name.
            namespace: Target RHOAI project namespace.
            runtime: Serving runtime name (from plan_deployment).
            storage_uri: Model location (s3://, pvc://, or oci://). When
                omitted, resolved from the Model Catalog when available.
            gpu_count: Total number of GPUs per replica.
            gpu_type: GPU type (e.g., H100, A100-80). Used for memory
                estimation and to select the catalog's validated config.
            tensor_parallel: Tensor parallelism degree (default: 1).
            replicas: Number of replicas (default: 1).
            display_name: Human-readable display name for the deployment.
            extra_vllm_args: Explicit vLLM args; override matching catalog
                flags (e.g., ["--max-model-len", "32768"]).
            use_catalog: Consult the Model Catalog for validated serving
                args (default: True). Set False to force legacy behavior.

        Returns:
            Deployment status including name, namespace, and current state.
            Check get_inference_service for readiness; get_model_endpoint for the URL.
        """
        allowed, reason = server.config.is_operation_allowed("create")
        if not allowed:
            return {"error": reason}

        if gpu_count <= 0:
            return {"error": "gpu_count must be > 0"}

        if tensor_parallel < 1:
            return {"error": "tensor_parallel must be >= 1"}

        if tensor_parallel > gpu_count:
            return {
                "error": f"tensor_parallel ({tensor_parallel}) exceeds gpu_count ({gpu_count}); "
                "vLLM requires at least one GPU per tensor-parallel rank"
            }

        if replicas <= 0:
            return {"error": "replicas must be > 0"}

        if not _K8S_NAMESPACE_RE.match(namespace):
            return {
                "error": "namespace must be a valid DNS-1123 label "
                "(lowercase alphanumeric or '-', 1-63 chars, start/end alphanumeric)",
            }

        from rhoai_mcp.domains.inference.client import InferenceClient
        from rhoai_mcp.domains.inference.models import InferenceServiceCreate
        from rhoai_mcp.domains.inference.tools import _get_catalog_deployment_config

        name = _make_deployment_name(model_id)
        memory_per_replica = _gpu_memory_for_type(gpu_type, gpu_count)

        # CPU: LLM serving is GPU-bound; allocate generous CPU for pre/post-processing
        cpu_request = str(min(gpu_count * 4, 16))
        cpu_limit = str(min(gpu_count * 8, 32))

        # Catalog lookup (best-effort; None for non-catalog models)
        catalog_config = None
        if use_catalog:
            catalog_config = await _get_catalog_deployment_config(
                server.config, server.get_k8s(ctx), model_id, hardware=gpu_type
            )

        warnings: list[str] = []
        catalog_source: dict[str, Any] | None = None
        catalog_args: list[str] | None = None

        if catalog_config:
            catalog_args = catalog_config.vllm_args
            if not storage_uri and catalog_config.storage_uri:
                storage_uri = catalog_config.storage_uri
            # VRAM cross-check against the validated minimum
            if catalog_config.min_vram_gb:
                vram_gib = next(
                    (gib for key, gib in _GPU_VRAM_GIB.items() if key.upper() in gpu_type.upper()),
                    80,
                )
                if vram_gib * gpu_count < catalog_config.min_vram_gb:
                    warnings.append(
                        f"Plan provides {vram_gib * gpu_count} GB VRAM "
                        f"({gpu_count} x {gpu_type}) but the catalog validates a minimum of "
                        f"{catalog_config.min_vram_gb} GB for this model"
                    )
            catalog_source = {
                "validated_on": catalog_config.validated_on,
                "tensor_type": catalog_config.tensor_type,
                "min_vram_gb": catalog_config.min_vram_gb,
                "server_image": catalog_config.server_image,
                "validated_configs": len(catalog_config.perf_artifacts),
            }

        if not storage_uri:
            return {
                "error": (
                    "storage_uri is required: no value given and the model is not "
                    "in the Model Catalog (or the catalog is unavailable)"
                ),
                "model_id": model_id,
                "namespace": namespace,
            }

        request = InferenceServiceCreate(
            name=name,
            namespace=namespace,
            display_name=display_name or name,
            runtime=runtime,
            model_format="pytorch",
            storage_uri=storage_uri,
            min_replicas=replicas,
            max_replicas=replicas,
            cpu_request=cpu_request,
            cpu_limit=cpu_limit,
            memory_request=memory_per_replica,
            memory_limit=memory_per_replica,
            gpu_count=gpu_count,
            tensor_parallel=tensor_parallel,
            catalog_args=catalog_args,
            extra_args=extra_vllm_args,
        )

        try:
            inference_client = InferenceClient(server.get_k8s(ctx))
            isvc = inference_client.deploy_model(request)
        except Exception as e:
            logger.warning("deploy_model failed: %s", type(e).__name__)
            return {
                "deployed": False,
                "error": str(e),
                "model_id": model_id,
                "namespace": namespace,
            }

        # Short poll: give the InferenceService a moment to transition
        status = isvc.status.value
        for _ in range(3):
            await asyncio.sleep(5)
            try:
                updated = inference_client.get_inference_service(name, namespace)
                status = updated.status.value
                if status == "Ready":
                    break
            except Exception:
                break

        result: dict[str, Any] = {
            "deployed": True,
            "name": name,
            "namespace": namespace,
            "status": status,
            "_source": isvc.metadata.to_source_dict(),
        }

        if catalog_config:
            result["catalog_informed"] = True
            result["catalog_source"] = catalog_source
        if warnings:
            result["warnings"] = warnings

        if status == "Ready":
            result["message"] = (
                f"Model '{name}' is Ready. Call get_model_endpoint to retrieve the inference URL."
            )
        else:
            result["message"] = (
                f"Model '{name}' deployment initiated (status: {status}). "
                "It typically takes 3–10 minutes to become Ready. "
                "Call get_inference_service to monitor progress."
            )

        return result


# GPU VRAM (GiB) per card — used to size memory requests
_GPU_VRAM_GIB: dict[str, int] = {
    "L4": 24,
    "A100-40": 40,
    "A100-80": 80,
    "H100": 80,
    "H200": 141,
    "B200": 192,
}


def _gpu_memory_for_type(gpu_type: str, gpu_count: int) -> str:
    """Return a Kubernetes memory string for gpu_count GPUs of gpu_type.

    Matches on the planner GPU type strings (H100, A100-80, etc.) and
    falls back to 80 GiB per GPU for unknown types.
    """
    vram = 80  # conservative default
    for key, gib in _GPU_VRAM_GIB.items():
        if key.upper() in gpu_type.upper():
            vram = gib
            break
    return f"{vram * gpu_count}Gi"


def _make_deployment_name(model_id: str) -> str:
    """Generate a DNS-1123 compatible deployment name from a model ID."""
    name = model_id.split("/")[-1] if "/" in model_id else model_id
    name = re.sub(r"[^a-z0-9-]", "-", name.lower())
    name = re.sub(r"-+", "-", name).strip("-") or "model"
    if not name[0].isalpha():
        name = f"model-{name}"
    return name[:50].strip("-")
