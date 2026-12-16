"""Pydantic models for Red Hat AI Model Catalog entities.

The Model Catalog is a curated collection of validated AI models from
Red Hat, providing pre-tested models ready for deployment on OpenShift AI.
It uses a different API (/api/model_catalog/v1alpha1) than the standard
Kubeflow Model Registry (/api/model_registry/v1alpha3).
"""

from typing import Any

from pydantic import BaseModel, Field


class CatalogModelArtifact(BaseModel):
    """Artifact information for a model in the catalog.

    Artifacts contain the storage location and format details for
    downloading or deploying a model from the catalog.
    """

    uri: str = Field(..., description="Storage URI for the model artifact")
    format: str | None = Field(None, description="Model format (e.g., safetensors, pytorch)")
    size: str | None = Field(None, description="Human-readable size (e.g., '7.5 GB')")
    quantization: str | None = Field(None, description="Quantization type if applicable")


class CatalogModel(BaseModel):
    """Model entry in the Red Hat AI Model Catalog.

    Represents a pre-validated model from the catalog with metadata
    about its source, task type, and available artifacts.
    """

    name: str = Field(..., description="Model name")
    description: str | None = Field(None, description="Model description")
    provider: str | None = Field(None, description="Model provider (e.g., 'Meta', 'Mistral AI')")
    source_id: str = Field(
        "", description="Source ID for API calls (e.g., 'redhat_ai_validated_models')"
    )
    source_label: str = Field("", description="Source label (e.g., 'Red Hat AI validated')")
    task_type: str | None = Field(None, description="Task type (e.g., 'text-generation')")
    tags: list[str] = Field(default_factory=list, description="Model tags")
    size: str | None = Field(None, description="Model size description")
    license: str | None = Field(None, description="Model license")
    artifacts: list[CatalogModelArtifact] = Field(
        default_factory=list, description="Available artifacts"
    )
    long_description: str | None = Field(None, description="Extended model description")
    readme: str | None = Field(None, description="README content if available")
    tasks: list[str] = Field(
        default_factory=list,
        description="Supported task types from the API payload (e.g., 'text-generation')",
    )
    validated_tasks: list[str] = Field(
        default_factory=list,
        description="Tasks the model has been validated for (top-level validatedTasks)",
    )
    custom_properties: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Raw customProperties map from the API payload. Values are wrapped dicts "
            "(string_value/double_value/int_value); deployment-relevant keys include "
            "size, min_vram_gb, tensor_type, validated_on, variant_group_id"
        ),
    )


class CatalogPerfArtifact(BaseModel):
    """One performance-metrics artifact: a benchmarked (model, hardware, config) row.

    Parsed from catalog metrics-artifacts with metricsType 'performance-metrics'.
    Latency/throughput are recorded per percentile: ttft_/itl_/e2e_/tps_ for
    mean, p90, p95, p99.
    """

    model_id: str = Field(..., description="HF-style repo id of the benchmarked model")
    hardware_type: str = Field(..., description="GPU type the benchmark ran on (e.g., 'H100')")
    hardware_count: int = Field(..., description="Number of GPUs used")
    hardware_configuration: str | None = Field(
        None, description="Human-readable config (e.g., 'H100 x 2')"
    )
    framework_type: str | None = Field(None, description="Serving framework (e.g., 'vllm')")
    framework_version: str | None = Field(
        None, description="Framework version (e.g., '3.5.0-ea.2')"
    )
    mean_input_tokens: float | None = Field(None, description="Mean prompt tokens per request")
    mean_output_tokens: float | None = Field(None, description="Mean output tokens per request")
    requests_per_second: float | None = Field(None, description="Achieved requests per second")
    use_case: str | None = Field(None, description="Workload classification (e.g., 'chat')")
    deployment_type: str | None = Field(None, description="Deployment context (e.g., 'local')")
    scenario_id: str | None = Field(None, description="Benchmark scenario identifier")
    config_id: str | None = Field(None, description="Benchmark configuration identifier")
    cold_start_time_to_load_seconds: float | None = Field(
        None, description="Cold-start time to load the model, in seconds"
    )
    ttft_mean: float | None = Field(None, description="Time to first token, mean (ms)")
    ttft_p90: float | None = Field(None, description="Time to first token, p90 (ms)")
    ttft_p95: float | None = Field(None, description="Time to first token, p95 (ms)")
    ttft_p99: float | None = Field(None, description="Time to first token, p99 (ms)")
    itl_mean: float | None = Field(None, description="Inter-token latency, mean (ms)")
    itl_p90: float | None = Field(None, description="Inter-token latency, p90 (ms)")
    itl_p95: float | None = Field(None, description="Inter-token latency, p95 (ms)")
    itl_p99: float | None = Field(None, description="Inter-token latency, p99 (ms)")
    e2e_mean: float | None = Field(None, description="End-to-end latency, mean (ms)")
    e2e_p90: float | None = Field(None, description="End-to-end latency, p90 (ms)")
    e2e_p95: float | None = Field(None, description="End-to-end latency, p95 (ms)")
    e2e_p99: float | None = Field(None, description="End-to-end latency, p99 (ms)")
    tps_mean: float | None = Field(None, description="Tokens per second, mean")
    tps_p90: float | None = Field(None, description="Tokens per second, p90")
    tps_p95: float | None = Field(None, description="Tokens per second, p95")
    tps_p99: float | None = Field(None, description="Tokens per second, p99")
    vllm_args: list[str] | None = Field(
        None,
        description="Validated vLLM CLI args parsed from the artifact's inference_command",
    )
    max_model_len: int | None = Field(
        None,
        description=(
            "Context length from --max-model-len when set to a concrete value "
            "(None when -1/absent, meaning model default)"
        ),
    )
    server_image: str | None = Field(
        None, description="Validated serving image from the artifact's model_container JSON"
    )
    entrypoint: str | None = Field(
        None, description="Validated entrypoint from the artifact's model_container JSON"
    )


class CatalogDeploymentConfig(BaseModel):
    """Deployment-relevant data for one catalog model.

    Aggregates model-level customProperties (sizing, precision, validation)
    with the validated serving args from the model's performance-metrics
    artifacts. Sparse or non-validated models carry None fields so callers
    can fall back to heuristics per-field.
    """

    model_name: str = Field(
        ..., description="Catalog model name (e.g., 'RedHatAI/gemma-4-26B-A4B-it')"
    )
    storage_uri: str | None = Field(None, description="Model artifact storage URI (usually oci://)")
    size: str | None = Field(None, description="Parameter count description (e.g., '26.5B params')")
    tensor_type: str | None = Field(None, description="Precision (e.g., 'BF16')")
    min_vram_gb: float | None = Field(
        None, description="Minimum GPU memory in GB as validated (replaces heuristic estimates)"
    )
    variant_group_id: str | None = Field(
        None, description="Groups quantization variants of the same base model"
    )
    validated_on: list[str] | None = Field(
        None, description="Products/versions the model was validated on (e.g., ['RHOAI 3.5'])"
    )
    tasks: list[str] = Field(
        default_factory=list, description="Supported tasks from the model payload"
    )
    validated_tasks: list[str] = Field(
        default_factory=list, description="Tasks with explicit validation"
    )
    vllm_args: list[str] | None = Field(
        None,
        description="Validated vLLM CLI args from the selected perf artifact (best match)",
    )
    max_model_len: int | None = Field(
        None, description="Context length from the selected perf artifact's --max-model-len"
    )
    server_image: str | None = Field(
        None, description="Validated serving image from the selected perf artifact"
    )
    perf_artifacts: list[CatalogPerfArtifact] = Field(
        default_factory=list,
        description="All performance-metrics rows for the model (per hardware/config)",
    )
    deployment_template: dict[str, Any] | None = Field(
        None,
        description=(
            "Reserved for future InferenceService/ServingRuntime YAML templates from "
            "the catalog (not shipped today; servingConfig exists on some models)"
        ),
    )


class CatalogBenchmarkContent(BaseModel):
    """Benchmark content extracted from a catalog model's README.

    Model Catalog stores benchmark/evaluation data as markdown in the README
    field rather than as structured key-value custom properties. This model
    holds the extracted benchmark-relevant sections for the LLM agent to
    interpret.
    """

    model_name: str = Field(..., description="Name of the catalog model")
    provider: str | None = Field(None, description="Model provider (e.g., 'Meta', 'Mistral AI')")
    sections: list[dict[str, str]] = Field(
        default_factory=list,
        description='Benchmark-relevant README sections [{"heading": "...", "content": "..."}]',
    )
    source: str = Field("model_catalog", description="Data source identifier")
    has_benchmark_content: bool = Field(
        False, description="Whether any benchmark sections were found"
    )


class CatalogSource(BaseModel):
    """Source/category in the Model Catalog.

    Sources group models by validation status or provider, such as
    'Red Hat AI validated' or 'Community'.
    """

    id: str = Field(..., description="Source ID for API calls (e.g., 'redhat_ai_validated_models')")
    name: str = Field(..., description="Source name")
    label: str = Field(..., description="Source label/display name")
    model_count: int = Field(0, description="Number of models from this source")
    description: str | None = Field(None, description="Source description")
