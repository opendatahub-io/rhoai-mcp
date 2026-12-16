"""Tests for Model Catalog models."""

from rhoai_mcp.domains.model_registry.catalog_models import (
    CatalogBenchmarkContent,
    CatalogDeploymentConfig,
    CatalogModel,
    CatalogModelArtifact,
    CatalogPerfArtifact,
    CatalogSource,
)


class TestCatalogModelArtifact:
    """Test CatalogModelArtifact model."""

    def test_artifact_creation_minimal(self) -> None:
        """Test creating an artifact with minimal fields."""
        artifact = CatalogModelArtifact(uri="s3://bucket/model.safetensors")

        assert artifact.uri == "s3://bucket/model.safetensors"
        assert artifact.format is None
        assert artifact.size is None
        assert artifact.quantization is None

    def test_artifact_creation_full(self) -> None:
        """Test creating an artifact with all fields."""
        artifact = CatalogModelArtifact(
            uri="oci://registry.example.com/models/llama-7b:v1",
            format="safetensors",
            size="7.5 GB",
            quantization="fp16",
        )

        assert artifact.uri == "oci://registry.example.com/models/llama-7b:v1"
        assert artifact.format == "safetensors"
        assert artifact.size == "7.5 GB"
        assert artifact.quantization == "fp16"


class TestCatalogModel:
    """Test CatalogModel model."""

    def test_model_creation_minimal(self) -> None:
        """Test creating a model with minimal required fields."""
        model = CatalogModel(
            name="granite-3b",
            source_label="Red Hat AI validated",
        )

        assert model.name == "granite-3b"
        assert model.source_label == "Red Hat AI validated"
        assert model.description is None
        assert model.provider is None
        assert model.task_type is None
        assert model.tags == []
        assert model.artifacts == []

    def test_model_creation_full(self) -> None:
        """Test creating a model with all fields."""
        artifact = CatalogModelArtifact(
            uri="oci://registry/models/mistral-7b:latest",
            format="safetensors",
            size="14.5 GB",
        )

        model = CatalogModel(
            name="mistral-7b-instruct-v0.3",
            description="Mistral 7B Instruct fine-tuned model",
            provider="Mistral AI",
            source_label="Red Hat AI validated",
            task_type="text-generation",
            tags=["llm", "instruct", "7b"],
            size="7B parameters",
            license="Apache 2.0",
            artifacts=[artifact],
            long_description="Extended description with more details...",
            readme="# Mistral 7B Instruct\n\nModel readme content...",
        )

        assert model.name == "mistral-7b-instruct-v0.3"
        assert model.description == "Mistral 7B Instruct fine-tuned model"
        assert model.provider == "Mistral AI"
        assert model.source_label == "Red Hat AI validated"
        assert model.task_type == "text-generation"
        assert model.tags == ["llm", "instruct", "7b"]
        assert model.size == "7B parameters"
        assert model.license == "Apache 2.0"
        assert len(model.artifacts) == 1
        assert model.artifacts[0].uri == "oci://registry/models/mistral-7b:latest"
        assert model.long_description is not None
        assert model.readme is not None

    def test_model_with_multiple_artifacts(self) -> None:
        """Test model with multiple artifacts."""
        artifacts = [
            CatalogModelArtifact(uri="s3://bucket/model-fp16.safetensors", format="safetensors"),
            CatalogModelArtifact(uri="s3://bucket/model-int8.gguf", format="gguf", quantization="int8"),
        ]

        model = CatalogModel(
            name="llama-2-7b",
            source_label="Community",
            artifacts=artifacts,
        )

        assert len(model.artifacts) == 2
        assert model.artifacts[0].format == "safetensors"
        assert model.artifacts[1].quantization == "int8"


class TestCatalogSource:
    """Test CatalogSource model."""

    def test_source_creation_minimal(self) -> None:
        """Test creating a source with required fields."""
        source = CatalogSource(
            id="rhoai_validated",
            name="rhoai",
            label="Red Hat AI validated",
        )

        assert source.id == "rhoai_validated"
        assert source.name == "rhoai"
        assert source.label == "Red Hat AI validated"
        assert source.model_count == 0  # Default
        assert source.description is None

    def test_source_creation_full(self) -> None:
        """Test creating a source with all fields."""
        source = CatalogSource(
            id="community_models",
            name="community",
            label="Community",
            model_count=42,
            description="Community-contributed models",
        )

        assert source.id == "community_models"
        assert source.name == "community"
        assert source.label == "Community"
        assert source.model_count == 42
        assert source.description == "Community-contributed models"


class TestCatalogBenchmarkContent:
    """Test CatalogBenchmarkContent model."""

    def test_creation_minimal(self) -> None:
        """Test creating benchmark content with minimal fields."""
        content = CatalogBenchmarkContent(model_name="test-model")

        assert content.model_name == "test-model"
        assert content.provider is None
        assert content.sections == []
        assert content.source == "model_catalog"
        assert content.has_benchmark_content is False

    def test_creation_full(self) -> None:
        """Test creating benchmark content with all fields."""
        sections = [
            {"heading": "Evaluation Results", "content": "| MMLU | 72.3 |"},
            {"heading": "Performance", "content": "| A100 | 1500 tokens/s |"},
        ]

        content = CatalogBenchmarkContent(
            model_name="granite-3.1-8b-instruct",
            provider="IBM",
            sections=sections,
            source="model_catalog",
            has_benchmark_content=True,
        )

        assert content.model_name == "granite-3.1-8b-instruct"
        assert content.provider == "IBM"
        assert len(content.sections) == 2
        assert content.sections[0]["heading"] == "Evaluation Results"
        assert content.source == "model_catalog"
        assert content.has_benchmark_content is True

    def test_default_source(self) -> None:
        """Test that source defaults to model_catalog."""
        content = CatalogBenchmarkContent(model_name="test")

        assert content.source == "model_catalog"

    def test_empty_sections_not_benchmark(self) -> None:
        """Test that empty sections means no benchmark content."""
        content = CatalogBenchmarkContent(
            model_name="test",
            sections=[],
            has_benchmark_content=False,
        )

        assert content.has_benchmark_content is False
        assert content.sections == []


class TestCatalogPerfArtifact:
    """Test CatalogPerfArtifact model."""

    def test_perf_minimal(self) -> None:
        """Test creating a perf artifact with only identity fields."""
        perf = CatalogPerfArtifact(
            model_id="RedHatAI/gemma-4-26B-A4B-it",
            hardware_type="H100",
            hardware_count=1,
        )

        assert perf.model_id == "RedHatAI/gemma-4-26B-A4B-it"
        assert perf.hardware_type == "H100"
        assert perf.hardware_count == 1
        assert perf.hardware_configuration is None
        assert perf.ttft_mean is None
        assert perf.itl_p99 is None
        assert perf.e2e_p95 is None
        assert perf.tps_mean is None
        assert perf.vllm_args is None
        assert perf.max_model_len is None
        assert perf.server_image is None
        assert perf.entrypoint is None

    def test_perf_full(self) -> None:
        """Test creating a perf artifact with all fields populated."""
        percentiles = {f"{p}_{s}": 100.0 for p in ("ttft", "itl", "e2e", "tps")
                       for s in ("mean", "p90", "p95", "p99")}
        perf = CatalogPerfArtifact(
            model_id="RedHatAI/gemma-4-26B-A4B-it",
            hardware_type="H100",
            hardware_count=2,
            hardware_configuration="H100 x 2",
            framework_type="vllm",
            framework_version="3.5.0-ea.2",
            mean_input_tokens=524.9,
            mean_output_tokens=256.0,
            requests_per_second=7.0,
            use_case="chat",
            deployment_type="local",
            scenario_id="c31a8cd8",
            config_id="0969d920",
            cold_start_time_to_load_seconds=258.9,
            vllm_args=["--tensor-parallel-size=2"],
            max_model_len=None,
            server_image="registry.redhat.io/rhaii/vllm-cuda-rhel9:3.5.0",
            entrypoint="vllm serve /models",
            **percentiles,
        )

        assert perf.hardware_configuration == "H100 x 2"
        assert perf.framework_version == "3.5.0-ea.2"
        assert perf.ttft_p99 == 100.0
        assert perf.cold_start_time_to_load_seconds == 258.9
        assert perf.vllm_args == ["--tensor-parallel-size=2"]
        assert len(percentiles) == 16  # all 16 percentile fields accepted


class TestCatalogDeploymentConfig:
    """Test CatalogDeploymentConfig model."""

    def test_config_minimal(self) -> None:
        """Test creating a deployment config with only the model name."""
        config = CatalogDeploymentConfig(model_name="granite-3b")

        assert config.model_name == "granite-3b"
        assert config.storage_uri is None
        assert config.size is None
        assert config.tensor_type is None
        assert config.min_vram_gb is None
        assert config.variant_group_id is None
        assert config.validated_on is None
        assert config.tasks == []
        assert config.validated_tasks == []
        assert config.vllm_args is None
        assert config.max_model_len is None
        assert config.server_image is None
        assert config.perf_artifacts == []
        assert config.deployment_template is None

    def test_config_full(self) -> None:
        """Test creating a deployment config with all fields."""
        perf = CatalogPerfArtifact(
            model_id="RedHatAI/gemma-4-26B-A4B-it",
            hardware_type="H100",
            hardware_count=2,
        )
        config = CatalogDeploymentConfig(
            model_name="RedHatAI/gemma-4-26B-A4B-it",
            storage_uri="oci://registry.redhat.io/rhai/modelcar-gemma:3.0",
            size="26.5B params",
            tensor_type="BF16",
            min_vram_gb=59.4,
            variant_group_id="4bd338cf",
            validated_on=["RHOAI 3.5", "vLLM 0.24.0"],
            tasks=["text-to-text", "tool-calling"],
            validated_tasks=["tool-calling"],
            vllm_args=["--trust-remote-code"],
            max_model_len=32768,
            server_image="registry.redhat.io/rhaii/vllm-cuda-rhel9:3.5.0",
            perf_artifacts=[perf],
        )

        assert config.min_vram_gb == 59.4
        assert config.validated_on == ["RHOAI 3.5", "vLLM 0.24.0"]
        assert config.perf_artifacts[0].hardware_type == "H100"
