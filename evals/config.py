"""Configuration for RHOAI MCP evaluation framework."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_JUDGE_MODEL = "rits/zai-org/glm-5-3"


class LLMProvider(StrEnum):
    """LLM provider for the judge LLM."""

    OPENAI = "openai"
    ENMAAS = "enmaas"
    VLLM = "vllm"
    AZURE = "azure"
    ANTHROPIC = "anthropic"
    ANTHROPIC_VERTEX = "anthropic-vertex"
    GOOGLE_GENAI = "google-genai"
    GOOGLE_VERTEX = "google-vertex"


class ClusterMode(StrEnum):
    """Whether to use mock or live K8s cluster."""

    MOCK = "mock"
    LIVE = "live"


class EvalConfig(BaseSettings):
    """Configuration for RHOAI MCP evaluation runs.

    Loaded from environment variables with RHOAI_EVAL_ prefix
    or from a .env.eval file.
    """

    model_config = SettingsConfigDict(
        env_prefix="RHOAI_EVAL_",
        env_file=".env.eval",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LCS endpoint settings (replaces agent LLM settings)
    lcs_url: str = Field(
        default="http://localhost:8443",
        description="Lightspeed Core Stack REST API endpoint",
    )
    lcs_timeout: int = Field(
        default=300,
        ge=30,
        le=600,
        description="HTTP timeout in seconds for LCS queries",
    )

    # rhoai-mcp endpoint (for tool schema discovery)
    rhoai_mcp_url: str = Field(
        default="http://localhost:8000",
        description="rhoai-mcp server endpoint for tool schema discovery",
    )
    rhoai_mcp_transport: str = Field(
        default="streamable-http",
        description="MCP transport: 'streamable-http' or 'sse'",
    )

    # Judge LLM settings (for DeepEval metrics)
    eval_model: str = Field(
        default="gemini-2.5-flash",
        description="Model name for the DeepEval judge LLM",
    )
    eval_model_base_url: str | None = Field(
        default=None,
        description="Base URL for the judge model endpoint",
    )
    eval_api_key: str = Field(
        default="",
        description="API key for the judge LLM",
    )
    eval_reasoning_effort: str | None = Field(
        default=None,
        description="Reasoning effort for an OpenAI-compatible judge; empty omits it",
    )

    # Judge LLM provider
    eval_provider: LLMProvider = Field(
        default=LLMProvider.GOOGLE_VERTEX,
        description="LLM provider for the DeepEval judge",
    )

    # Vertex AI settings (for anthropic-vertex and google-vertex providers)
    vertex_project_id: str | None = Field(
        default=None,
        description="Google Cloud project ID for Vertex AI",
    )
    vertex_location: str = Field(
        default="us-central1",
        description="Google Cloud region for Vertex AI",
    )

    # Cluster settings
    cluster_mode: ClusterMode = Field(
        default=ClusterMode.MOCK,
        description="Whether to use mock or live K8s cluster",
    )

    # Metric thresholds
    mcp_use_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum score for MCPUseMetric",
    )
    task_completion_threshold: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Minimum score for MCPTaskCompletionMetric",
    )

    @property
    def judge_base_url(self) -> str | None:
        """Resolved endpoint, including the EnMaaS default, without credentials."""
        if self.eval_provider == LLMProvider.ENMAAS and not self.eval_model_base_url:
            from evals.agent.models import ENMAAS_BASE_URL

            return ENMAAS_BASE_URL
        return self.eval_model_base_url

    @property
    def judge_reasoning_effort(self) -> str | None:
        """Resolve effort only for the OpenAI-compatible judge wrapper."""
        if self.eval_provider != LLMProvider.ENMAAS and not (
            self.eval_provider in (LLMProvider.OPENAI, LLMProvider.VLLM, LLMProvider.AZURE)
            and self.eval_model_base_url
        ):
            return None
        if self.eval_reasoning_effort is not None:
            return self.eval_reasoning_effort or None
        if self.eval_provider == LLMProvider.ENMAAS and self.eval_model == DEFAULT_JUDGE_MODEL:
            return "low"
        return None
