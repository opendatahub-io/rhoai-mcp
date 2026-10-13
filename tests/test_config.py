"""Tests for configuration module."""

from pathlib import Path

import pytest

from rhoai_mcp.config import (
    AuthMode,
    LogLevel,
    OIDCKubeAuthStrategy,
    OIDCTokenMode,
    PlannerMode,
    RHOAIConfig,
    TransportMode,
)


class TestRHOAIConfig:
    """Tests for RHOAIConfig."""

    def test_default_values(self):
        """Test default configuration values."""
        config = RHOAIConfig()

        assert config.auth_mode == AuthMode.AUTO
        assert config.transport == TransportMode.STDIO
        assert config.host == "127.0.0.1"
        assert config.port == 8000
        assert config.enable_dangerous_operations is False
        assert config.read_only_mode is False
        assert config.log_level == LogLevel.INFO

    def test_auth_mode_token_validation(self):
        """Test token auth mode validation."""
        config = RHOAIConfig(
            auth_mode=AuthMode.TOKEN,
            api_server="https://api.cluster.example.com:6443",
            api_token="sha256~token",
        )

        # Should not raise
        warnings = config.validate_auth_config()
        assert len(warnings) == 0

    def test_auth_mode_token_missing_server(self):
        """Test token auth mode without server raises error."""
        config = RHOAIConfig(
            auth_mode=AuthMode.TOKEN,
            api_token="sha256~token",
        )

        with pytest.raises(ValueError, match="api_server is required"):
            config.validate_auth_config()

    def test_auth_mode_token_missing_token(self):
        """Test token auth mode without token raises error."""
        config = RHOAIConfig(
            auth_mode=AuthMode.TOKEN,
            api_server="https://api.cluster.example.com:6443",
        )

        with pytest.raises(ValueError, match="api_token is required"):
            config.validate_auth_config()

    def test_is_operation_allowed_read_only(self):
        """Test read-only mode blocks write operations."""
        config = RHOAIConfig(read_only_mode=True)

        allowed, reason = config.is_operation_allowed("create")
        assert allowed is False
        assert "Read-only" in reason

        allowed, reason = config.is_operation_allowed("delete")
        assert allowed is False

        # Read should still be allowed
        allowed, reason = config.is_operation_allowed("get")
        assert allowed is True

    def test_is_operation_allowed_dangerous_disabled(self):
        """Test dangerous operations disabled by default."""
        config = RHOAIConfig(enable_dangerous_operations=False)

        allowed, reason = config.is_operation_allowed("delete")
        assert allowed is False
        assert "Dangerous operations are disabled" in reason

        # Non-dangerous operations should be allowed
        allowed, reason = config.is_operation_allowed("create")
        assert allowed is True

    def test_is_operation_allowed_dangerous_enabled(self):
        """Test dangerous operations when enabled."""
        config = RHOAIConfig(enable_dangerous_operations=True)

        allowed, reason = config.is_operation_allowed("delete")
        assert allowed is True
        assert reason is None

    def test_effective_kubeconfig_path_default(self):
        """Test default kubeconfig path."""
        config = RHOAIConfig()
        expected = Path.home() / ".kube" / "config"
        assert config.effective_kubeconfig_path == expected

    def test_effective_kubeconfig_path_explicit(self):
        """Test explicit kubeconfig path."""
        config = RHOAIConfig(kubeconfig_path="/custom/kubeconfig")
        assert config.effective_kubeconfig_path == Path("/custom/kubeconfig")

    def test_effective_kubeconfig_path_env(self, monkeypatch):
        """Test kubeconfig path from environment."""
        monkeypatch.setenv("KUBECONFIG", "/env/kubeconfig")
        config = RHOAIConfig()
        assert config.effective_kubeconfig_path == Path("/env/kubeconfig")

    def test_env_prefix(self, monkeypatch):
        """Test environment variable prefix."""
        monkeypatch.setenv("RHOAI_MCP_LOG_LEVEL", "DEBUG")
        monkeypatch.setenv("RHOAI_MCP_PORT", "9000")

        config = RHOAIConfig()
        assert config.log_level == LogLevel.DEBUG
        assert config.port == 9000

    def test_enabled_plugins_default(self, monkeypatch):
        """Test enabled_plugins defaults to a curated subset."""
        monkeypatch.delenv("RHOAI_MCP_ENABLED_PLUGINS", raising=False)
        config = RHOAIConfig(_env_file=None)
        assert config.enabled_plugins == [
            "projects",
            "connections",
            "storage",
            "planner-composites",
            "model_registry",
            "inference",
            "automl",
            "maas",
            "cluster-composites",
            "meta-composites",
        ]

    def test_enabled_plugins_none_loads_all(self, monkeypatch):
        """Test enabled_plugins=None means all plugins are loaded."""
        monkeypatch.delenv("RHOAI_MCP_ENABLED_PLUGINS", raising=False)
        config = RHOAIConfig(enabled_plugins=None, _env_file=None)
        assert config.enabled_plugins is None

    def test_enabled_plugins_from_comma_separated_string(self):
        """Test parsing comma-separated string into list."""
        config = RHOAIConfig(enabled_plugins="projects,inference,training")
        assert config.enabled_plugins == ["projects", "inference", "training"]

    def test_enabled_plugins_strips_whitespace(self):
        """Test whitespace is stripped from plugin names."""
        config = RHOAIConfig(enabled_plugins=" projects , inference , training ")
        assert config.enabled_plugins == ["projects", "inference", "training"]

    def test_enabled_plugins_empty_string_returns_empty_list(self):
        """Test empty string returns empty list."""
        config = RHOAIConfig(enabled_plugins="")
        assert config.enabled_plugins == []

    def test_enabled_plugins_skips_empty_entries(self):
        """Test empty entries from extra commas are skipped."""
        config = RHOAIConfig(enabled_plugins="projects,,inference,")
        assert config.enabled_plugins == ["projects", "inference"]

    def test_enabled_plugins_from_list(self):
        """Test list input passes through unchanged."""
        config = RHOAIConfig(enabled_plugins=["projects", "inference"])
        assert config.enabled_plugins == ["projects", "inference"]

    def test_enabled_plugins_from_env(self, monkeypatch):
        """Test enabled_plugins from environment variable."""
        monkeypatch.setenv("RHOAI_MCP_ENABLED_PLUGINS", "projects,notebooks")
        config = RHOAIConfig()
        assert config.enabled_plugins == ["projects", "notebooks"]


class TestPlannerConfig:
    """Tests for Planner configuration."""

    def test_planner_mode_default_local(self) -> None:
        """Default Planner mode is local."""
        config = RHOAIConfig()
        assert config.planner_mode == PlannerMode.LOCAL

    def test_planner_mode_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Planner mode can be set via environment variable."""
        monkeypatch.setenv("RHOAI_MCP_PLANNER_MODE", "remote")
        config = RHOAIConfig()
        assert config.planner_mode == PlannerMode.REMOTE

    def test_planner_url_default(self) -> None:
        """Default Planner URL points to in-cluster service."""
        config = RHOAIConfig()
        assert config.planner_url == "http://backend.planner.svc.cluster.local:8000"

    def test_planner_url_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Planner URL can be set via environment variable."""
        monkeypatch.setenv("RHOAI_MCP_PLANNER_URL", "http://localhost:9999")
        config = RHOAIConfig()
        assert config.planner_url == "http://localhost:9999"

    def test_planner_timeout_default(self) -> None:
        """Default Planner timeout is applied."""
        config = RHOAIConfig()
        assert config.planner_timeout == 120

    def test_planner_timeout_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Planner timeout can be set via environment variable."""
        monkeypatch.setenv("RHOAI_MCP_PLANNER_TIMEOUT", "300")
        config = RHOAIConfig()
        assert config.planner_timeout == 300

    def test_planner_timeout_below_minimum(self) -> None:
        """Planner timeout rejects values below minimum."""
        with pytest.raises(ValueError):
            RHOAIConfig(planner_timeout=9)

    def test_planner_timeout_above_maximum(self) -> None:
        """Planner timeout rejects values above maximum."""
        with pytest.raises(ValueError):
            RHOAIConfig(planner_timeout=601)

    def test_planner_model_catalog_url_default_none(self) -> None:
        """Model Catalog URL defaults to None."""
        config = RHOAIConfig()
        assert config.planner_model_catalog_url is None

    def test_planner_model_catalog_url_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Model Catalog URL can be set via environment variable."""
        monkeypatch.setenv("RHOAI_MCP_PLANNER_MODEL_CATALOG_URL", "https://catalog.example.com")
        config = RHOAIConfig()
        assert config.planner_model_catalog_url == "https://catalog.example.com"


class TestOIDCConfig:
    """Tests for OIDC configuration."""

    def test_oidc_disabled_by_default(self) -> None:
        """OIDC is disabled by default."""
        config = RHOAIConfig()
        assert config.oidc_enabled is False

    def test_oidc_issuer_url_default_none(self) -> None:
        """OIDC issuer URL defaults to None."""
        config = RHOAIConfig()
        assert config.oidc_issuer_url is None

    def test_oidc_audience_default(self) -> None:
        """OIDC audience defaults to 'rhoai-mcp'."""
        config = RHOAIConfig()
        assert config.oidc_audience == "rhoai-mcp"

    def test_oidc_username_claim_default(self) -> None:
        """OIDC username claim defaults to 'preferred_username'."""
        config = RHOAIConfig()
        assert config.oidc_username_claim == "preferred_username"

    def test_oidc_groups_claim_default(self) -> None:
        """OIDC groups claim defaults to 'groups'."""
        config = RHOAIConfig()
        assert config.oidc_groups_claim == "groups"

    def test_oidc_jwks_cache_ttl_default(self) -> None:
        """OIDC JWKS cache TTL defaults to 3600 seconds."""
        config = RHOAIConfig()
        assert config.oidc_jwks_cache_ttl == 3600

    def test_oidc_required_scopes_default_none(self) -> None:
        """OIDC required scopes defaults to None."""
        config = RHOAIConfig()
        assert config.oidc_required_scopes is None

    def test_oidc_required_scopes_from_comma_separated(self) -> None:
        """OIDC required scopes can be parsed from comma-separated string."""
        config = RHOAIConfig(oidc_required_scopes="openid,profile")
        assert config.oidc_required_scopes == ["openid", "profile"]

    def test_oidc_enabled_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """OIDC can be enabled via environment variable."""
        monkeypatch.setenv("RHOAI_MCP_OIDC_ENABLED", "true")
        config = RHOAIConfig()
        assert config.oidc_enabled is True

    def test_oidc_issuer_url_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """OIDC issuer URL can be set via environment variable."""
        monkeypatch.setenv(
            "RHOAI_MCP_OIDC_ISSUER_URL", "https://keycloak.example.com/auth/realms/rhoai"
        )
        config = RHOAIConfig()
        assert config.oidc_issuer_url == "https://keycloak.example.com/auth/realms/rhoai"

    def test_validate_oidc_enabled_without_issuer_raises(self) -> None:
        """Validation fails if OIDC is enabled without issuer URL."""
        config = RHOAIConfig(oidc_enabled=True, transport=TransportMode.SSE)
        with pytest.raises(ValueError, match="oidc_issuer_url is required"):
            config.validate_oidc_config()

    def test_validate_oidc_disabled_skips_validation(self) -> None:
        """Validation skips OIDC checks when OIDC is disabled."""
        config = RHOAIConfig(oidc_enabled=False)
        # Should not raise
        config.validate_oidc_config()

    def test_validate_oidc_enabled_with_issuer_passes(self) -> None:
        """Validation passes when OIDC is enabled with issuer URL."""
        config = RHOAIConfig(
            oidc_enabled=True,
            oidc_issuer_url="https://keycloak.example.com/auth/realms/rhoai",
            oidc_kube_auth_strategy="impersonation",
            transport=TransportMode.SSE,
        )
        # Should not raise
        config.validate_oidc_config()

    def test_validate_oidc_rejects_stdio_transport(self) -> None:
        """Validation fails if OIDC is used with stdio transport."""
        config = RHOAIConfig(
            oidc_enabled=True,
            oidc_issuer_url="https://keycloak.example.com/auth/realms/rhoai",
            transport=TransportMode.STDIO,
        )
        with pytest.raises(ValueError, match="OIDC.*not supported.*stdio"):
            config.validate_oidc_config()

    def test_oidc_token_mode_default_jwt(self) -> None:
        """OIDC token mode defaults to jwt."""
        config = RHOAIConfig()
        assert config.oidc_token_mode == OIDCTokenMode.JWT

    def test_oidc_token_mode_token_review(self) -> None:
        """OIDC token mode can be set to token-review."""
        config = RHOAIConfig(oidc_token_mode="token-review")
        assert config.oidc_token_mode == OIDCTokenMode.TOKEN_REVIEW

    def test_oidc_token_mode_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """OIDC token mode can be set via environment variable."""
        monkeypatch.setenv("RHOAI_MCP_OIDC_TOKEN_MODE", "token-review")
        config = RHOAIConfig()
        assert config.oidc_token_mode == OIDCTokenMode.TOKEN_REVIEW

    def test_oidc_ocp_api_url_default_none(self) -> None:
        """OCP API URL defaults to None."""
        config = RHOAIConfig()
        assert config.oidc_ocp_api_url is None

    def test_oidc_ocp_api_url_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """OCP API URL can be set via environment variable."""
        monkeypatch.setenv("RHOAI_MCP_OIDC_OCP_API_URL", "https://api.cluster.example.com:6443")
        config = RHOAIConfig()
        assert config.oidc_ocp_api_url == "https://api.cluster.example.com:6443"

    def test_validate_oidc_token_review_without_issuer_passes(self) -> None:
        """Validation passes for token-review mode without issuer URL."""
        config = RHOAIConfig(
            oidc_enabled=True,
            oidc_token_mode="token-review",
            transport=TransportMode.SSE,
        )
        config.validate_oidc_config()

    def test_validate_oidc_jwt_without_issuer_raises(self) -> None:
        """Validation fails for jwt mode without issuer URL."""
        config = RHOAIConfig(
            oidc_enabled=True,
            oidc_token_mode="jwt",
            transport=TransportMode.SSE,
        )
        with pytest.raises(ValueError, match="oidc_issuer_url is required"):
            config.validate_oidc_config()

    def test_validate_oidc_token_review_rejects_stdio(self) -> None:
        """Validation fails for token-review mode with stdio transport."""
        config = RHOAIConfig(
            oidc_enabled=True,
            oidc_token_mode="token-review",
            transport=TransportMode.STDIO,
        )
        with pytest.raises(ValueError, match="not supported.*stdio"):
            config.validate_oidc_config()


class TestOIDCKubeAuthStrategy:
    """Tests for OIDCKubeAuthStrategy configuration."""

    def test_default_is_user_token(self) -> None:
        """Default oidc_kube_auth_strategy is user-token."""
        config = RHOAIConfig()
        assert config.oidc_kube_auth_strategy == OIDCKubeAuthStrategy.USER_TOKEN

    def test_accepts_user_token(self) -> None:
        """oidc_kube_auth_strategy accepts 'user-token' string."""
        config = RHOAIConfig(oidc_kube_auth_strategy="user-token")
        assert config.oidc_kube_auth_strategy == OIDCKubeAuthStrategy.USER_TOKEN

    def test_accepts_impersonation(self) -> None:
        """oidc_kube_auth_strategy accepts 'impersonation' string."""
        config = RHOAIConfig(oidc_kube_auth_strategy="impersonation")
        assert config.oidc_kube_auth_strategy == OIDCKubeAuthStrategy.IMPERSONATION

    def test_jwt_plus_user_token_raises(self) -> None:
        """Validation fails for jwt token mode with user-token strategy."""
        config = RHOAIConfig(
            oidc_enabled=True,
            oidc_issuer_url="https://idp.example.com",
            oidc_token_mode="jwt",
            oidc_kube_auth_strategy="user-token",
            transport=TransportMode.SSE,
        )
        with pytest.raises(ValueError, match="not compatible with"):
            config.validate_oidc_config()

    def test_token_review_plus_user_token_passes(self) -> None:
        """Validation passes for token-review mode with user-token strategy."""
        config = RHOAIConfig(
            oidc_enabled=True,
            oidc_token_mode="token-review",
            oidc_kube_auth_strategy="user-token",
            transport=TransportMode.SSE,
        )
        config.validate_oidc_config()  # Should not raise


class TestStatelessHttpConfig:
    """Tests for the stateless_http configuration (Streamable HTTP only)."""

    def test_stateless_http_defaults_false(self) -> None:
        """Default is stateful: in-memory sessions, sticky routing required."""
        config = RHOAIConfig(transport=TransportMode.STREAMABLE_HTTP)
        assert config.stateless_http is False

    def test_stateless_http_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """RHOAI_MCP_STATELESS_HTTP=true enables stateless operation."""
        monkeypatch.setenv("RHOAI_MCP_STATELESS_HTTP", "true")
        config = RHOAIConfig(transport=TransportMode.STREAMABLE_HTTP)
        assert config.stateless_http is True

    def test_validate_stateless_rejects_stdio(self) -> None:
        """Validation fails if stateless_http is set with stdio transport."""
        config = RHOAIConfig(stateless_http=True, transport=TransportMode.STDIO)
        with pytest.raises(ValueError, match="stateless_http.*streamable-http"):
            config.validate_stateless_config()

    def test_validate_stateless_rejects_sse(self) -> None:
        """Validation fails if stateless_http is set with the legacy SSE transport."""
        config = RHOAIConfig(stateless_http=True, transport=TransportMode.SSE)
        with pytest.raises(ValueError, match="stateless_http.*streamable-http"):
            config.validate_stateless_config()

    def test_validate_stateless_accepts_streamable_http(self) -> None:
        """Validation passes for stateless_http with streamable-http transport."""
        config = RHOAIConfig(stateless_http=True, transport=TransportMode.STREAMABLE_HTTP)
        config.validate_stateless_config()  # Should not raise

    def test_validate_stateless_noop_when_disabled(self) -> None:
        """Validation is a no-op when stateless_http is false, any transport."""
        config = RHOAIConfig(stateless_http=False, transport=TransportMode.STDIO)
        config.validate_stateless_config()  # Should not raise
