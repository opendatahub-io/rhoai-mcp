"""Integration tests for pluggy-based plugin discovery."""

from unittest.mock import MagicMock


def test_plugin_manager_loads_core_plugins():
    """Verify PluginManager loads all core domain and composite plugins."""
    from rhoai_mcp.plugin_manager import PluginManager

    pm = PluginManager()
    count = pm.load_core_plugins()

    # Should load 11 core domain plugins + 4 composite plugins = 15 total
    assert count == 15
    assert len(pm.registered_plugins) == 15

    # Core domain plugins (10)
    expected_domains = {
        "projects",
        "notebooks",
        "inference",
        "automl",
        "pipelines",
        "connections",
        "storage",
        "training",
        "prompts",
        "model_registry",
        "maas",
    }
    # Composite plugins (4)
    expected_composites = {
        "cluster-composites",
        "training-composites",
        "meta-composites",
        "planner-composites",
    }
    expected_plugins = expected_domains | expected_composites
    assert set(pm.registered_plugins.keys()) == expected_plugins


def test_core_plugins_have_valid_metadata():
    """Verify all core and composite plugins provide valid metadata."""
    from rhoai_mcp.plugin_manager import PluginManager

    pm = PluginManager()
    pm.load_core_plugins()

    metadata_list = pm.get_all_metadata()
    assert len(metadata_list) == 15  # 11 domain + 4 composite

    for meta in metadata_list:
        assert meta.name
        assert meta.version
        assert meta.description
        assert meta.maintainer


def test_plugins_can_register_tools():
    """Verify plugins can register tools without error."""
    from rhoai_mcp.plugin_manager import PluginManager
    from rhoai_mcp.server import RHOAIServer

    pm = PluginManager()
    pm.load_core_plugins()

    mock_mcp = MagicMock()
    server = RHOAIServer()

    # Should not raise
    pm.register_all_tools(mock_mcp, server)


def test_plugins_can_register_resources():
    """Verify plugins can register resources without error."""
    from rhoai_mcp.plugin_manager import PluginManager
    from rhoai_mcp.server import RHOAIServer

    pm = PluginManager()
    pm.load_core_plugins()

    mock_mcp = MagicMock()
    server = RHOAIServer()

    # Should not raise
    pm.register_all_resources(mock_mcp, server)


def test_server_creates_plugin_manager():
    """Verify RHOAIServer creates and uses PluginManager with default config."""
    from unittest.mock import patch

    from rhoai_mcp.composites.registry import get_composite_plugins
    from rhoai_mcp.domains.registry import get_core_plugins
    from rhoai_mcp.server import RHOAIServer

    server = RHOAIServer()
    with patch.object(server, "startup"):
        mcp = server.create_mcp()  # noqa: F841

    assert server._plugin_manager is not None
    assert set(server.plugins.keys()) >= set(server._config.enabled_plugins)
    built_in_plugins = {
        plugin.rhoai_get_plugin_metadata().name
        for plugin in get_core_plugins() + get_composite_plugins()
    }
    # Intersect loaded plugins with built-ins to ignore external entry-point plugins,
    # then verify exactly the configured set was loaded (no excluded built-in sneaked in).
    assert set(server.plugins.keys()) & built_in_plugins == set(server._config.enabled_plugins)


def test_server_loads_all_plugins_when_none():
    """Verify RHOAIServer loads all plugins when enabled_plugins=None."""
    from unittest.mock import patch

    from rhoai_mcp.config import RHOAIConfig
    from rhoai_mcp.server import RHOAIServer

    config = RHOAIConfig(enabled_plugins=None)
    server = RHOAIServer(config=config)
    with patch.object(server, "startup"):
        mcp = server.create_mcp()  # noqa: F841

    assert server._plugin_manager is not None
    expected_plugins = {
        "projects",
        "notebooks",
        "inference",
        "automl",
        "maas",
        "pipelines",
        "connections",
        "storage",
        "training",
        "prompts",
        "model_registry",
        "cluster-composites",
        "training-composites",
        "meta-composites",
        "planner-composites",
    }
    assert set(server.plugins.keys()) >= expected_plugins


def test_external_plugins_discovered():
    """Verify external plugins are discovered via entry points.

    With the pluggy architecture, external plugins are discovered
    via load_setuptools_entrypoints. Currently no external plugins
    are registered, so this tests the mechanism works.
    """
    from rhoai_mcp.plugin_manager import PluginManager

    pm = PluginManager()

    # This should not raise even with no external plugins
    count = pm.load_entrypoint_plugins()

    # No external plugins registered currently
    assert count == 0


def test_get_core_plugins_returns_plugin_instances():
    """Verify get_core_plugins returns proper plugin instances."""
    from rhoai_mcp.domains.registry import get_core_plugins
    from rhoai_mcp.plugin import BasePlugin

    plugins = get_core_plugins()
    assert len(plugins) == 11  # Domain plugins only, composites are separate

    for plugin in plugins:
        assert isinstance(plugin, BasePlugin)
        # All should have hookimpl-decorated methods
        assert hasattr(plugin.rhoai_get_plugin_metadata, "rhoai_mcp_impl")


def test_get_composite_plugins_returns_plugin_instances():
    """Verify get_composite_plugins returns proper plugin instances."""
    from rhoai_mcp.composites.registry import get_composite_plugins
    from rhoai_mcp.plugin import BasePlugin

    plugins = get_composite_plugins()
    assert len(plugins) == 4  # cluster, training, meta, planner composites

    for plugin in plugins:
        assert isinstance(plugin, BasePlugin)
        # All should have hookimpl-decorated methods
        assert hasattr(plugin.rhoai_get_plugin_metadata, "rhoai_mcp_impl")
