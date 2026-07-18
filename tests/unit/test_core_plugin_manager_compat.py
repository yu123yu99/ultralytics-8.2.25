from textwrap import dedent

from yolov8.core.plugin_manager import PluginManager


class _RootCfg:
    def __init__(self, root):
        self._root = root

    def get(self, key, default=None):
        if key == "paths.root":
            return str(self._root)
        return default


def test_core_plugin_manager_loads_plugins_baseplugin_subclasses(tmp_path):
    plugin_dir = tmp_path / "yolov8" / "plugins"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "demo_runtime_plugin.py").write_text(
        dedent(
            """
            from yolov8.plugins import BasePlugin


            class DemoRuntimePlugin(BasePlugin):
                name = "demo_runtime"
                version = "2.0.0"

                def __init__(self):
                    super().__init__(None)

                def start(self):
                    self._enabled = True

                def stop(self):
                    self._enabled = False
            """
        ),
        encoding="utf-8",
    )

    manager = PluginManager(cfg=_RootCfg(tmp_path))
    loaded = manager.discover_and_load()

    assert loaded == ["demo_runtime"]
    assert "demo_runtime" in manager.plugins
    assert manager.plugins["demo_runtime"].enabled is False
    assert manager.enable_all() == ["demo_runtime"]
    assert manager.plugins["demo_runtime"].enabled is True


def test_core_plugin_manager_supports_virtual_plugins_and_deduplicates_aliases(
    tmp_path,
):
    plugin_dir = tmp_path / "yolov8" / "plugins"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "virtual_runtime.py").write_text(
        dedent(
            """
            from yolov8.plugins import BasePlugin


            class VirtualRuntime:
                def __init__(self, cfg):
                    self.cfg = cfg
                    self._enabled = False
                    self.stop_calls = 0

                def start(self):
                    self._enabled = True

                def stop(self):
                    self.stop_calls += 1
                    self._enabled = False


            BasePlugin.register(VirtualRuntime)
            VirtualAlias = VirtualRuntime
            """
        ),
        encoding="utf-8",
    )

    config = _RootCfg(tmp_path)
    manager = PluginManager(cfg=config)

    assert manager.discover_and_load() == ["VirtualRuntime"]
    instance = manager.plugins["VirtualRuntime"]
    assert instance.cfg is config
    assert manager.enable_all() == ["VirtualRuntime"]
    assert instance._enabled is True

    assert manager.unload_plugin("VirtualRuntime") is True
    assert instance.stop_calls == 1
    assert manager.unload_plugin("VirtualRuntime") is False


def test_core_plugin_manager_ignores_runtime_cache_and_non_plugin_directories(
    tmp_path,
    caplog,
):
    plugin_dir = tmp_path / "yolov8" / "plugins"
    (plugin_dir / "__pycache__").mkdir(parents=True)
    (plugin_dir / "audio").mkdir()
    (plugin_dir / ".scratch").mkdir()

    manager = PluginManager(cfg=_RootCfg(tmp_path))
    caplog.set_level("ERROR")

    assert manager.discover_and_load() == []
    assert not caplog.records


def test_core_plugin_manager_loads_package_plugins(tmp_path):
    package_dir = tmp_path / "yolov8" / "plugins" / "packaged"
    package_dir.mkdir(parents=True)
    (package_dir / "__init__.py").write_text(
        dedent(
            """
            from yolov8.plugins import BasePlugin


            class PackagedPlugin(BasePlugin):
                name = "packaged"

                def __init__(self, cfg):
                    super().__init__(cfg)

                def start(self):
                    self._enabled = True

                def stop(self):
                    self._enabled = False
            """
        ),
        encoding="utf-8",
    )

    manager = PluginManager(cfg=_RootCfg(tmp_path))

    assert manager.discover_and_load() == ["packaged"]
    assert manager.plugins["packaged"].cfg is manager.cfg
