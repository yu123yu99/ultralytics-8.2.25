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
    manager.discover_and_load()

    assert "demo_runtime" in manager.plugins
    assert manager.plugins["demo_runtime"].enabled is False
    manager.enable_all()
    assert manager.plugins["demo_runtime"].enabled is True
