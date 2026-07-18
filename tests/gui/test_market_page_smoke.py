import pytest
from yolov8.gui.widgets import market_page as market_page_module
from PySide6.QtWidgets import QFrame, QMainWindow, QWidget

from yolov8.utils.common.env_config import get_config_manager


class _ThemeConfig:
    def __init__(self, theme: str) -> None:
        self._theme = theme
        self._base = get_config_manager()

    def get(self, key, default=None):
        if key == "gui.theme":
            return self._theme
        return self._base.get(key, default)


def test_market_page_uses_extracted_helpers_and_sections(qtbot, monkeypatch):
    monkeypatch.setattr(market_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    page = market_page_module.MarketPage()
    qtbot.addWidget(page)
    page._populate_cards()

    assert page is not None
    assert market_page_module._PluginCard.__module__.endswith("market_page_helpers")
    assert page._setup_ui.__module__.endswith("market_page_sections")
    assert page._make_detail_panel.__module__.endswith("market_page_sections")
    assert len(page._cards) == len(market_page_module._BUILTIN_PLUGINS)
    assert page._selected_plugin is market_page_module._BUILTIN_PLUGINS[0]
    assert page._cards[page._selected_plugin["id"]]._is_selected is True
    assert page._empty_detail.isHidden() is True
    assert page._detail_scroll.isHidden() is False
    card_widget_count = page._card_layout.count()
    page._populate_cards()
    assert page._card_layout.count() == card_widget_count


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_market_page_uses_configured_theme_across_embedded_widgets(
    qtbot,
    monkeypatch,
    theme_name,
):
    config = _ThemeConfig(theme_name)
    monkeypatch.setattr(market_page_module, "get_config_manager", lambda: config)
    monkeypatch.setattr(market_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)

    page = market_page_module.MarketPage()
    qtbot.addWidget(page)
    page._populate_cards()

    theme = page._theme
    header = page.findChild(QWidget, "PluginMarketHeader")
    plugin_panel = page.findChild(QFrame, "PluginListPanel")
    assert theme.name == theme_name
    assert "QWidget#PluginMarketHeader" in header.styleSheet()
    assert "QWidget {" not in header.styleSheet()
    assert theme.surface in plugin_panel.styleSheet()
    first_card, second_card = list(page._cards.values())[:2]
    assert theme.surface in second_card.styleSheet()
    assert theme.rgba(first_card._plugin["color"], theme.subtle_opacity) in first_card.styleSheet()
    assert f'{first_card._plugin["color"]}15' not in first_card.styleSheet()
    assert theme.background in page._tts_settings.styleSheet()
    assert theme.background in page._gesture_settings.styleSheet()
    assert theme.background in page._voice_settings.styleSheet()
    assert page._tts_settings._save_btn.objectName() == "BtnSecondary"
    assert page._tts_settings._test_btn.objectName() == "BtnSecondary"
    assert page._gesture_settings._preview_btn.objectName() == "BtnSecondary"
    assert page._gesture_settings._save_btn.objectName() == "BtnSecondary"


def test_market_page_custom_plugin_can_start_without_import_module(qtbot, monkeypatch):
    monkeypatch.setattr(market_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    page = market_page_module.MarketPage()
    qtbot.addWidget(page)

    class _FakePlugin:
        def __init__(self, cfg=None):
            self.cfg = cfg
            self.started = False

        def start(self):
            self.started = True

        def stop(self):
            self.started = False

    plugin = {
        "id": "custom_demo",
        "name": "自定义插件",
        "version": "0.0.1",
        "author": "test",
        "category": "自定义",
        "description": "test plugin",
        "dependencies": [],
        "module": r"D:\\fake_plugin.py",
        "class": "_FakePlugin",
        "icon": "🔌",
        "color": "#6366F1",
        "status": "stopped",
        "_custom_cls": _FakePlugin,
    }
    card = market_page_module._PluginCard(plugin)
    page._cards[plugin["id"]] = card
    page._selected_plugin = plugin

    page._on_start_plugin()

    assert plugin["id"] in page._plugin_instances
    assert page._plugin_instances[plugin["id"]].started is True
    assert plugin["status"] == "running"


def test_market_dependency_check_uses_requirement_parser_and_import_overrides(monkeypatch):
    voice_plugin = next(plugin for plugin in market_page_module._BUILTIN_PLUGINS if plugin["id"] == "voice_assistant")
    checked_modules = []

    def module_available(module_name):
        checked_modules.append(module_name)
        return module_name != "whisper"

    monkeypatch.setattr(market_page_module, "_module_available", module_available)

    assert market_page_module._requirement_name(voice_plugin["dependencies"][0]) == "SpeechRecognition"
    assert market_page_module._missing_plugin_dependencies(voice_plugin) == voice_plugin["dependencies"]
    assert checked_modules == ["speech_recognition", "pyaudio", "whisper"]


def test_market_dependency_check_maps_opencv_package_to_cv2(monkeypatch):
    gesture_plugin = next(plugin for plugin in market_page_module._BUILTIN_PLUGINS if plugin["id"] == "gesture")
    checked_modules = []
    monkeypatch.setattr(
        market_page_module,
        "_module_available",
        lambda module_name: checked_modules.append(module_name) or True,
    )

    assert market_page_module._missing_plugin_dependencies(gesture_plugin) == []
    assert checked_modules == ["mediapipe", "cv2"]


def test_market_page_marks_business_managers_as_managed(qtbot, monkeypatch):
    monkeypatch.setattr(market_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    page = market_page_module.MarketPage()
    qtbot.addWidget(page)
    page._populate_cards()
    alert_plugin = next(plugin for plugin in market_page_module._BUILTIN_PLUGINS if plugin["id"] == "alert_rule")

    page._on_card_clicked(alert_plugin)

    assert alert_plugin["status"] == "managed"
    assert page._start_btn.isEnabled() is False
    assert page._stop_btn.isEnabled() is False
    assert "报警规则" in page._runtime_status.toolTip()


def test_market_page_detects_unexpected_plugin_exit(qtbot, monkeypatch):
    monkeypatch.setattr(market_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    page = market_page_module.MarketPage()
    qtbot.addWidget(page)

    class _StatefulPlugin:
        def __init__(self, cfg=None):
            self.is_running = False

        def start(self):
            self.is_running = True

        def stop(self):
            self.is_running = False

    plugin = {
        "id": "stateful_demo",
        "name": "状态插件",
        "version": "1.0.0",
        "author": "test",
        "category": "自定义",
        "description": "stateful plugin",
        "dependencies": [],
        "status": "stopped",
        "_custom_cls": _StatefulPlugin,
    }
    page._add_card(plugin)
    page._on_card_clicked(plugin)
    page._on_start_plugin()
    page._plugin_instances[plugin["id"]].is_running = False

    page._sync_runtime_states()

    assert plugin["id"] not in page._plugin_instances
    assert plugin["status"] == "error"
    assert "意外退出" in page._runtime_status.toolTip()


def test_market_page_displays_plugin_runtime_error_immediately(qtbot, monkeypatch):
    monkeypatch.setattr(market_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)

    class _Signal:
        def __init__(self):
            self.callback = None

        def connect(self, callback):
            self.callback = callback

        def emit(self, message):
            self.callback(message)

    class _Plugin:
        def __init__(self, cfg=None):
            self.runtime_error = _Signal()
            self.is_running = False

        def start(self):
            self.is_running = True

        def stop(self):
            self.is_running = False

    plugin = {
        "id": "runtime_error_demo",
        "name": "异常信号插件",
        "version": "1.0.0",
        "author": "test",
        "category": "自定义",
        "description": "runtime error plugin",
        "dependencies": [],
        "status": "stopped",
        "_custom_cls": _Plugin,
    }
    page = market_page_module.MarketPage()
    qtbot.addWidget(page)
    page._add_card(plugin)
    page._on_card_clicked(plugin)
    page._on_start_plugin()

    page._plugin_instances[plugin["id"]].runtime_error.emit("摄像头连接中断")

    assert page._runtime_status.text() == "运行异常"
    assert page._runtime_status.toolTip() == "摄像头连接中断"
    assert "摄像头连接中断" in page._d_log.toPlainText()


def test_market_page_opens_managed_plugin_target_in_main_window(qtbot, monkeypatch):
    monkeypatch.setattr(market_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)

    class _Host(QMainWindow):
        def __init__(self):
            super().__init__()
            self.targets = []

        def _open_command_target(self, target):
            self.targets.append(target)

    host = _Host()
    qtbot.addWidget(host)
    page = market_page_module.MarketPage(host)
    host.setCentralWidget(page)
    page._populate_cards()
    alert_plugin = next(
        plugin for plugin in market_page_module._BUILTIN_PLUGINS if plugin["id"] == "alert_rule"
    )
    emitted = []
    page.navigation_requested.connect(emitted.append)
    page._on_card_clicked(alert_plugin)

    assert page._open_managed_btn.isHidden() is False
    page._on_open_managed_page()

    assert emitted == ["alert_rule"]
    assert host.targets == ["alert_rule"]


def test_market_page_shutdown_stops_every_running_plugin(qtbot, monkeypatch):
    monkeypatch.setattr(market_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)
    stopped = []

    class _Plugin:
        def __init__(self, cfg=None):
            self.is_running = False

        def start(self):
            self.is_running = True

        def stop(self):
            self.is_running = False
            stopped.append(True)

    plugin = {
        "id": "shutdown_demo",
        "name": "关闭测试插件",
        "version": "1.0.0",
        "author": "test",
        "category": "自定义",
        "description": "shutdown plugin",
        "dependencies": [],
        "status": "stopped",
        "_custom_cls": _Plugin,
    }
    page = market_page_module.MarketPage()
    qtbot.addWidget(page)
    page._add_card(plugin)
    page._on_card_clicked(plugin)
    page._on_start_plugin()

    assert page.shutdown() is True
    assert stopped == [True]
    assert page._plugin_instances == {}


def test_market_page_dispatches_gesture_and_voice_actions_to_host(qtbot, monkeypatch):
    monkeypatch.setattr(market_page_module.QTimer, "singleShot", lambda *_args, **_kwargs: None)

    class _Signal:
        def __init__(self):
            self.callbacks = []

        def connect(self, callback):
            self.callbacks.append(callback)

        def emit(self, value):
            for callback in self.callbacks:
                callback(value)

    class _ControlBar:
        def __init__(self):
            self.running = False

        def request_start(self):
            changed = not self.running
            self.running = True
            return changed

        def request_stop(self):
            changed = self.running
            self.running = False
            return changed

    class _Host(QMainWindow):
        def __init__(self):
            super().__init__()
            self.control_bar = _ControlBar()
            self.screenshots = 0

        def take_screenshot(self):
            self.screenshots += 1

    host = _Host()
    qtbot.addWidget(host)
    page = market_page_module.MarketPage(host)
    host.setCentralWidget(page)
    gesture = type("Gesture", (), {"action_triggered": _Signal()})()
    voice = type("Voice", (), {"command_recognized": _Signal()})()
    page._connect_plugin_actions("gesture", gesture)
    page._connect_plugin_actions("voice_assistant", voice)

    gesture.action_triggered.emit("start_detect")
    voice.command_recognized.emit("请截图保存")
    gesture.action_triggered.emit("stop_detect")

    assert host.control_bar.running is False
    assert host.screenshots == 1
    assert "手势: 已开始检测" in page._d_log.toPlainText()
    assert "语音: 已执行截图命令" in page._d_log.toPlainText()
