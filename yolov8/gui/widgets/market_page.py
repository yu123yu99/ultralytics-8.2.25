#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算法插件市场面板 (MarketPage)
由 GUI 智能体维护 — 严禁直接修改插件内部逻辑或 YOLO 推理核心

功能：
  - 内置插件目录：展示本地已安装的插件（TTS / 手势识别 / 语音助手 等）
  - 一键启动 / 停止单个插件
  - 插件详情面板：版本、依赖、作者、功能描述
  - 在线市场（预留）：从远程插件仓库拉取插件列表
  - 自定义插件导入：选择本地 .py 文件，注册并热加载
"""
from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Dict, List, Optional

from packaging.requirements import InvalidRequirement, Requirement
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QMessageBox,
    QWidget,
)
from yolov8.gui.widgets.market_page_helpers import _PluginCard
from yolov8.gui.widgets.market_plugin_actions import MarketPluginActionDispatcher
from yolov8.gui.widgets.market_plugin_runtime import PluginRuntimeController
from yolov8.gui.widgets.market_page_sections import (
    install_market_page_sections,
)
from yolov8.gui.widgets.market_theme import get_market_theme
from yolov8.utils.common.env_config import get_config_manager

logger = logging.getLogger(__name__)

# ── 插件身份色 ───────────────────────────────────────────────────────────────
_CYAN         = "#00E5FF"
_WARN         = "#F59E0B"
_ERROR        = "#EF4444"
_PURPLE       = "#8B5CF6"
_INDIGO       = "#6366F1"


# ── 内置插件清单 ──────────────────────────────────────────────────────────────

_BUILTIN_PLUGINS: List[dict] = [
    {
        "id": "tts",
        "name": "TTS 语音播报",
        "version": "1.2.0",
        "author": "Plugin Agent",
        "category": "交互",
        "description": (
            "将检测事件或报警文本实时转为语音播报，基于 pyttsx3 本地引擎（零延迟、\n"
            "无需网络）。支持语速、音量、音色调节，可与报警规则引擎联动。"
        ),
        "dependencies": ["pyttsx3"],
        "module": "yolov8.plugins.tts",
        "class": "TTSPlugin",
        "icon": "TTS",
        "standard_icon": "SP_MediaVolume",
        "color": _PURPLE,
        "status": "stopped",
        "runtime_manageable": True,
        "config_enabled_key": "plugins.tts.enabled",
    },
    {
        "id": "gesture",
        "name": "手势识别控制",
        "version": "0.8.1",
        "author": "Plugin Agent",
        "category": "交互",
        "description": (
            "通过摄像头识别手势指令（停止 / 截图 / 切换页面），让您无需鼠标键盘\n"
            "即可控制推理界面。基于 MediaPipe Hands 关键点检测，延迟 < 30ms。"
        ),
        "dependencies": ["mediapipe", "opencv-python"],
        "dependency_imports": {"opencv-python": ["cv2"]},
        "module": "yolov8.plugins.gesture_engine",
        "class": "GesturePlugin",
        "icon": "G",
        "standard_icon": "SP_ArrowUp",
        "color": _CYAN,
        "status": "stopped",
        "runtime_manageable": True,
        "config_enabled_key": "plugins.gesture.enabled",
    },
    {
        "id": "voice_assistant",
        "name": "语音助手",
        "version": "0.5.0",
        "author": "Plugin Agent",
        "category": "AI 交互",
        "description": (
            "通过麦克风实现语音指令控制：「开始检测」「停止检测」「截图保存」等\n"
            "自然语言命令。基于本地 Whisper 语音识别，可选接入 Gemini 扩展能力。"
        ),
        "dependencies": ["SpeechRecognition[audio,whisper-local,pocketsphinx]"],
        "dependency_imports": {
            "SpeechRecognition": ["speech_recognition", "pyaudio", "whisper", "pocketsphinx"]
        },
        "module": "yolov8.plugins.voice_assistant",
        "class": "VoiceAssistantPlugin",
        "icon": "VA",
        "standard_icon": "SP_MediaPlay",
        "color": _WARN,
        "status": "stopped",
        "runtime_manageable": True,
        "config_enabled_key": "plugins.voice_assistant.enabled",
    },
    {
        "id": "alert_rule",
        "name": "工控报警规则引擎",
        "version": "1.0.0",
        "author": "Core Team",
        "category": "工业联动",
        "description": (
            "基于规则配置自动触发 TTS / Webhook / 串口 PLC 报警动作。\n"
            "支持类名过滤、置信度阈值、冷却时间等工业级参数，规则可 JSON 热更新。"
        ),
        "dependencies": [],
        "module": "yolov8.apps.alert_rule_engine",
        "class": "AlertRuleEngine",
        "icon": "AR",
        "standard_icon": "SP_MessageBoxWarning",
        "color": _ERROR,
        "status": "managed",
        "runtime_manageable": False,
        "runtime_note": "请前往“报警规则”页面配置和启用规则",
        "managed_target": "alert_rule",
    },
    {
        "id": "rtsp_manager",
        "name": "RTSP 多路流调度",
        "version": "1.0.0",
        "author": "Core Team",
        "category": "工业联动",
        "description": (
            "统一管理多路工业摄像头 RTSP 流，支持 GPU 硬解码、自动重连和帧率控制。\n"
            "最高支持 16 路并发，提供最新帧缓冲池接口供推理模块轮询。"
        ),
        "dependencies": ["opencv-python"],
        "dependency_imports": {"opencv-python": ["cv2"]},
        "module": "yolov8.core.rtsp_stream_manager",
        "class": "RTSPStreamManager",
        "icon": "RT",
        "standard_icon": "SP_ComputerIcon",
        "color": _INDIGO,
        "status": "managed",
        "runtime_manageable": False,
        "runtime_note": "请前往“RTSP 流管理”页面添加并启动视频流",
        "managed_target": "rtsp_manager",
    },
]


def _requirement_name(dependency: str) -> str:
    """从 pip requirement 中提取规范包名。"""
    try:
        return Requirement(dependency).name
    except InvalidRequirement:
        return dependency


def _module_available(module_name: str) -> bool:
    """无导入副作用地检查模块是否可用。"""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _missing_plugin_dependencies(plugin: dict) -> List[str]:
    """返回缺少任一导入模块的 pip requirement。"""
    import_overrides = plugin.get("dependency_imports", {})
    missing = []
    for dependency in plugin.get("dependencies", []):
        package_name = _requirement_name(dependency)
        module_names = import_overrides.get(package_name, [package_name.replace("-", "_")])
        if any(not _module_available(module_name) for module_name in module_names):
            missing.append(dependency)
    return missing


# ── 主页面 ───────────────────────────────────────────────────────────────────

class MarketPage(QWidget):
    """算法插件市场主页面。"""

    navigation_requested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = get_config_manager()
        self._theme = get_market_theme(self._config)
        self._runtime_controller = PluginRuntimeController()
        self._action_dispatcher = MarketPluginActionDispatcher(self)
        self._cards: Dict[str, _PluginCard] = {}
        self._selected_plugin: Optional[dict] = None
        self._plugin_instances: Dict[str, object] = {}
        self._runtime_states: Dict[str, str] = {}
        self._runtime_errors: Dict[str, str] = {}
        self._custom_plugins: List[dict] = []
        self._setup_ui()
        for settings_widget, label in (
            (self._tts_settings, "TTS 语音播报"),
            (self._gesture_settings, "手势识别"),
            (self._voice_settings, "语音助手"),
        ):
            settings_widget.settings_saved.connect(
                lambda label=label: self._d_log.append(f"[OK] {label}设置已保存")
            )
        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._sync_runtime_states)
        poll_interval = self._config.get(
            "gui.defaults.plugin_market.status_poll_interval_ms", None
        )
        if poll_interval is not None and int(poll_interval) > 0:
            self._status_timer.start(int(poll_interval))
        QTimer.singleShot(100, self._populate_cards)

    # ------------------------------------------------------------------
    # 插件卡片填充
    # ------------------------------------------------------------------

    def _populate_cards(self) -> None:
        all_plugins = _BUILTIN_PLUGINS + self._custom_plugins
        for plugin in all_plugins:
            if plugin["id"] not in self._cards:
                self._add_card(plugin)
        self._inst_count.setText(f"{len(self._cards)} 个")
        if self._selected_plugin is None and all_plugins:
            self._on_card_clicked(all_plugins[0])

    def _add_card(self, plugin: dict) -> None:
        card = _PluginCard(plugin, theme=self._theme)
        if not self._runtime_controller.is_manageable(plugin):
            card.set_status("managed")
        card.clicked.connect(self._on_card_clicked)
        self._cards[plugin["id"]] = card
        self._card_layout.addWidget(card)

    def _on_card_clicked(self, plugin: dict) -> None:
        # 取消旧选中
        for card in self._cards.values():
            card.set_selected(False)
        cid = plugin["id"]
        if cid in self._cards:
            self._cards[cid].set_selected(True)
        self._selected_plugin = plugin
        self._show_detail(plugin)

    # ------------------------------------------------------------------
    # 详情面板
    # ------------------------------------------------------------------

    def _show_detail(self, plugin: dict) -> None:
        self._empty_detail.setVisible(False)
        self._detail_scroll.setVisible(True)

        color = plugin.get("color", _CYAN)
        icon_background = self._theme.rgba(color, self._theme.tint_opacity)
        icon_border = self._theme.rgba(color, self._theme.border_opacity)
        standard_icon = plugin.get("standard_icon")
        if standard_icon:
            from PySide6.QtWidgets import QStyle

            pixmap = getattr(QStyle.StandardPixmap, standard_icon)
            self._d_icon.setText("")
            self._d_icon.setPixmap(self.style().standardIcon(pixmap).pixmap(24, 24))
        else:
            self._d_icon.clear()
            self._d_icon.setText(plugin.get("icon", "PLG"))
        self._d_icon.setStyleSheet(
            f"background: {icon_background}; border-radius: 8px; "
            f"font-size: 24px; border: 1px solid {icon_border};"
        )
        self._d_name.setText(plugin["name"])
        self._d_meta.setText(
            f"v{plugin['version']}  ·  作者: {plugin['author']}  ·  分类: {plugin['category']}"
        )
        self._d_desc.setPlainText(plugin["description"])
        deps = plugin.get("dependencies", [])
        self._d_deps.setText("  ".join(deps) or "无外部依赖")
        self._dep_check_lbl.setText("")
        settings_widget = self._settings_widget(plugin["id"])
        for candidate in (
            self._tts_settings,
            self._gesture_settings,
            self._voice_settings,
        ):
            candidate.setVisible(candidate is settings_widget)
        if settings_widget is not None:
            try:
                settings_widget.load()
            except Exception as exc:
                self._d_log.append(f"[ERR] 设置加载失败: {exc}")
        if self._runtime_controller.is_manageable(plugin):
            status = self._runtime_states.get(
                plugin["id"],
                "running" if plugin["id"] in self._plugin_instances else plugin.get("status", "stopped"),
            )
            self._set_runtime_status(status)
        else:
            self._set_runtime_status("managed", str(plugin.get("runtime_note", "")))
        self._refresh_action_state()

    # ------------------------------------------------------------------
    # 插件操作
    # ------------------------------------------------------------------

    def _on_start_plugin(self) -> None:
        if not self._selected_plugin:
            return
        pid = self._selected_plugin["id"]
        if pid in self._plugin_instances:
            self._d_log.append(f"[WARN] 插件已在运行中: {pid}")
            return
        if not self._runtime_controller.is_manageable(self._selected_plugin):
            self._d_log.append(f"[INFO] {self._selected_plugin.get('runtime_note', '')}")
            return
        settings_widget = self._settings_widget(pid)
        if settings_widget is not None:
            try:
                settings_widget.save()
            except Exception as exc:
                self._set_plugin_state(pid, "error", f"设置无效: {exc}")
                self._d_log.append(f"[ERR] 设置保存失败: {exc}")
                return
        self._set_plugin_state(pid, "starting", "正在初始化资源")
        try:
            instance = self._runtime_controller.start(
                self._selected_plugin,
                self._config,
                error_callback=lambda message, plugin_id=pid: self._on_plugin_runtime_error(
                    plugin_id, message
                ),
            )
            self._connect_plugin_actions(pid, instance)
            self._plugin_instances[pid] = instance
            self._set_plugin_state(pid, "running", "插件正在运行")
            self._d_log.append(f"[OK] 插件已启动: {self._selected_plugin['name']}")
        except Exception as exc:
            self._set_plugin_state(pid, "error", str(exc))
            self._d_log.append(f"[ERR] 启动失败: {exc}")
            logger.exception("[MarketPage] 插件启动失败")

    def _on_stop_plugin(self) -> None:
        if not self._selected_plugin:
            return
        pid = self._selected_plugin["id"]
        instance = self._plugin_instances.get(pid)
        if instance is None:
            self._d_log.append(f"[WARN] 插件未运行: {pid}")
            return
        self._set_plugin_state(pid, "stopping", "正在释放资源")
        try:
            self._runtime_controller.stop(instance)
            self._plugin_instances.pop(pid, None)
            self._runtime_errors.pop(pid, None)
            self._set_plugin_state(pid, "stopped", "插件已停止")
            self._d_log.append(f"[OK] 插件已停止: {self._selected_plugin['name']}")
        except Exception as exc:
            self._set_plugin_state(pid, "error", str(exc))
            self._d_log.append(f"[ERR] 停止失败: {exc}")
            logger.exception("[MarketPage] 插件停止失败")

    def _set_plugin_state(self, plugin_id: str, status: str, detail: str = "") -> None:
        self._runtime_states[plugin_id] = status
        card = self._cards.get(plugin_id)
        if card is not None:
            card.set_status(status)
        if self._selected_plugin and self._selected_plugin["id"] == plugin_id:
            self._set_runtime_status(status, detail)
        self._refresh_action_state()

    def _set_runtime_status(self, status: str, detail: str = "") -> None:
        presentations = {
            "stopped": ("未运行", self._theme.muted_text),
            "starting": ("启动中", self._theme.warning),
            "running": ("运行中", self._theme.success),
            "stopping": ("停止中", self._theme.warning),
            "error": ("运行异常", self._theme.error),
            "managed": ("专页管理", self._theme.managed),
        }
        label, color = presentations.get(status, presentations["error"])
        background = self._theme.rgba(color, self._theme.subtle_opacity)
        border = self._theme.rgba(color, self._theme.border_opacity)
        self._runtime_status.setText(label)
        self._runtime_status.setToolTip(detail)
        self._runtime_status.setStyleSheet(
            f"color: {color}; background: {background}; border: 1px solid {border}; "
            "border-radius: 7px; padding: 5px 9px;"
        )

    def _refresh_action_state(self) -> None:
        plugin = self._selected_plugin
        manageable = bool(plugin and self._runtime_controller.is_manageable(plugin))
        running = bool(plugin and plugin["id"] in self._plugin_instances)
        transitional = bool(
            plugin and self._runtime_states.get(plugin["id"]) in {"starting", "stopping"}
        )
        self._start_btn.setEnabled(manageable and not running and not transitional)
        self._stop_btn.setEnabled(manageable and running and not transitional)
        self._check_dep_btn.setEnabled(plugin is not None)
        self._open_managed_btn.setVisible(
            bool(plugin and not manageable and plugin.get("managed_target"))
        )

    def _settings_widget(self, plugin_id: str):
        return {
            "tts": self._tts_settings,
            "gesture": self._gesture_settings,
            "voice_assistant": self._voice_settings,
        }.get(plugin_id)

    def _on_plugin_runtime_error(self, plugin_id: str, message: str) -> None:
        detail = str(message).strip() or "插件运行异常"
        self._runtime_errors[plugin_id] = detail
        self._set_plugin_state(plugin_id, "error", detail)
        self._d_log.append(f"[ERR] {plugin_id}: {detail}")

    def _connect_plugin_actions(self, plugin_id: str, instance: object) -> None:
        if plugin_id == "gesture":
            signal = getattr(instance, "action_triggered", None)
            connect = getattr(signal, "connect", None)
            if callable(connect):
                connect(lambda action: self._dispatch_plugin_action(action, "手势"))
        elif plugin_id == "voice_assistant":
            signal = getattr(instance, "command_recognized", None)
            connect = getattr(signal, "connect", None)
            if callable(connect):
                connect(self._dispatch_voice_command)

    def _dispatch_voice_command(self, command: str) -> None:
        mapping = self._config.get("plugins.voice_assistant.command_map", {})
        if not isinstance(mapping, dict):
            self._d_log.append("[ERR] 语音命令映射配置无效")
            return
        action = self._action_dispatcher.resolve_voice_action(command, mapping)
        if action is None:
            self._d_log.append(f"[WARN] 未匹配语音命令: {command}")
            return
        self._dispatch_plugin_action(action, "语音")

    def _dispatch_plugin_action(self, action: str, source: str) -> None:
        result = self._action_dispatcher.dispatch(action)
        level = "OK" if result.success else "ERR"
        self._d_log.append(f"[{level}] {source}: {result.message}")

    def _on_open_managed_page(self) -> None:
        if not self._selected_plugin:
            return
        target = str(self._selected_plugin.get("managed_target", "")).strip()
        if not target:
            return
        self.navigation_requested.emit(target)
        opener = getattr(self.window(), "_open_command_target", None)
        if callable(opener):
            opener(target)
        else:
            self._d_log.append(f"[INFO] 请在主窗口中打开管理页: {target}")

    def _sync_runtime_states(self) -> None:
        for plugin_id, instance in list(self._plugin_instances.items()):
            if self._runtime_controller.running_state(instance) is not False:
                continue
            self._plugin_instances.pop(plugin_id, None)
            detail = self._runtime_errors.pop(plugin_id, "插件运行线程已意外退出")
            self._set_plugin_state(plugin_id, "error", detail)
            self._d_log.append(f"[ERR] 插件运行线程已退出: {plugin_id} - {detail}")

    def _on_check_deps(self) -> None:
        if not self._selected_plugin:
            return
        deps = self._selected_plugin.get("dependencies", [])
        if not deps:
            self._dep_check_lbl.setText("✅ 无需额外依赖")
            self._dep_check_lbl.setStyleSheet(
                f"color: {self._theme.success}; font-size: 11px;"
            )
            return
        missing = _missing_plugin_dependencies(self._selected_plugin)
        if missing:
            self._dep_check_lbl.setText(
                f"❌ 缺少依赖: {', '.join(missing)}\n"
                f"请在终端执行: pip install {' '.join(missing)}"
            )
            self._dep_check_lbl.setStyleSheet(
                f"color: {self._theme.error}; font-size: 11px;"
            )
        else:
            self._dep_check_lbl.setText("✅ 所有依赖已满足")
            self._dep_check_lbl.setStyleSheet(
                f"color: {self._theme.success}; font-size: 11px;"
            )

    def _on_import_plugin(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "导入自定义插件", "", "Python 文件 (*.py)"
        )
        if not path:
            return
        try:
            p = Path(path)
            spec = importlib.util.spec_from_file_location(p.stem, str(p))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            # 查找继承 BasePlugin 的类
            from yolov8.plugins import BasePlugin
            plugin_cls = None
            for name in dir(mod):
                obj = getattr(mod, name)
                try:
                    if isinstance(obj, type) and issubclass(obj, BasePlugin) and obj is not BasePlugin:
                        plugin_cls = (name, obj)
                        break
                except TypeError:
                    pass

            if not plugin_cls:
                QMessageBox.warning(
                    self, "导入失败",
                    "未在该文件中找到继承 BasePlugin 的插件类。\n请确保您的插件类继承了 BasePlugin。"
                )
                return

            cls_name, cls = plugin_cls
            custom = {
                "id": f"custom_{p.stem}",
                "name": getattr(cls, "NAME", p.stem),
                "version": getattr(cls, "VERSION", "0.0.1"),
                "author": getattr(cls, "AUTHOR", "用户自定义"),
                "category": "自定义",
                "description": cls.__doc__ or "用户导入的自定义插件",
                "dependencies": getattr(cls, "DEPENDENCIES", []),
                "module": str(path),
                "class": cls_name,
                "icon": "PY",
                "standard_icon": "SP_FileIcon",
                "color": _INDIGO,
                "status": "stopped",
                "runtime_manageable": True,
                "_custom_cls": cls,
            }
            self._custom_plugins.append(custom)
            self._add_card(custom)
            self._inst_count.setText(f"{len(self._cards)} 个")
        except Exception as exc:
            QMessageBox.critical(self, "导入失败", f"插件加载失败:\n{exc}")

    def shutdown(self) -> bool:
        self._status_timer.stop()
        if not self._tts_settings.shutdown() or not self._gesture_settings.shutdown():
            return False
        stopped_all = True
        for plugin_id, instance in list(self._plugin_instances.items()):
            try:
                self._runtime_controller.stop(instance)
                self._plugin_instances.pop(plugin_id, None)
            except Exception:
                stopped_all = False
                logger.exception("[MarketPage] 页面关闭时停止插件失败")
        return stopped_all

    def closeEvent(self, event) -> None:
        if not self.shutdown():
            event.ignore()
            return
        super().closeEvent(event)


install_market_page_sections(MarketPage)


__all__ = ["MarketPage"]
