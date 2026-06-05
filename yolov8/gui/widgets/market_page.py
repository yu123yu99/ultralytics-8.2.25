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

import importlib
import importlib.util
import logging
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QFileDialog,
    QMessageBox,
    QWidget,
)
from yolov8.gui.widgets.market_page_helpers import _PluginCard
from yolov8.gui.widgets.market_page_sections import (
    install_market_page_sections,
)

logger = logging.getLogger(__name__)

# ── 设计令牌 ─────────────────────────────────────────────────────────────────
_BG_PRIMARY   = "#0A0E1A"
_BG_CARD      = "#0F1629"
_BG_SURFACE   = "#131B2E"
_BORDER       = "#1A2035"
_CYAN         = "#00E5FF"
_CYAN_DIM     = "rgba(0,229,255,0.08)"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED   = "#6B7280"
_TEXT_DIM     = "#374151"
_SUCCESS      = "#10B981"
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
        "icon": "🔊",
        "color": _PURPLE,
        "status": "stopped",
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
        "module": "yolov8.plugins.gesture_engine",
        "class": "GesturePlugin",
        "icon": "✋",
        "color": _CYAN,
        "status": "stopped",
    },
    {
        "id": "voice_assistant",
        "name": "语音助手",
        "version": "0.5.0",
        "author": "Plugin Agent",
        "category": "AI 交互",
        "description": (
            "通过麦克风实现语音指令控制：「开始检测」「截图保存」「切换模型」等\n"
            "自然语言命令。基于本地 Whisper 语音识别，可选接入 Gemini 扩展能力。"
        ),
        "dependencies": ["openai-whisper", "sounddevice"],
        "module": "yolov8.plugins.voice_assistant",
        "class": "VoiceAssistantPlugin",
        "icon": "🎙️",
        "color": _WARN,
        "status": "stopped",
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
        "module": "yolov8.core.alert_rule_engine",
        "class": "AlertRuleEngine",
        "icon": "⚡",
        "color": _ERROR,
        "status": "stopped",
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
        "module": "yolov8.core.rtsp_stream_manager",
        "class": "RTSPStreamManager",
        "icon": "🎥",
        "color": _INDIGO,
        "status": "stopped",
    },
]


# ── 主页面 ───────────────────────────────────────────────────────────────────

class MarketPage(QWidget):
    """算法插件市场主页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cards: Dict[str, _PluginCard] = {}
        self._selected_plugin: Optional[dict] = None
        self._plugin_instances: Dict[str, object] = {}
        self._custom_plugins: List[dict] = []
        self._setup_ui()
        QTimer.singleShot(100, self._populate_cards)

    # ------------------------------------------------------------------
    # 插件卡片填充
    # ------------------------------------------------------------------

    def _populate_cards(self) -> None:
        all_plugins = _BUILTIN_PLUGINS + self._custom_plugins
        for p in all_plugins:
            self._add_card(p)
        self._inst_count.setText(f"{len(all_plugins)} 个")

    def _add_card(self, plugin: dict) -> None:
        card = _PluginCard(plugin)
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
        self._detail_content.setVisible(True)

        color = plugin.get("color", _CYAN)
        self._d_icon.setText(plugin.get("icon", "●"))
        self._d_icon.setStyleSheet(
            f"background: {color}22; border-radius: 10px; "
            f"font-size: 24px; border: 1px solid {color}44;"
        )
        self._d_name.setText(plugin["name"])
        self._d_meta.setText(
            f"v{plugin['version']}  ·  作者: {plugin['author']}  ·  分类: {plugin['category']}"
        )
        self._d_desc.setPlainText(plugin["description"])
        deps = plugin.get("dependencies", [])
        self._d_deps.setText("  ".join(f"📦 {d}" for d in deps) or "无外部依赖")
        self._dep_check_lbl.setText("")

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
        try:
            cls = self._selected_plugin.get("_custom_cls")
            if cls is None:
                mod = importlib.import_module(self._selected_plugin["module"])
                cls = getattr(mod, self._selected_plugin["class"])
            from yolov8.utils.common.env_config import get_config_manager
            instance = cls(cfg=get_config_manager())
            instance.start()
            self._plugin_instances[pid] = instance
            self._cards[pid].set_status(True)
            self._d_log.append(f"[OK] 插件已启动: {self._selected_plugin['name']}")
        except Exception as exc:
            self._d_log.append(f"[ERR] 启动失败: {exc}")
            logger.error(f"[MarketPage] 插件启动失败: {exc}")

    def _on_stop_plugin(self) -> None:
        if not self._selected_plugin:
            return
        pid = self._selected_plugin["id"]
        instance = self._plugin_instances.pop(pid, None)
        if instance:
            try:
                instance.stop()
                self._d_log.append(f"[OK] 插件已停止: {self._selected_plugin['name']}")
            except Exception as exc:
                self._d_log.append(f"[ERR] 停止失败: {exc}")
        if pid in self._cards:
            self._cards[pid].set_status(False)

    def _on_check_deps(self) -> None:
        if not self._selected_plugin:
            return
        deps = self._selected_plugin.get("dependencies", [])
        if not deps:
            self._dep_check_lbl.setText("✅ 无需额外依赖")
            self._dep_check_lbl.setStyleSheet(f"color: {_SUCCESS}; font-size: 11px;")
            return
        missing = []
        for dep in deps:
            try:
                importlib.import_module(dep.split("==")[0].replace("-", "_"))
            except ImportError:
                missing.append(dep)
        if missing:
            self._dep_check_lbl.setText(
                f"❌ 缺少依赖: {', '.join(missing)}\n"
                f"请在终端执行: pip install {' '.join(missing)}"
            )
            self._dep_check_lbl.setStyleSheet(f"color: {_ERROR}; font-size: 11px;")
        else:
            self._dep_check_lbl.setText("✅ 所有依赖已满足")
            self._dep_check_lbl.setStyleSheet(f"color: {_SUCCESS}; font-size: 11px;")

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
                "icon": "🔌",
                "color": _INDIGO,
                "status": "stopped",
                "_custom_cls": cls,
            }
            self._custom_plugins.append(custom)
            self._add_card(custom)
            self._inst_count.setText(f"{len(self._cards)} 个")
        except Exception as exc:
            QMessageBox.critical(self, "导入失败", f"插件加载失败:\n{exc}")


install_market_page_sections(MarketPage)


__all__ = ["MarketPage"]
