#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
插件管理面板 (PluginPanel)

集中展示并控制所有可选插件：
  - TTS 语音播报（pyttsx3）
  - 手势识别（mediapipe，依赖检测）
提供独立开关、参数配置和测试按钮。
"""
from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtCore    import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFrame, QCheckBox, QSlider, QSpinBox, QSizePolicy
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# TTS 后台线程（用于测试发音，防止主线程阻塞）
# ─────────────────────────────────────────────
class _TtsTestThread(QThread):
    error_occurred = Signal(str)

    def __init__(self, text: str, rate: int, volume: float, parent=None) -> None:
        super().__init__(parent)
        self.text   = text
        self.rate   = rate
        self.volume = volume

    def run(self) -> None:
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
            engine.say(self.text)
            engine.runAndWait()
        except ImportError:
            self.error_occurred.emit("pyttsx3 未安装，请执行: pip install pyttsx3")
        except Exception as exc:
            self.error_occurred.emit(str(exc))


# ─────────────────────────────────────────────
# 插件管理面板
# ─────────────────────────────────────────────
class PluginPanel(QWidget):
    """可收纳式插件管理面板，展示 TTS / 手势识别 开关和参数。"""

    tts_enabled_changed     = Signal(bool)   # True=启用
    gesture_enabled_changed = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._tts_thread: Optional[_TtsTestThread] = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)

        title = QLabel("插件管理")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        # ── TTS 语音播报 ─────────────────────────────
        tts_card = self._make_card()
        tl = QVBoxLayout(tts_card)
        tl.setSpacing(8)

        hdr_tts = QHBoxLayout()
        lbl_tts = QLabel("TTS 语音播报")
        lbl_tts.setObjectName("SectionTitle")
        hdr_tts.addWidget(lbl_tts)
        hdr_tts.addStretch()
        self._tts_cb = QCheckBox("启用")
        self._tts_cb.setStyleSheet("color:#D1D5DB;")
        self._tts_cb.toggled.connect(self._on_tts_toggle)
        hdr_tts.addWidget(self._tts_cb)
        tl.addLayout(hdr_tts)

        tl.addWidget(self._sublbl("引擎: pyttsx3（离线）"))

        # 语速
        row_rate = QHBoxLayout()
        row_rate.addWidget(self._sublbl("语速:"))
        self._tts_rate_lbl = QLabel("150")
        self._tts_rate_lbl.setFixedWidth(28)
        self._tts_rate_lbl.setStyleSheet("color:#00E5FF; font-size:11px;")
        self._tts_rate = QSlider(Qt.Orientation.Horizontal)
        self._tts_rate.setRange(80, 300)
        self._tts_rate.setValue(150)
        self._tts_rate.setFixedWidth(120)
        self._tts_rate.valueChanged.connect(
            lambda v: self._tts_rate_lbl.setText(str(v)))
        row_rate.addWidget(self._tts_rate)
        row_rate.addWidget(self._tts_rate_lbl)
        row_rate.addStretch()
        tl.addLayout(row_rate)

        # 音量
        row_vol = QHBoxLayout()
        row_vol.addWidget(self._sublbl("音量:"))
        self._tts_vol_lbl = QLabel("90%")
        self._tts_vol_lbl.setFixedWidth(30)
        self._tts_vol_lbl.setStyleSheet("color:#00E5FF; font-size:11px;")
        self._tts_vol = QSlider(Qt.Orientation.Horizontal)
        self._tts_vol.setRange(10, 100)
        self._tts_vol.setValue(90)
        self._tts_vol.setFixedWidth(120)
        self._tts_vol.valueChanged.connect(
            lambda v: self._tts_vol_lbl.setText(f"{v}%"))
        row_vol.addWidget(self._tts_vol)
        row_vol.addWidget(self._tts_vol_lbl)
        row_vol.addStretch()
        tl.addLayout(row_vol)

        # 测试按钮
        btn_tts_test = QPushButton("测试朗读")
        btn_tts_test.setObjectName("BtnSecondary")
        btn_tts_test.setFixedWidth(100)
        btn_tts_test.clicked.connect(self._on_tts_test)
        tl.addWidget(btn_tts_test)

        root.addWidget(tts_card)

        # ── 手势识别 ─────────────────────────────────
        gest_card = self._make_card()
        gl = QVBoxLayout(gest_card)
        gl.setSpacing(8)

        hdr_gest = QHBoxLayout()
        lbl_gest = QLabel("手势控制")
        lbl_gest.setObjectName("SectionTitle")
        hdr_gest.addWidget(lbl_gest)
        hdr_gest.addStretch()
        self._gest_cb = QCheckBox("启用")
        self._gest_cb.setStyleSheet("color:#D1D5DB;")
        self._gest_cb.toggled.connect(self._on_gesture_toggle)
        hdr_gest.addWidget(self._gest_cb)
        gl.addLayout(hdr_gest)

        gl.addWidget(self._sublbl("依赖: mediapipe（pip install mediapipe）"))

        # 灵敏度
        row_sens = QHBoxLayout()
        row_sens.addWidget(self._sublbl("灵敏度:"))
        self._gest_sens_lbl = QLabel("70%")
        self._gest_sens_lbl.setFixedWidth(30)
        self._gest_sens_lbl.setStyleSheet("color:#00E5FF; font-size:11px;")
        self._gest_sens = QSlider(Qt.Orientation.Horizontal)
        self._gest_sens.setRange(30, 95)
        self._gest_sens.setValue(70)
        self._gest_sens.setFixedWidth(120)
        self._gest_sens.valueChanged.connect(
            lambda v: self._gest_sens_lbl.setText(f"{v}%"))
        row_sens.addWidget(self._gest_sens)
        row_sens.addWidget(self._gest_sens_lbl)
        row_sens.addStretch()
        gl.addLayout(row_sens)

        # 手势动作映射说明
        note = QLabel(
            "支持手势：<br>"
            "👍 thumbs_up → 开始推理<br>"
            "🖐 open_palm → 停止推理")
        note.setStyleSheet("color:#6B7280; font-size:10px;")
        note.setWordWrap(True)
        gl.addWidget(note)

        # 检测依赖按钮
        btn_check = QPushButton("检测 mediapipe 依赖")
        btn_check.setObjectName("BtnSecondary")
        btn_check.setFixedWidth(150)
        btn_check.clicked.connect(self._on_check_mediapipe)
        gl.addWidget(btn_check)

        root.addWidget(gest_card)
        root.addStretch()

    @staticmethod
    def _make_card() -> QFrame:
        f = QFrame()
        f.setObjectName("Card")
        return f

    @staticmethod
    def _sublbl(text: str) -> QLabel:
        l = QLabel(text)
        l.setStyleSheet("color:#6B7280; font-size:11px;")
        return l

    # ------------------------------------------------------------------

    def _on_tts_toggle(self, enabled: bool) -> None:
        self.tts_enabled_changed.emit(enabled)
        ToastNotification.show_message(
            f"TTS 语音播报已{'启用' if enabled else '禁用'}",
            level="OK" if enabled else "INFO")

    def _on_tts_test(self) -> None:
        if self._tts_thread and self._tts_thread.isRunning():
            return
        self._tts_thread = _TtsTestThread(
            text="检测到 3 个人，1 辆汽车。",
            rate=self._tts_rate.value(),
            volume=self._tts_vol.value() / 100.0,
            parent=self,
        )
        self._tts_thread.error_occurred.connect(
            lambda m: ToastNotification.show_message(f"TTS 错误: {m[:50]}", level="ERROR"))
        self._tts_thread.start()
        ToastNotification.show_message("TTS 测试中…", level="INFO")

    def _on_gesture_toggle(self, enabled: bool) -> None:
        self.gesture_enabled_changed.emit(enabled)
        if enabled:
            self._on_check_mediapipe()
        ToastNotification.show_message(
            f"手势识别已{'启用' if enabled else '禁用'}",
            level="OK" if enabled else "INFO")

    def _on_check_mediapipe(self) -> None:
        try:
            import mediapipe  # noqa
            ToastNotification.show_message("mediapipe 已安装，手势识别可用", level="OK")
        except ImportError:
            ToastNotification.show_message(
                "mediapipe 未安装！请执行: pip install mediapipe",
                level="ERROR")

    # ------------------------------------------------------------------
    # 外部接口
    # ------------------------------------------------------------------

    @property
    def tts_rate(self) -> int:
        return self._tts_rate.value()

    @property
    def tts_volume(self) -> float:
        return self._tts_vol.value() / 100.0

    @property
    def gesture_sensitivity(self) -> float:
        return self._gest_sens.value() / 100.0

    def speak(self, text: str) -> None:
        """由外部调用：触发 TTS 播报（仅在启用时生效）。"""
        if not self._tts_cb.isChecked():
            return
        if self._tts_thread and self._tts_thread.isRunning():
            return
        self._tts_thread = _TtsTestThread(
            text=text,
            rate=self._tts_rate.value(),
            volume=self._tts_vol.value() / 100.0,
            parent=self,
        )
        self._tts_thread.start()
