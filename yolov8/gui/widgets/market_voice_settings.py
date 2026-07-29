"""Voice assistant settings embedded in the plugin market."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QStyle,
    QToolButton,
    QVBoxLayout,
)

from yolov8.plugins.voice_backends import SUPPORTED_ASR_BACKENDS
from yolov8.gui.widgets.market_theme import MarketTheme, get_market_theme


class VoiceAssistantSettingsWidget(QFrame):
    """Editable voice device and recognizer settings."""

    settings_saved = Signal()

    def __init__(
        self,
        config: Any,
        parent=None,
        *,
        theme: MarketTheme | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._theme = theme or get_market_theme(config)
        self.setObjectName("VoiceAssistantSettings")
        self._build_ui()

    def _build_ui(self) -> None:
        theme = self._theme
        self.setStyleSheet(
            f"""
            QFrame#VoiceAssistantSettings {{
                background: {theme.background};
                border: 1px solid {theme.border};
                border-radius: 8px;
            }}
            QComboBox, QLineEdit {{
                min-height: 28px;
                background: {theme.surface};
                border: 1px solid {theme.border};
                border-radius: 6px;
                color: {theme.primary_text};
                padding: 0 8px;
            }}
            QCheckBox {{ color: {theme.primary_text}; }}
            QFrame#VoiceAssistantSettings QLabel {{ color: {theme.muted_text}; }}
            """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        title_row = QHBoxLayout()
        title = QLabel("语音助手设置")
        title.setStyleSheet(
            f"color: {theme.primary_text}; font-size: 12px; font-weight: 600;"
        )
        title_row.addWidget(title)
        title_row.addStretch()
        self._save_btn = QPushButton("保存设置")
        self._save_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        self._save_btn.clicked.connect(self._save_from_button)
        save_border = theme.rgba(theme.accent, theme.border_opacity)
        save_background = theme.rgba(theme.accent, theme.subtle_opacity)
        self._save_btn.setStyleSheet(
            f"QPushButton {{ color: {theme.accent}; border: 1px solid {save_border}; border-radius: 6px; "
            f"padding: 4px 10px; background: {save_background}; }}"
        )
        title_row.addWidget(self._save_btn)
        layout.addLayout(title_row)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.setLabelAlignment(form.labelAlignment())

        self._enabled = QCheckBox("随应用自动启用")
        form.addRow("默认状态", self._enabled)

        microphone_row = QHBoxLayout()
        microphone_row.setContentsMargins(0, 0, 0, 0)
        microphone_row.setSpacing(6)
        self._microphone = QComboBox()
        microphone_row.addWidget(self._microphone, 1)
        self._refresh_devices_btn = QToolButton()
        self._refresh_devices_btn.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload)
        )
        self._refresh_devices_btn.setToolTip("刷新麦克风设备")
        self._refresh_devices_btn.clicked.connect(self.refresh_devices)
        microphone_row.addWidget(self._refresh_devices_btn)
        form.addRow("麦克风", microphone_row)

        self._backend = QComboBox()
        self._backend.currentTextChanged.connect(self._sync_backend_controls)
        form.addRow("识别后端", self._backend)

        self._whisper_model = QComboBox()
        form.addRow("Whisper 模型", self._whisper_model)

        self._wake_word = QLineEdit()
        form.addRow("唤醒词", self._wake_word)
        layout.addLayout(form)

        self._feedback = QLabel()
        self._feedback.setWordWrap(True)
        self._feedback.setStyleSheet(f"color: {theme.muted_text}; font-size: 11px;")
        layout.addWidget(self._feedback)

    def load(self) -> None:
        prefix = "plugins.voice_assistant"
        self._enabled.setChecked(bool(self._config.get(f"{prefix}.enabled", False)))
        self._wake_word.setText(str(self._config.get(f"{prefix}.wake_word", "")))

        selected_backend = str(self._config.get(f"{prefix}.asr_backend", ""))
        configured_backends = self._config.get(f"{prefix}.available_backends", None)
        backends = configured_backends or list(SUPPORTED_ASR_BACKENDS)
        self._replace_items(self._backend, backends, selected_backend)

        selected_model = str(self._config.get(f"{prefix}.whisper_model", ""))
        configured_models = self._config.get(f"{prefix}.available_whisper_models", None)
        models = configured_models or ([selected_model] if selected_model else [])
        self._replace_items(self._whisper_model, models, selected_model)
        self.refresh_devices()
        self._sync_backend_controls(self._backend.currentText())

    def save(self) -> None:
        wake_word = self._wake_word.text().strip()
        if not wake_word:
            raise ValueError("唤醒词不能为空")
        backend = self._backend.currentText().strip()
        model = self._whisper_model.currentText().strip()
        if backend == "whisper" and not model:
            raise ValueError("Whisper 模型不能为空")

        prefix = "plugins.voice_assistant"
        values = {
            f"{prefix}.enabled": self._enabled.isChecked(),
            f"{prefix}.microphone_device_index": self._microphone.currentData(),
            f"{prefix}.asr_backend": backend,
            f"{prefix}.whisper_model": model,
            f"{prefix}.wake_word": wake_word,
        }
        for key, value in values.items():
            self._config.set(key, value)
        if not self._config.save():
            raise OSError("配置文件保存失败")
        self._set_feedback("设置已保存", success=True)
        self.settings_saved.emit()

    def refresh_devices(self) -> None:
        selected = self._config.get("plugins.voice_assistant.microphone_device_index", None)
        current_data = self._microphone.currentData()
        if current_data is not None:
            selected = current_data

        self._microphone.clear()
        self._microphone.addItem("系统默认设备", None)
        try:
            import speech_recognition as sr

            for index, name in enumerate(sr.Microphone.list_microphone_names()):
                self._microphone.addItem(f"{index}: {name}", index)
            self._select_data(self._microphone, selected)
            self._set_feedback(f"已发现 {self._microphone.count() - 1} 个麦克风设备")
        except Exception as exc:
            self._set_feedback(f"麦克风枚举失败: {exc}", success=False)

    def _save_from_button(self) -> None:
        try:
            self.save()
        except Exception as exc:
            self._set_feedback(str(exc), success=False)

    def _sync_backend_controls(self, backend: str) -> None:
        self._whisper_model.setEnabled(backend == "whisper")

    def _set_feedback(self, message: str, success: bool | None = None) -> None:
        color = (
            self._theme.muted_text
            if success is None
            else (self._theme.success if success else self._theme.error)
        )
        self._feedback.setText(message)
        self._feedback.setStyleSheet(f"color: {color}; font-size: 11px;")

    @staticmethod
    def _replace_items(combo: QComboBox, values: Any, selected: str) -> None:
        combo.blockSignals(True)
        combo.clear()
        for value in values:
            combo.addItem(str(value))
        index = combo.findText(selected)
        if index < 0 and selected:
            combo.addItem(selected)
            index = combo.count() - 1
        combo.setCurrentIndex(max(index, 0))
        combo.blockSignals(False)

    @staticmethod
    def _select_data(combo: QComboBox, selected: Any) -> None:
        for index in range(combo.count()):
            if combo.itemData(index) == selected:
                combo.setCurrentIndex(index)
                return


__all__ = ["VoiceAssistantSettingsWidget"]
