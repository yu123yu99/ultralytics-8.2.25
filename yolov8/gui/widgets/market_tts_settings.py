"""TTS settings and non-blocking preview controls for the plugin market."""
from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QStyle,
    QVBoxLayout,
)

from yolov8.gui.widgets.market_plugin_runtime import RuntimeConfigOverlay
from yolov8.gui.widgets.market_theme import MarketTheme, get_market_theme


logger = logging.getLogger(__name__)


class _TTSTestWorker(QThread):
    completed = Signal()
    failed = Signal(str)

    def __init__(self, config: Any, text: str, parent=None) -> None:
        super().__init__(parent)
        self._config = config
        self._text = text
        self._plugin = None

    def run(self) -> None:
        try:
            from yolov8.plugins.tts import TTSPlugin

            runtime_config = RuntimeConfigOverlay(
                self._config, {"plugins.tts.enabled": True}
            )
            self._plugin = TTSPlugin(runtime_config)
            self._plugin.start()
            if not self._plugin.is_running:
                raise RuntimeError("TTS 引擎未进入运行状态")
            if self.isInterruptionRequested():
                return
            if not self._plugin.speak(self._text):
                raise RuntimeError("TTS 引擎未能完成试听")
            self.completed.emit()
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if self._plugin is not None:
                try:
                    self._plugin.stop()
                except Exception as exc:
                    logger.warning("TTS preview cleanup failed: %s", exc)
            self._plugin = None

    def cancel(self) -> None:
        self.requestInterruption()
        if self._plugin is not None:
            try:
                self._plugin.stop()
            except Exception as exc:
                logger.warning("TTS preview cancellation failed: %s", exc)


class TTSSettingsWidget(QFrame):
    """Editable TTS engine, rate and volume settings."""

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
        self._test_worker: _TTSTestWorker | None = None
        self._retired_worker: _TTSTestWorker | None = None
        self.setObjectName("TTSSettings")
        self._build_ui()

    def _build_ui(self) -> None:
        theme = self._theme
        self.setStyleSheet(
            f"""
            QFrame#TTSSettings {{ background: {theme.background}; border: 1px solid {theme.border}; border-radius: 8px; }}
            QFrame#TTSSettings QLabel {{ color: {theme.muted_text}; }}
            QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
                min-height: 28px; background: {theme.surface}; border: 1px solid {theme.border};
                border-radius: 6px; color: {theme.primary_text}; padding: 0 8px;
            }}
            QCheckBox {{ color: {theme.primary_text}; }}
            """
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("语音播报设置")
        title.setStyleSheet(
            f"color: {theme.primary_text}; font-size: 12px; font-weight: 600;"
        )
        header.addWidget(title)
        header.addStretch()
        self._save_btn = QPushButton("保存设置")
        self._save_btn.setObjectName("BtnSecondary")
        self._save_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        self._save_btn.clicked.connect(self._save_from_button)
        header.addWidget(self._save_btn)
        root.addLayout(header)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        self._enabled = QCheckBox("随应用自动启用")
        form.addRow("默认状态", self._enabled)
        self._engine = QComboBox()
        form.addRow("播报引擎", self._engine)
        self._rate = QSpinBox()
        form.addRow("语速", self._rate)
        self._volume = QDoubleSpinBox()
        form.addRow("音量", self._volume)
        root.addLayout(form)

        preview_row = QHBoxLayout()
        self._preview_text = QLineEdit()
        preview_row.addWidget(self._preview_text, 1)
        self._test_btn = QPushButton("试听")
        self._test_btn.setObjectName("BtnSecondary")
        self._test_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaVolume))
        self._test_btn.clicked.connect(self._start_test)
        preview_row.addWidget(self._test_btn)
        root.addLayout(preview_row)

        self._feedback = QLabel()
        self._feedback.setWordWrap(True)
        root.addWidget(self._feedback)

    def load(self) -> None:
        prefix = "plugins.tts"
        self._enabled.setChecked(bool(self._required(f"{prefix}.enabled")))
        engines = [str(item) for item in self._required(f"{prefix}.available_engines")]
        selected_engine = str(self._required(f"{prefix}.engine"))
        self._engine.clear()
        self._engine.addItems(engines)
        index = self._engine.findText(selected_engine)
        self._engine.setCurrentIndex(index if index >= 0 else 0)

        self._rate.setRange(
            int(self._required(f"{prefix}.rate_min")),
            int(self._required(f"{prefix}.rate_max")),
        )
        self._rate.setSingleStep(int(self._required(f"{prefix}.rate_step")))
        self._rate.setValue(int(self._required(f"{prefix}.rate")))
        self._volume.setRange(
            float(self._required(f"{prefix}.volume_min")),
            float(self._required(f"{prefix}.volume_max")),
        )
        self._volume.setSingleStep(float(self._required(f"{prefix}.volume_step")))
        self._volume.setDecimals(int(self._required(f"{prefix}.volume_decimals")))
        self._volume.setValue(float(self._required(f"{prefix}.volume")))
        self._preview_text.setText(str(self._required(f"{prefix}.preview_text")))
        self._set_feedback("")

    def save(self) -> None:
        text = self._preview_text.text().strip()
        if not text:
            raise ValueError("试听文本不能为空")
        values = {
            "plugins.tts.enabled": self._enabled.isChecked(),
            "plugins.tts.engine": self._engine.currentText().strip(),
            "plugins.tts.rate": self._rate.value(),
            "plugins.tts.volume": self._volume.value(),
            "plugins.tts.preview_text": text,
        }
        for key, value in values.items():
            self._config.set(key, value)
        if not self._config.save():
            raise OSError("配置文件保存失败")
        self._set_feedback("设置已保存", success=True)
        self.settings_saved.emit()

    def _start_test(self) -> None:
        if self._test_worker is not None and self._test_worker.isRunning():
            return
        self._dispose_retired_worker()
        try:
            self.save()
        except Exception as exc:
            self._set_feedback(str(exc), success=False)
            return
        self._test_btn.setEnabled(False)
        self._set_feedback("正在试听...")
        self._test_worker = _TTSTestWorker(self._config, self._preview_text.text().strip(), self)
        self._test_worker.completed.connect(lambda: self._finish_test("试听完成", True))
        self._test_worker.failed.connect(lambda message: self._finish_test(message, False))
        self._test_worker.finished.connect(self._release_worker)
        self._test_worker.start()

    def _finish_test(self, message: str, success: bool) -> None:
        self._test_btn.setEnabled(True)
        self._set_feedback(message, success=success)

    def _release_worker(self) -> None:
        worker = self._test_worker
        if worker is not None:
            worker.wait()
        self._test_worker = None
        self._retired_worker = worker

    def _dispose_retired_worker(self) -> None:
        worker = self._retired_worker
        self._retired_worker = None
        if worker is not None:
            worker.setParent(None)

    def _save_from_button(self) -> None:
        try:
            self.save()
        except Exception as exc:
            self._set_feedback(str(exc), success=False)

    def _required(self, key: str):
        value = self._config.get(key, None)
        if value is None:
            raise ValueError(f"缺少 TTS 设置项: {key}")
        return value

    def _set_feedback(self, message: str, success: bool | None = None) -> None:
        color = (
            self._theme.muted_text
            if success is None
            else (self._theme.success if success else self._theme.error)
        )
        self._feedback.setText(message)
        self._feedback.setStyleSheet(f"color: {color}; font-size: 11px;")

    def shutdown(self) -> bool:
        if self._test_worker is None or not self._test_worker.isRunning():
            return True
        self._test_worker.cancel()
        timeout = int(self._required("plugins.tts.test_stop_timeout_ms"))
        if self._test_worker.wait(timeout):
            return True
        self._set_feedback("语音引擎正在停止，请稍候", success=False)
        return False

    def closeEvent(self, event) -> None:
        if not self.shutdown():
            event.ignore()
            return
        super().closeEvent(event)


__all__ = ["TTSSettingsWidget"]
