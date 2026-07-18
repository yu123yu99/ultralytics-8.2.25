"""Gesture plugin settings embedded in the plugin market."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from yolov8.gui.widgets.gesture_preview_dialog import GestureCameraPreviewDialog
from yolov8.gui.widgets.market_theme import MarketTheme, get_market_theme

_ACTION_LABELS = {
    "start_detect": "开始检测",
    "stop_detect": "停止检测",
    "take_screenshot": "保存截图",
}


class GestureSettingsWidget(QFrame):
    """Camera, confidence and gesture-command mapping settings."""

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
        self._preview_dialog: GestureCameraPreviewDialog | None = None
        self.setObjectName("GestureSettings")
        self._build_ui()

    def _build_ui(self) -> None:
        theme = self._theme
        self.setStyleSheet(
            f"""
            QFrame#GestureSettings {{ background: {theme.background}; border: 1px solid {theme.border}; border-radius: 8px; }}
            QFrame#GestureSettings QLabel {{ color: {theme.muted_text}; }}
            QSpinBox, QDoubleSpinBox, QComboBox, QTableWidget {{
                background: {theme.surface}; border: 1px solid {theme.border}; color: {theme.primary_text};
            }}
            QCheckBox {{ color: {theme.primary_text}; }}
            """
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("手势识别设置")
        title.setStyleSheet(
            f"color: {theme.primary_text}; font-size: 12px; font-weight: 600;"
        )
        header.addWidget(title)
        header.addStretch()
        self._preview_btn = QPushButton("实时预览")
        self._preview_btn.setObjectName("BtnSecondary")
        self._preview_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon))
        self._preview_btn.clicked.connect(self._open_preview)
        header.addWidget(self._preview_btn)
        self._save_btn = QPushButton("保存设置")
        self._save_btn.setObjectName("BtnSecondary")
        self._save_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton))
        self._save_btn.clicked.connect(self._save_from_button)
        header.addWidget(self._save_btn)
        root.addLayout(header)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(7)
        self._enabled = QCheckBox("随应用自动启用")
        form.addRow("默认状态", self._enabled)
        self._camera_index = QSpinBox()
        form.addRow("摄像头设备", self._camera_index)
        self._sensitivity = QDoubleSpinBox()
        form.addRow("检测灵敏度", self._sensitivity)
        self._tracking_sensitivity = QDoubleSpinBox()
        form.addRow("跟踪灵敏度", self._tracking_sensitivity)
        self._max_hands = QSpinBox()
        form.addRow("最大手数", self._max_hands)
        root.addLayout(form)

        mapping_label = QLabel("手势指令映射")
        mapping_label.setStyleSheet(f"color: {theme.primary_text}; font-weight: 600;")
        root.addWidget(mapping_label)
        self._mapping_table = QTableWidget(0, 2)
        self._mapping_table.setHorizontalHeaderLabels(["手势", "执行动作"])
        self._mapping_table.verticalHeader().setVisible(False)
        self._mapping_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._mapping_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._mapping_table.setFixedHeight(int(self._required("plugins.gesture.mapping_table_height")))
        root.addWidget(self._mapping_table)

        self._feedback = QLabel()
        self._feedback.setWordWrap(True)
        root.addWidget(self._feedback)

    def load(self) -> None:
        prefix = "plugins.gesture"
        self._enabled.setChecked(bool(self._required(f"{prefix}.enabled")))
        self._camera_index.setRange(
            int(self._required(f"{prefix}.camera_index_min")),
            int(self._required(f"{prefix}.camera_index_max")),
        )
        self._camera_index.setValue(int(self._required(f"{prefix}.camera_index")))
        for control, key in (
            (self._sensitivity, "sensitivity"),
            (self._tracking_sensitivity, "tracking_sensitivity"),
        ):
            control.setRange(
                float(self._required(f"{prefix}.sensitivity_min")),
                float(self._required(f"{prefix}.sensitivity_max")),
            )
            control.setSingleStep(float(self._required(f"{prefix}.sensitivity_step")))
            control.setDecimals(int(self._required(f"{prefix}.sensitivity_decimals")))
            control.setValue(float(self._required(f"{prefix}.{key}")))
        self._max_hands.setRange(
            int(self._required(f"{prefix}.max_num_hands_min")),
            int(self._required(f"{prefix}.max_num_hands_max")),
        )
        self._max_hands.setValue(int(self._required(f"{prefix}.max_num_hands")))
        self._load_mapping_table()
        self._set_feedback("")

    def _load_mapping_table(self) -> None:
        gestures = [str(item) for item in self._required("plugins.gesture.supported_gestures")]
        actions = [str(item) for item in self._required("plugins.gesture.available_actions")]
        mapping = dict(self._required("plugins.gesture.gesture_map"))
        self._mapping_table.setRowCount(len(gestures))
        for row, gesture in enumerate(gestures):
            item = QTableWidgetItem(gesture)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._mapping_table.setItem(row, 0, item)
            combo = QComboBox()
            for action in actions:
                combo.addItem(_ACTION_LABELS.get(action, action), action)
            selected = combo.findData(str(mapping.get(gesture, "")))
            combo.setCurrentIndex(selected if selected >= 0 else 0)
            self._mapping_table.setCellWidget(row, 1, combo)

    def save(self) -> None:
        mapping = {}
        for row in range(self._mapping_table.rowCount()):
            gesture_item = self._mapping_table.item(row, 0)
            action_combo = self._mapping_table.cellWidget(row, 1)
            if gesture_item is not None and isinstance(action_combo, QComboBox):
                mapping[gesture_item.text()] = str(action_combo.currentData())
        values = {
            "plugins.gesture.enabled": self._enabled.isChecked(),
            "plugins.gesture.camera_index": self._camera_index.value(),
            "plugins.gesture.sensitivity": self._sensitivity.value(),
            "plugins.gesture.tracking_sensitivity": self._tracking_sensitivity.value(),
            "plugins.gesture.max_num_hands": self._max_hands.value(),
            "plugins.gesture.gesture_map": mapping,
        }
        for key, value in values.items():
            self._config.set(key, value)
        if not self._config.save():
            raise OSError("配置文件保存失败")
        self._set_feedback("设置已保存", success=True)
        self.settings_saved.emit()

    def _open_preview(self) -> None:
        preview_config = dict(self._required("plugins.gesture.preview"))
        if self._preview_dialog is not None:
            self._preview_dialog.close()
        self._preview_dialog = GestureCameraPreviewDialog(
            self._camera_index.value(), preview_config, self
        )
        self._preview_dialog.finished.connect(self._release_preview)
        self._preview_dialog.show()

    def _release_preview(self) -> None:
        dialog = self._preview_dialog
        self._preview_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    def _save_from_button(self) -> None:
        try:
            self.save()
        except Exception as exc:
            self._set_feedback(str(exc), success=False)

    def _required(self, key: str):
        value = self._config.get(key, None)
        if value is None:
            raise ValueError(f"缺少手势设置项: {key}")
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
        if self._preview_dialog is None:
            return True
        if not self._preview_dialog.stop_preview():
            return False
        self._preview_dialog.close()
        return True

    def closeEvent(self, event) -> None:
        if not self.shutdown():
            event.ignore()
            return
        super().closeEvent(event)


__all__ = ["GestureSettingsWidget"]
