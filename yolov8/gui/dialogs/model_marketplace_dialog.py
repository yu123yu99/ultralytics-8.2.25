#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型市场对话框 (ModelMarketplaceDialog)

展示可用的 YOLO 预训练权重列表，支持从 weights/ 目录读取本地模型，
以及（可扩展的）远程下载入口。
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore    import Qt, Signal, QThread
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QListWidget, QListWidgetItem, QAbstractItemView,
    QPushButton, QSpacerItem, QSizePolicy, QProgressBar
)

from yolov8.config.config_utils  import GUIConfigManager
from yolov8.utils.common.path    import get_path_helper
from yolov8.gui.widgets.toast_notification import ToastNotification


# ─── 后台资产同步线程 ────────────────────────────────────────────
class _AssetSyncThread(QThread):
    """调用 AssetHub.hot_sync() 在后台下载缺失模型。"""

    log_line   = Signal(str)   # 每步日志
    finished_ok = Signal(int)  # 同步完成：成功数量
    error_occurred = Signal(str)

    def __init__(self, models: list[str], parent=None) -> None:
        super().__init__(parent)
        self._models = models

    def run(self) -> None:
        try:
            from yolov8.deployment.asset_hub import AssetHub
            from yolov8.utils.common.path import get_path_helper
            weights_dir = str(get_path_helper().get_gui_ptfiles_dir(create=True))
            hub = AssetHub(target_path=weights_dir)
            count = 0
            for m in self._models:
                self.log_line.emit(f"正在同步: {m} …")
                try:
                    hub.hot_sync([m])
                    self.log_line.emit(f"  已完成: {m}")
                    count += 1
                except Exception as e:
                    self.log_line.emit(f"  失败: {m} — {e}")
            self.finished_ok.emit(count)
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class ModelMarketplaceDialog(QDialog):
    """模型市场：展示本地可选模型列表并允许切换激活模型。"""

    def __init__(self, parent=None, **kwargs) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._sync_thread: _AssetSyncThread | None = None
        self.setWindowTitle("模型市场")
        self.setMinimumSize(520, 480)
        self.setModal(True)
        self._build_ui()
        self._populate()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        title = QLabel("Model Marketplace")
        title.setObjectName("CardTitleAccent")
        root.addWidget(title)

        desc = QLabel("选择一个模型以设为当前推理权重：")
        desc.setObjectName("MutedText")
        root.addWidget(desc)

        # 模型列表
        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        root.addWidget(self._list, 1)

        # 当前选中信息
        self._selected_label = QLabel("当前模型: —")
        self._selected_label.setObjectName("MutedText")
        root.addWidget(self._selected_label)

        # 检查更新 / 同步按钮行
        sync_row = QHBoxLayout()
        self._sync_status_lbl = QLabel("")
        self._sync_status_lbl.setObjectName("SecondaryText")
        sync_row.addWidget(self._sync_status_lbl, 1)

        self._btn_check = QPushButton("检查更新")
        self._btn_check.setObjectName("BtnSecondary")
        self._btn_check.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_check.clicked.connect(self._on_check_updates)
        sync_row.addWidget(self._btn_check)

        self._btn_sync = QPushButton("一键同步")
        self._btn_sync.setObjectName("BtnPrimary")
        self._btn_sync.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_sync.setEnabled(False)
        self._btn_sync.clicked.connect(self._on_sync)
        sync_row.addWidget(self._btn_sync)
        root.addLayout(sync_row)

        self._sync_progress = QProgressBar()
        self._sync_progress.setRange(0, 0)
        self._sync_progress.setVisible(False)
        self._sync_progress.setFixedHeight(6)
        self._sync_progress.setObjectName("ProgressCyan")
        root.addWidget(self._sync_progress)

        # 按钮行
        btn_row = QHBoxLayout()
        btn_row.addSpacerItem(QSpacerItem(0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum))

        btn_close = QPushButton("关闭")
        btn_close.setObjectName("BtnSecondary")
        btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_close.clicked.connect(self.reject)

        self._btn_select = QPushButton("使用此模型")
        self._btn_select.setObjectName("BtnPrimary")
        self._btn_select.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_select.setEnabled(False)
        self._btn_select.clicked.connect(self._on_select)

        btn_row.addWidget(btn_close)
        btn_row.addWidget(self._btn_select)
        root.addLayout(btn_row)

        self._list.itemSelectionChanged.connect(self._on_item_selection_changed)

    def _populate(self) -> None:
        """扫描 weights/ 目录填充列表。"""
        self._list.clear()

        current_model = self._config.get_model_path("yolov8/weights/yolov8n.pt")
        current_model_name = Path(current_model).name
        weights_dir = get_path_helper().get_gui_ptfiles_dir()

        models_found = []
        if weights_dir.is_dir():
            models_found = sorted(weights_dir.glob("*.pt"))

        if not models_found:
            placeholder = QListWidgetItem("weights/ 目录下暂无 .pt 文件")
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            placeholder.setForeground(Qt.GlobalColor.darkGray)
            self._list.addItem(placeholder)
            return

        for pt_file in models_found:
            rel_path = f"yolov8/weights/{pt_file.name}"
            item = QListWidgetItem(pt_file.name)
            item.setData(Qt.ItemDataRole.UserRole, rel_path)
            if pt_file.name == current_model_name:
                item.setText(f"{pt_file.name}  ✓ (active)")
                item.setForeground(Qt.GlobalColor.green)
            self._list.addItem(item)

    def _on_item_selection_changed(self) -> None:
        items = self._list.selectedItems()
        self._btn_select.setEnabled(bool(items))
        if items:
            self._selected_label.setText(f"已选择: {items[0].text()}")

    def _on_select(self) -> None:
        """将所选模型写入 config.yaml 并关闭。"""
        items = self._list.selectedItems()
        if not items:
            return
        rel_path = items[0].data(Qt.ItemDataRole.UserRole)
        if rel_path:
            self._config.set_model_path(rel_path)
            self._config.save()
        self.accept()

    # ── AssetHub 集成 ───────────────────────────────────────────

    def _on_check_updates(self) -> None:
        """检查缺失模型列表（同步操作，速度快）。"""
        try:
            from yolov8.deployment.asset_hub import AssetHub
            weights_dir = str(get_path_helper().get_gui_ptfiles_dir(create=True))
            hub = AssetHub(target_path=weights_dir)
            missing = hub.check_for_updates()
            if missing:
                self._missing_models = missing
                self._sync_status_lbl.setText(
                    f"发现 {len(missing)} 个缺失模型: {', '.join(missing)}"
                )
                self._btn_sync.setEnabled(True)
            else:
                self._missing_models = []
                self._sync_status_lbl.setText("模型已是最新，无需同步")
                self._btn_sync.setEnabled(False)
        except Exception as exc:
            self._sync_status_lbl.setText(f"检查失败: {exc}")

    def _on_sync(self) -> None:
        """启动后台线程同步缺失模型。"""
        models = getattr(self, "_missing_models", [])
        if not models or self._sync_thread and self._sync_thread.isRunning():
            return
        self._btn_sync.setEnabled(False)
        self._btn_check.setEnabled(False)
        self._sync_progress.setVisible(True)
        self._sync_status_lbl.setText("同步中…")

        self._sync_thread = _AssetSyncThread(models, parent=self)
        self._sync_thread.log_line.connect(self._sync_status_lbl.setText)
        self._sync_thread.finished_ok.connect(self._on_sync_done)
        self._sync_thread.error_occurred.connect(
            lambda e: self._sync_status_lbl.setText(f"[ERR] {e}")
        )
        self._sync_thread.finished.connect(
            lambda: self._sync_progress.setVisible(False)
        )
        self._sync_thread.start()

    def _on_sync_done(self, count: int) -> None:
        self._btn_check.setEnabled(True)
        self._sync_status_lbl.setText(f"同步完成，成功 {count} 个")
        self._populate()     # 刷新模型列表
        ToastNotification.show_message(f"已同步 {count} 个模型", level="OK")
