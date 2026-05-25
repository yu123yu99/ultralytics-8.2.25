#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集校验对话框 (DatasetDialog)

允许用户选择数据集目录并触发 YOLO 格式校验检查。
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore    import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QTextEdit, QFileDialog,
    QSpacerItem, QSizePolicy
)

from yolov8.config.config_utils import GUIConfigManager


class DatasetDialog(QDialog):
    """数据集路径选择与格式校验对话框。"""

    def __init__(self, parent=None, **kwargs) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self.setWindowTitle("数据集校验")
        self.setMinimumSize(500, 380)
        self.setModal(True)
        self._build_ui()
        self._load_defaults()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("数据集格式校验")
        title.setObjectName("CardTitleAccent")
        root.addWidget(title)

        desc = QLabel("选择 YOLO 格式数据集根目录（需包含 images/ 和 labels/ 子目录）")
        desc.setWordWrap(True)
        desc.setObjectName("MutedText")
        root.addWidget(desc)

        # 路径输入行
        path_row = QHBoxLayout()
        self._path_edit = QLineEdit()
        self._path_edit.setPlaceholderText("选择数据集根目录...")
        path_row.addWidget(self._path_edit, 1)

        btn_browse = QPushButton("浏览")
        btn_browse.setObjectName("BtnSecondary")
        btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_browse.clicked.connect(self._on_browse)
        path_row.addWidget(btn_browse)
        root.addLayout(path_row)

        # 日志输出区
        self._log = QTextEdit()
        self._log.setObjectName("LogTextEdit")
        self._log.setReadOnly(True)
        self._log.setPlaceholderText("校验结果将在此显示...")
        root.addWidget(self._log, 1)

        # 按钮
        btn_row = QHBoxLayout()
        btn_row.addSpacerItem(QSpacerItem(0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum))
        btn_close = QPushButton("关闭")
        btn_close.setObjectName("BtnSecondary")
        btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_close.clicked.connect(self.reject)

        btn_validate = QPushButton("开始校验")
        btn_validate.setObjectName("BtnPrimary")
        btn_validate.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_validate.clicked.connect(self._on_validate)

        btn_row.addWidget(btn_close)
        btn_row.addWidget(btn_validate)
        root.addLayout(btn_row)

    def _load_defaults(self) -> None:
        dataset_path: str = self._config.get("paths.dataset", "data")
        self._path_edit.setText(dataset_path)

    def _on_browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择数据集目录", self._path_edit.text())
        if folder:
            self._path_edit.setText(folder)

    def _on_validate(self) -> None:
        """执行简单的目录结构校验。"""
        self._log.clear()
        dataset_dir = Path(self._path_edit.text().strip())
        if not dataset_dir.exists():
            self._log_line(f"[ERROR] 路径不存在: {dataset_dir}", "#FF4444")
            return

        issues: list[str] = []
        ok: list[str] = []

        for split in ("train", "val"):
            img_dir   = dataset_dir / "images"  / split
            label_dir = dataset_dir / "labels"  / split
            if img_dir.exists():
                ok.append(f"images/{split}")
            else:
                issues.append(f"缺失 images/{split}")
            if label_dir.exists():
                ok.append(f"labels/{split}")
            else:
                issues.append(f"缺失 labels/{split}")

        for msg in ok:
            self._log_line(f"[OK]    {msg}", "#39FF14")
        for msg in issues:
            self._log_line(f"[WARN]  {msg}", "#F59E0B")

        if not issues:
            self._log_line("\n校验通过 — 目录结构符合 YOLO 格式要求。", "#39FF14")
        else:
            self._log_line(f"\n发现 {len(issues)} 个问题，请参考提示修复后重试。", "#F59E0B")

    def _log_line(self, text: str, color: str) -> None:
        self._log.append(f'<span style="color:{color}; font-size:11px;">{text}</span>')
