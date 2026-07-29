#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Viewer, split/merge and dedup tabs extracted from DatasetPage."""

from __future__ import annotations

import ast
import logging
import shutil
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.data.dataset_dedup_config import DatasetDedupSettings
from yolov8.data.dataset_split_config import DatasetSplitSettings
from yolov8.data.splitter import validate_split_rates
from yolov8.gui.widgets.dataset_page_workers import (
    _DedupRemovalThread,
    _DedupRestoreThread,
    _DeduplicationThread,
    _SplitMergeThread,
)
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.ops_feature_hub import record_active_learning_sample


logger = logging.getLogger(__name__)


def _dataset_browse_default_int(key: str) -> int:
    return get_gui_int_default(f"dataset_page_browse.{key}")


def _dataset_browse_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _dataset_browse_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _dataset_browse_duration_name(level: str) -> str:
    return {
        "OK": "success",
        "ERROR": "error",
        "WARN": "warning",
        "INFO": "info",
    }.get(str(level).upper(), "info")


def _show_dataset_browse_toast(
    message: str, level: str, duration_name: str | None = None
) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_dataset_browse_default_int(
            f"toast_{duration_name or _dataset_browse_duration_name(level)}_duration_ms"
        ),
    )


def _small_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("MutedText")
    label.setFixedWidth(72)
    return label


def _build_viewer_tab(self) -> QWidget:
    """Build the dataset viewer tab with hard-example marking."""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(6)
    layout.setContentsMargins(10, 10, 10, 10)

    top = QHBoxLayout()
    top.addWidget(_small_label("图像目录:"))
    self._vw_dir_lbl = QLabel("— 未选择 —")
    self._vw_dir_lbl.setObjectName("MutedText")
    self._vw_dir_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    top.addWidget(self._vw_dir_lbl, 1)

    btn_dir = QPushButton("浏览")
    btn_dir.setObjectName("BtnSecondary")
    btn_dir.setFixedWidth(56)
    btn_dir.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_dir.clicked.connect(self._on_vw_browse)
    top.addWidget(btn_dir)

    top.addWidget(_small_label("data.yaml:"))
    self._vw_yaml_lbl = QLabel("（可选）")
    self._vw_yaml_lbl.setObjectName("MutedText")
    top.addWidget(self._vw_yaml_lbl)

    btn_yaml = QPushButton("选择")
    btn_yaml.setObjectName("BtnSecondary")
    btn_yaml.setFixedWidth(48)
    btn_yaml.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_yaml.clicked.connect(self._on_vw_yaml)
    top.addWidget(btn_yaml)
    layout.addLayout(top)

    body = QHBoxLayout()
    body.setSpacing(6)

    self._vw_list = QListWidget()
    self._vw_list.setFixedWidth(160)
    self._vw_list.currentRowChanged.connect(self._on_vw_select)
    body.addWidget(self._vw_list)

    preview_frame = QWidget()
    preview_layout = QVBoxLayout(preview_frame)
    preview_layout.setContentsMargins(4, 4, 4, 4)

    self._vw_img_lbl = QLabel("→ 从左侧选择图片")
    self._vw_img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self._vw_img_lbl.setObjectName("MutedText")
    preview_layout.addWidget(self._vw_img_lbl, 1)

    self._vw_info = QLabel("")
    self._vw_info.setObjectName("MutedText")
    preview_layout.addWidget(self._vw_info)
    body.addWidget(preview_frame, 1)
    layout.addLayout(body, 1)

    nav = QHBoxLayout()
    btn_prev = QPushButton("◀ 上一张")
    btn_prev.setObjectName("BtnSecondary")
    btn_prev.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_prev.clicked.connect(self._on_vw_prev)
    nav.addWidget(btn_prev)
    nav.addStretch()

    self._vw_hard_btn = QPushButton("⚠️ 标记为难例")
    self._vw_hard_btn.setObjectName("BtnWarning")
    self._vw_hard_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    self._vw_hard_btn.setEnabled(False)
    self._vw_hard_btn.clicked.connect(self._on_vw_mark_hard)
    nav.addWidget(self._vw_hard_btn)

    self._vw_hard_count = QLabel("难例: 0")
    self._vw_hard_count.setObjectName("StatusWarningLabel")
    nav.addWidget(self._vw_hard_count)
    nav.addStretch()

    btn_next = QPushButton("下一张 ▶")
    btn_next.setObjectName("BtnSecondary")
    btn_next.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_next.clicked.connect(self._on_vw_next)
    nav.addWidget(btn_next)
    layout.addLayout(nav)

    self._vw_imgs: list[Path] = []
    self._vw_names: list[str] = []
    self._vw_hard_set: set[str] = set()
    return widget


def _on_vw_browse(self) -> None:
    folder = QFileDialog.getExistingDirectory(self, "选择图片目录")
    if not folder:
        return

    self._vw_dir = Path(folder)
    self._vw_dir_lbl.setText(self._vw_dir.name)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    self._vw_imgs = sorted(
        path for path in self._vw_dir.rglob("*") if path.suffix.lower() in exts
    )
    self._vw_list.clear()
    self._vw_hard_btn.setEnabled(False)
    self._vw_info.clear()
    for path in self._vw_imgs:
        self._vw_list.addItem(path.name)
    if self._vw_imgs:
        self._vw_list.setCurrentRow(0)


def _on_vw_yaml(self) -> None:
    path, _ = QFileDialog.getOpenFileName(
        self,
        "选择 data.yaml",
        "",
        "YAML 文件 (*.yaml *.yml)",
    )
    if not path:
        return

    yaml_path = Path(path)
    self._vw_yaml_lbl.setText(yaml_path.name)
    self._vw_names = []
    try:
        content = yaml_path.read_text(encoding="utf-8")
        names_by_index: dict[int, str] = {}
        in_names = False
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("names:"):
                rest = stripped[6:].strip()
                if rest.startswith("["):
                    self._vw_names = [str(value) for value in ast.literal_eval(rest)]
                in_names = True
                continue
            if in_names:
                if not (line.startswith(" ") or line.startswith("\t")):
                    break
                if ":" in stripped:
                    key, value = stripped.split(":", 1)
                    try:
                        names_by_index[int(key.strip())] = value.strip()
                    except ValueError:
                        pass
        if names_by_index and not self._vw_names:
            self._vw_names = [names_by_index[key] for key in sorted(names_by_index)]
    except Exception:
        self._vw_names = []


def _on_vw_select(self, row: int) -> None:
    if row < 0 or row >= len(self._vw_imgs):
        self._vw_hard_btn.setEnabled(False)
        return

    img_path = self._vw_imgs[row]
    try:
        import cv2

        img = cv2.imread(str(img_path))
        if img is None:
            self._vw_img_lbl.setText("无法读取图片")
            self._vw_hard_btn.setEnabled(False)
            return
        height, width = img.shape[:2]

        label_candidates = [
            img_path.parent.parent / "labels" / (img_path.stem + ".txt"),
            img_path.parent / (img_path.stem + ".txt"),
            img_path.with_suffix(".txt"),
        ]
        for label_path in label_candidates:
            if label_path.exists():
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:5])
                    x1 = int((cx - bw / 2) * width)
                    y1 = int((cy - bh / 2) * height)
                    x2 = int((cx + bw / 2) * width)
                    y2 = int((cy + bh / 2) * height)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 229, 255), 2)
                    label = (
                        self._vw_names[cls_id]
                        if cls_id < len(self._vw_names)
                        else str(cls_id)
                    )
                    cv2.putText(
                        img,
                        label,
                        (x1, max(y1 - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 229, 255),
                        1,
                        cv2.LINE_AA,
                    )
                break

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        qimage = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage)
        disp_w = self._vw_img_lbl.width() or 400
        disp_h = self._vw_img_lbl.height() or 320
        pixmap = pixmap.scaled(
            disp_w,
            disp_h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._vw_img_lbl.setPixmap(pixmap)
        self._vw_img_lbl.setText("")
        self._vw_info.setText(
            f"{img_path.name}  |  {width}x{height}  |  {row + 1}/{len(self._vw_imgs)}"
        )
        self._vw_hard_btn.setEnabled(True)
    except Exception as exc:
        self._vw_img_lbl.setText(f"加载失败: {exc}")
        self._vw_hard_btn.setEnabled(False)


def _on_vw_prev(self) -> None:
    row = self._vw_list.currentRow()
    if row > 0:
        self._vw_list.setCurrentRow(row - 1)


def _on_vw_next(self) -> None:
    row = self._vw_list.currentRow()
    if row < self._vw_list.count() - 1:
        self._vw_list.setCurrentRow(row + 1)


def _on_vw_mark_hard(self) -> None:
    row = self._vw_list.currentRow()
    if row < 0 or row >= len(self._vw_imgs):
        return

    img_path = self._vw_imgs[row]
    key = str(img_path)
    if key in self._vw_hard_set:
        _show_dataset_browse_toast("已标记为难例", "WARN")
        return

    out_dir = img_path.parent.parent / "hard_examples"
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img_path, out_dir / img_path.name)
    for label_path in [
        img_path.parent.parent / "labels" / (img_path.stem + ".txt"),
        img_path.parent / (img_path.stem + ".txt"),
        img_path.with_suffix(".txt"),
    ]:
        if label_path.exists():
            shutil.copy2(label_path, out_dir / label_path.name)
            break

    self._vw_hard_set.add(key)
    count = len(self._vw_hard_set)
    self._vw_hard_count.setText(f"难例: {count}")
    item = self._vw_list.item(row)
    if item and not item.text().startswith("⚠️"):
        item.setText("⚠️ " + item.text())
        item.setForeground(Qt.GlobalColor.yellow)
    try:
        record_active_learning_sample(
            out_dir / img_path.name,
            reason="人工标记难例",
            source="数据集浏览器",
            dataset_path=str(img_path.parent.parent),
        )
    except Exception as exc:
        logger.warning("Failed to register active-learning sample %s: %s", img_path, exc)
    _show_dataset_browse_toast(
        f"已标记难例（{img_path.name}），保存至 {out_dir.name}/", "OK"
    )


def _build_splitmerge_tab(self) -> QWidget:
    """Build the split/merge tab."""
    widget = QWidget()
    root = QVBoxLayout(widget)
    root.setSpacing(6)
    root.setContentsMargins(10, 10, 10, 10)

    tabs = QTabWidget()

    split_tab = QWidget()
    split_layout = QVBoxLayout(split_tab)
    split_layout.setSpacing(6)
    split_layout.setContentsMargins(8, 8, 8, 8)

    row1 = QHBoxLayout()
    row1.addWidget(_small_label("数据集目录:"))
    self._sp_dir_lbl = QLabel("— 未选择 —")
    self._sp_dir_lbl.setObjectName("MutedText")
    self._sp_dir_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    row1.addWidget(self._sp_dir_lbl, 1)
    btn_browse = QPushButton("浏览")
    btn_browse.setObjectName("BtnSecondary")
    btn_browse.setFixedWidth(76)
    btn_browse.setIcon(
        btn_browse.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon)
    )
    btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_browse.clicked.connect(self._on_sp_browse)
    row1.addWidget(btn_browse)
    split_layout.addLayout(row1)

    output_row = QHBoxLayout()
    output_row.addWidget(_small_label("输出目录:"))
    self._sp_out = ""
    self._sp_out_lbl = QLabel("— 自动选择 —")
    self._sp_out_lbl.setObjectName("MutedText")
    self._sp_out_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    output_row.addWidget(self._sp_out_lbl, 1)
    output_button = QPushButton("浏览")
    output_button.setObjectName("BtnSecondary")
    output_button.setFixedWidth(76)
    output_button.setIcon(
        output_button.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon)
    )
    output_button.setCursor(Qt.CursorShape.PointingHandCursor)
    output_button.clicked.connect(self._on_sp_output_browse)
    output_row.addWidget(output_button)
    split_layout.addLayout(output_row)

    split_settings = DatasetSplitSettings.from_config()
    row2 = QHBoxLayout()
    for label_text, attr, default in [
        ("Train 比例:", "_sp_train", split_settings.train_rate),
        ("Val 比例:", "_sp_val", split_settings.val_rate),
        ("Test 比例:", "_sp_test", split_settings.test_rate),
    ]:
        row2.addWidget(_small_label(label_text))
        spinbox = QDoubleSpinBox()
        spinbox.setRange(0.0, 1.0)
        spinbox.setValue(default)
        spinbox.setSingleStep(0.05)
        spinbox.setDecimals(2)
        spinbox.setFixedWidth(65)
        setattr(self, attr, spinbox)
        row2.addWidget(spinbox)
        row2.addSpacing(8)
    row2.addStretch()
    split_layout.addLayout(row2)

    self._sp_progress = QProgressBar()
    self._sp_progress.setRange(0, 100)
    self._sp_progress.setValue(0)
    self._sp_progress.setTextVisible(True)
    split_layout.addWidget(self._sp_progress)

    self._sp_log = QTextEdit()
    self._sp_log.setReadOnly(True)
    self._sp_log.setObjectName("CodeDisplay")
    split_layout.addWidget(self._sp_log, 1)

    split_actions = QHBoxLayout()
    split_actions.addStretch()
    self._sp_btn_cancel = QPushButton("取消")
    self._sp_btn_cancel.setObjectName("BtnSecondary")
    self._sp_btn_cancel.setIcon(
        self._sp_btn_cancel.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop)
    )
    self._sp_btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
    self._sp_btn_cancel.setEnabled(False)
    self._sp_btn_cancel.clicked.connect(self._on_dataset_operation_cancel)
    split_actions.addWidget(self._sp_btn_cancel)
    self._sp_btn_start = QPushButton("开始切分")
    self._sp_btn_start.setObjectName("BtnPrimary")
    self._sp_btn_start.setIcon(
        self._sp_btn_start.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
    )
    self._sp_btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
    self._sp_btn_start.clicked.connect(self._on_sp_start)
    split_actions.addWidget(self._sp_btn_start)
    split_layout.addLayout(split_actions)
    tabs.addTab(split_tab, "随机切分")

    merge_tab = QWidget()
    merge_layout = QVBoxLayout(merge_tab)
    merge_layout.setSpacing(6)
    merge_layout.setContentsMargins(8, 8, 8, 8)

    for attr_dir, attr_lbl, label_text in [
        ("_mg_dir_a", "_mg_dir_a_lbl", "数据集 A:"),
        ("_mg_dir_b", "_mg_dir_b_lbl", "数据集 B:"),
        ("_mg_out", "_mg_out_lbl", "输出目录:"),
    ]:
        row = QHBoxLayout()
        row.addWidget(_small_label(label_text))
        label = QLabel("— 未选择 —")
        label.setObjectName("MutedText")
        label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        setattr(self, attr_lbl, label)
        row.addWidget(label, 1)
        button = QPushButton("浏览")
        button.setObjectName("BtnSecondary")
        button.setFixedWidth(76)
        button.setIcon(
            button.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon)
        )
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(
            lambda _=False, directory_attr=attr_dir, label_attr=attr_lbl: (
                self._on_mg_browse(directory_attr, label_attr)
            )
        )
        row.addWidget(button)
        merge_layout.addLayout(row)

    self._mg_log = QTextEdit()
    self._mg_log.setReadOnly(True)
    self._mg_log.setObjectName("CodeDisplay")
    merge_layout.addWidget(self._mg_log, 1)

    merge_actions = QHBoxLayout()
    merge_actions.addStretch()
    self._mg_btn_cancel = QPushButton("取消")
    self._mg_btn_cancel.setObjectName("BtnSecondary")
    self._mg_btn_cancel.setIcon(
        self._mg_btn_cancel.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop)
    )
    self._mg_btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
    self._mg_btn_cancel.setEnabled(False)
    self._mg_btn_cancel.clicked.connect(self._on_dataset_operation_cancel)
    merge_actions.addWidget(self._mg_btn_cancel)
    self._mg_btn_start = QPushButton("开始合并")
    self._mg_btn_start.setObjectName("BtnPrimary")
    self._mg_btn_start.setIcon(
        self._mg_btn_start.style().standardIcon(
            QStyle.StandardPixmap.SP_DialogApplyButton
        )
    )
    self._mg_btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
    self._mg_btn_start.clicked.connect(self._on_mg_start)
    merge_actions.addWidget(self._mg_btn_start)
    merge_layout.addLayout(merge_actions)
    tabs.addTab(merge_tab, "合并")

    root.addWidget(tabs, 1)
    return widget


def _on_sp_browse(self) -> None:
    folder = QFileDialog.getExistingDirectory(self, "选择数据集根目录")
    if folder:
        self._sp_dir = folder
        self._sp_dir_lbl.setText(Path(folder).name)


def _on_sp_output_browse(self) -> None:
    folder = QFileDialog.getExistingDirectory(self, "选择切分输出目录")
    if folder:
        self._sp_out = folder
        self._sp_out_lbl.setText(Path(folder).name)


def _on_sp_start(self) -> None:
    if _dataset_operation_is_running(self):
        return
    dataset_dir = getattr(self, "_sp_dir", "")
    if not dataset_dir:
        _show_dataset_browse_toast("请先选择数据集目录", "WARN")
        return

    train_ratio = self._sp_train.value()
    val_ratio = self._sp_val.value()
    test_ratio = self._sp_test.value()
    try:
        validate_split_rates(train_ratio, val_ratio, test_ratio)
    except ValueError:
        total = train_ratio + val_ratio + test_ratio
        _show_dataset_browse_toast(f"比例之和应为 1.0，当前为 {total:.2f}", "WARN")
        return

    self._sp_log.clear()
    self._append_plain_log(self._sp_log, "⏳ 正在切分，请稍候…")
    self._sp_progress.setValue(0)
    self._sp_btn_start.setEnabled(False)
    self._sp_btn_cancel.setEnabled(True)
    self._thread = _SplitMergeThread(
        "split",
        dataset_dir,
        "",
        getattr(self, "_sp_out", ""),
        train_ratio,
        val_ratio,
        test_ratio,
        parent=self,
    )
    self._thread.log_msg.connect(
        lambda message: self._append_plain_log(self._sp_log, message)
    )
    self._thread.progress.connect(self._sp_progress.setValue)
    self._thread.finished_ok.connect(
        lambda: _show_dataset_browse_toast("切分完成", "OK")
    )
    self._thread.cancelled.connect(
        lambda message: _show_dataset_browse_toast(message, "WARN")
    )
    self._thread.error_occurred.connect(
        lambda message: _show_dataset_browse_toast(
            f"切分失败: {_dataset_browse_preview(message, 'toast_error_message_max_chars')}",
            "ERROR",
        )
    )
    self._thread.finished.connect(
        lambda: (
            self._sp_btn_start.setEnabled(True),
            self._sp_btn_cancel.setEnabled(False),
        )
    )
    self._thread.start()


def _on_mg_browse(self, attr_dir: str, attr_lbl: str) -> None:
    folder = QFileDialog.getExistingDirectory(self, "选择目录")
    if folder:
        setattr(self, attr_dir, folder)
        getattr(self, attr_lbl).setText(Path(folder).name)


def _on_mg_start(self) -> None:
    if _dataset_operation_is_running(self):
        return
    dir_a = getattr(self, "_mg_dir_a", "")
    dir_b = getattr(self, "_mg_dir_b", "")
    out_dir = getattr(self, "_mg_out", "")
    if not dir_a or not dir_b or not out_dir:
        _show_dataset_browse_toast("请选择 A、B 数据集目录及输出目录", "WARN")
        return

    self._mg_log.clear()
    self._append_plain_log(self._mg_log, "⏳ 正在合并，请稍候…")
    self._mg_btn_start.setEnabled(False)
    self._mg_btn_cancel.setEnabled(True)
    self._thread = _SplitMergeThread(
        "merge", dir_a, dir_b, out_dir, 0, 0, 0, parent=self
    )
    self._thread.log_msg.connect(
        lambda message: self._append_plain_log(self._mg_log, message)
    )
    self._thread.finished_ok.connect(
        lambda: _show_dataset_browse_toast("合并完成", "OK")
    )
    self._thread.cancelled.connect(
        lambda message: _show_dataset_browse_toast(message, "WARN")
    )
    self._thread.error_occurred.connect(
        lambda message: _show_dataset_browse_toast(
            f"合并失败: {_dataset_browse_preview(message, 'toast_error_message_max_chars')}",
            "ERROR",
        )
    )
    self._thread.finished.connect(
        lambda: (
            self._mg_btn_start.setEnabled(True),
            self._mg_btn_cancel.setEnabled(False),
        )
    )
    self._thread.start()


def _build_dedup_tab(self) -> QWidget:
    """Build the image deduplication tab."""
    settings = DatasetDedupSettings.from_config()
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(6)
    layout.setContentsMargins(10, 10, 10, 10)

    hint = QLabel(
        "利用 pHash 与像素相似度扫描重复图片，并将选中的图像及对应标注安全移入可恢复隔离区。"
    )
    hint.setWordWrap(True)
    hint.setObjectName("MutedText")
    layout.addWidget(hint)

    top = QHBoxLayout()
    top.addWidget(_small_label("图片目录:"))
    self._dd_dir_lbl = QLabel("— 未选择 —")
    self._dd_dir_lbl.setObjectName("MutedText")
    self._dd_dir_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    top.addWidget(self._dd_dir_lbl, 1)

    btn_dir = QPushButton("浏览")
    btn_dir.setObjectName("BtnSecondary")
    btn_dir.setFixedWidth(76)
    btn_dir.setIcon(
        btn_dir.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon)
    )
    btn_dir.setCursor(Qt.CursorShape.PointingHandCursor)
    btn_dir.clicked.connect(self._on_dd_browse)
    top.addWidget(btn_dir)

    top.addWidget(_small_label("阈值:"))
    self._dd_thresh = QSpinBox()
    self._dd_thresh.setRange(0, settings.ui_phash_threshold_max)
    self._dd_thresh.setValue(settings.phash_threshold)
    self._dd_thresh.setFixedWidth(55)
    self._dd_thresh.setToolTip("汉明距离阈值，越小越严格。")
    top.addWidget(self._dd_thresh)

    self._dd_btn_scan = QPushButton("扫描")
    self._dd_btn_scan.setObjectName("BtnPrimary")
    self._dd_btn_scan.setIcon(
        self._dd_btn_scan.style().standardIcon(
            QStyle.StandardPixmap.SP_BrowserReload
        )
    )
    self._dd_btn_scan.setCursor(Qt.CursorShape.PointingHandCursor)
    self._dd_btn_scan.clicked.connect(self._on_dd_scan)
    top.addWidget(self._dd_btn_scan)
    self._dd_btn_cancel = QPushButton("取消")
    self._dd_btn_cancel.setObjectName("BtnSecondary")
    self._dd_btn_cancel.setIcon(
        self._dd_btn_cancel.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop)
    )
    self._dd_btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
    self._dd_btn_cancel.setEnabled(False)
    self._dd_btn_cancel.clicked.connect(self._on_dataset_operation_cancel)
    top.addWidget(self._dd_btn_cancel)
    layout.addLayout(top)

    self._dd_progress = QProgressBar()
    self._dd_progress.setRange(0, 100)
    self._dd_progress.setValue(0)
    self._dd_progress.setFixedHeight(8)
    self._dd_progress.setObjectName("ProgressWarn")
    layout.addWidget(self._dd_progress)

    self._dd_result = QListWidget()
    self._dd_result.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    layout.addWidget(self._dd_result, 1)

    btn_row = QHBoxLayout()
    btn_row.addStretch()
    self._dd_btn_restore = QPushButton("恢复隔离")
    self._dd_btn_restore.setObjectName("BtnSecondary")
    self._dd_btn_restore.setIcon(
        self._dd_btn_restore.style().standardIcon(QStyle.StandardPixmap.SP_ArrowBack)
    )
    self._dd_btn_restore.setCursor(Qt.CursorShape.PointingHandCursor)
    self._dd_btn_restore.setEnabled(False)
    self._dd_btn_restore.clicked.connect(self._on_dd_restore)
    btn_row.addWidget(self._dd_btn_restore)
    self._dd_btn_del = QPushButton("移至隔离区")
    self._dd_btn_del.setObjectName("BtnDanger")
    self._dd_btn_del.setIcon(
        self._dd_btn_del.style().standardIcon(QStyle.StandardPixmap.SP_TrashIcon)
    )
    self._dd_btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
    self._dd_btn_del.setEnabled(False)
    self._dd_btn_del.clicked.connect(self._on_dd_delete)
    btn_row.addWidget(self._dd_btn_del)
    layout.addLayout(btn_row)

    self._dd_dup_groups: list[list[Path]] = []
    return widget


def _on_dd_browse(self) -> None:
    folder = QFileDialog.getExistingDirectory(self, "选择含图片的目录")
    if folder:
        self._dd_dir = folder
        self._dd_dir_lbl.setText(Path(folder).name)
        self._dd_btn_restore.setEnabled(True)


def _on_dd_scan(self) -> None:
    if _dataset_operation_is_running(self):
        return
    dedup_dir = getattr(self, "_dd_dir", "")
    if not dedup_dir:
        _show_dataset_browse_toast("请先选择图片目录", "WARN")
        return

    self._dd_result.clear()
    self._dd_dup_groups.clear()
    self._dd_btn_del.setEnabled(False)
    self._dd_progress.setValue(0)
    self._dd_btn_scan.setEnabled(False)
    self._dd_btn_restore.setEnabled(False)
    self._dd_btn_cancel.setEnabled(True)
    self._dd_btn_scan.setText("扫描中…")

    self._thread = _DeduplicationThread(dedup_dir, self._dd_thresh.value(), parent=self)
    self._thread.progress.connect(self._dd_progress.setValue)
    self._thread.finished_ok.connect(self._on_dd_done)
    self._thread.cancelled.connect(
        lambda message: _show_dataset_browse_toast(message, "WARN")
    )
    self._thread.error_occurred.connect(
        lambda message: _show_dataset_browse_toast(
            f"扫描失败: {_dataset_browse_preview(message, 'toast_error_message_max_chars')}",
            "ERROR",
        )
    )
    self._thread.finished.connect(
        lambda: (
            self._dd_btn_scan.setEnabled(True),
            self._dd_btn_restore.setEnabled(True),
            self._dd_btn_cancel.setEnabled(False),
            self._dd_btn_scan.setText("扫描"),
        )
    )
    self._thread.start()


def _on_dd_done(self, groups: list) -> None:
    self._dd_dup_groups = [list(map(Path, group)) for group in groups]
    if not self._dd_dup_groups:
        self._dd_result.addItem("未发现重复图片")
        _show_dataset_browse_toast("未发现重复图片", "OK")
        return

    total_dup = sum(len(group) - 1 for group in self._dd_dup_groups)
    _show_dataset_browse_toast(
        f"发现 {len(self._dd_dup_groups)} 组重复，共 {total_dup} 张待隔离",
        "WARN",
    )

    for index, group in enumerate(self._dd_dup_groups, start=1):
        separator = QListWidgetItem(f"组 {index}（保留第一张，其余可移至隔离区）")
        separator.setFlags(Qt.ItemFlag.NoItemFlags)
        separator.setForeground(Qt.GlobalColor.darkCyan)
        self._dd_result.addItem(separator)
        for pos, path in enumerate(group):
            item = QListWidgetItem(f"  {'【保留】 ' if pos == 0 else ''}{path.name}")
            if pos > 0:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked)
                item.setData(Qt.ItemDataRole.UserRole, str(path))
            else:
                item.setFlags(Qt.ItemFlag.NoItemFlags)
                item.setForeground(Qt.GlobalColor.darkGray)
            self._dd_result.addItem(item)

    self._dd_btn_del.setEnabled(True)


def _on_dd_delete(self) -> None:
    if _dataset_operation_is_running(self):
        return
    selected_paths: list[str] = []
    for index in range(self._dd_result.count()):
        item = self._dd_result.item(index)
        if (
            item.flags() & Qt.ItemFlag.ItemIsUserCheckable
            and item.checkState() == Qt.CheckState.Checked
        ):
            path_str = item.data(Qt.ItemDataRole.UserRole)
            if path_str:
                selected_paths.append(str(path_str))

    if not selected_paths:
        _show_dataset_browse_toast("未勾选任何图片", "WARN")
        return

    dedup_dir = getattr(self, "_dd_dir", "")
    self._dd_btn_scan.setEnabled(False)
    self._dd_btn_del.setEnabled(False)
    self._dd_btn_restore.setEnabled(False)
    self._dd_btn_cancel.setEnabled(True)
    self._dd_btn_del.setText("隔离中…")
    self._thread = _DedupRemovalThread(dedup_dir, selected_paths, parent=self)
    self._thread.finished_ok.connect(self._on_dd_quarantine_done)
    self._thread.cancelled.connect(
        lambda message: _show_dataset_browse_toast(message, "WARN")
    )
    self._thread.error_occurred.connect(
        lambda message: _show_dataset_browse_toast(
            f"隔离失败: {_dataset_browse_preview(message, 'toast_error_message_max_chars')}",
            "ERROR",
        )
    )
    self._thread.finished.connect(
        lambda: (
            self._dd_btn_scan.setEnabled(True),
            self._dd_btn_restore.setEnabled(True),
            self._dd_btn_cancel.setEnabled(False),
            self._dd_btn_del.setEnabled(bool(self._dd_dup_groups)),
            self._dd_btn_del.setText("移至隔离区"),
        )
    )
    self._thread.start()


def _on_dd_quarantine_done(self, result: dict) -> None:
    image_count = int(result.get("quarantined_images", 0))
    label_count = int(result.get("quarantined_labels", 0))
    quarantine_dir = str(result.get("quarantine_dir", ""))
    self._dd_dup_groups.clear()
    self._dd_result.clear()
    self._dd_result.addItem(
        f"已将 {image_count} 张图片和 {label_count} 个标注移至隔离区。"
    )
    self._dd_btn_del.setEnabled(False)
    self._dd_progress.setValue(100)
    location = Path(quarantine_dir).name if quarantine_dir else ""
    suffix = f"：{location}" if location else ""
    _show_dataset_browse_toast(
        f"已隔离 {image_count} 张重复图片{suffix}",
        "OK",
    )


def _on_dd_restore(self) -> None:
    if _dataset_operation_is_running(self):
        return
    dedup_dir = getattr(self, "_dd_dir", "")
    if not dedup_dir:
        _show_dataset_browse_toast("请先选择图片目录", "WARN")
        return
    image_root = Path(dedup_dir).expanduser()
    settings = DatasetDedupSettings.from_config()
    quarantine_base = image_root.parent / (
        f".{image_root.name}{settings.quarantine_suffix}"
    )
    transaction_dir = QFileDialog.getExistingDirectory(
        self,
        "选择要恢复的隔离事务目录",
        str(quarantine_base),
    )
    if not transaction_dir:
        return

    self._dd_btn_scan.setEnabled(False)
    self._dd_btn_del.setEnabled(False)
    self._dd_btn_restore.setEnabled(False)
    self._dd_btn_cancel.setEnabled(True)
    self._dd_btn_restore.setText("恢复中…")
    self._thread = _DedupRestoreThread(
        dedup_dir,
        transaction_dir,
        parent=self,
    )
    self._thread.finished_ok.connect(self._on_dd_restore_done)
    self._thread.cancelled.connect(
        lambda message: _show_dataset_browse_toast(message, "WARN")
    )
    self._thread.error_occurred.connect(
        lambda message: _show_dataset_browse_toast(
            f"恢复失败: {_dataset_browse_preview(message, 'toast_error_message_max_chars')}",
            "ERROR",
        )
    )
    self._thread.finished.connect(
        lambda: (
            self._dd_btn_scan.setEnabled(True),
            self._dd_btn_cancel.setEnabled(False),
            self._dd_btn_del.setEnabled(bool(self._dd_dup_groups)),
            self._dd_btn_restore.setEnabled(True),
            self._dd_btn_restore.setText("恢复隔离"),
        )
    )
    self._thread.start()


def _on_dd_restore_done(self, result: dict) -> None:
    image_count = int(result.get("restored_images", 0))
    label_count = int(result.get("restored_labels", 0))
    self._dd_dup_groups.clear()
    self._dd_result.clear()
    self._dd_result.addItem(
        f"已恢复 {image_count} 张图片和 {label_count} 个标注。"
    )
    self._dd_btn_del.setEnabled(False)
    self._dd_progress.setValue(0)
    _show_dataset_browse_toast(
        f"已恢复 {image_count} 张图片",
        "OK",
    )


def _dataset_operation_is_running(self) -> bool:
    worker = getattr(self, "_thread", None)
    if worker is None or not worker.isRunning():
        return False
    _show_dataset_browse_toast("已有数据集任务正在运行", "WARN")
    return True


def _on_dataset_operation_cancel(self) -> None:
    worker = getattr(self, "_thread", None)
    if worker is None or not worker.isRunning():
        return
    worker.requestInterruption()
    for name in ("_sp_btn_cancel", "_mg_btn_cancel", "_dd_btn_cancel"):
        button = getattr(self, name, None)
        if button is not None:
            button.setEnabled(False)
    _show_dataset_browse_toast("正在取消数据集任务…", "INFO")


def install_dataset_page_browse_tabs(dataset_page_cls) -> None:
    """Attach viewer, split/merge and dedup tabs to DatasetPage."""
    for fn in [
        _build_viewer_tab,
        _on_vw_browse,
        _on_vw_yaml,
        _on_vw_select,
        _on_vw_prev,
        _on_vw_next,
        _on_vw_mark_hard,
        _build_splitmerge_tab,
        _on_sp_browse,
        _on_sp_output_browse,
        _on_sp_start,
        _on_mg_browse,
        _on_mg_start,
        _build_dedup_tab,
        _on_dd_browse,
        _on_dd_scan,
        _on_dd_done,
        _on_dd_delete,
        _on_dd_quarantine_done,
        _on_dd_restore,
        _on_dd_restore_done,
        _dataset_operation_is_running,
        _on_dataset_operation_cancel,
    ]:
        setattr(dataset_page_cls, fn.__name__, fn)


__all__ = ["install_dataset_page_browse_tabs"]
