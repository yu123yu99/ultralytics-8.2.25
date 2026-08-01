#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""手动标注页（已拆分 helpers 与 sections）。"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget

from yolov8.gui.widgets.manual_annotation_tab_helpers import AnnotationCanvas
from yolov8.gui.widgets.manual_annotation_tab_sections import (
    install_manual_annotation_tab_sections,
)
from yolov8.utils.config_manager import ConfigManager


logger = logging.getLogger(__name__)


class ManualAnnotationTab(QWidget):
    """用于绘制并保存 YOLO 格式框标注的轻量页面。"""

    AnnotationCanvas = AnnotationCanvas

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image_files = []
        self.current_idx = -1
        self.classes = ["目标"]
        self.image_dir = ""
        self.label_dir = ""
        self.init_ui()

    def on_open_dir(self):
        directory = QFileDialog.getExistingDirectory(self, "选择图片目录", "")
        if not directory:
            return
        self.open_directory(directory)

    def open_directory(self, directory):
        self.image_dir = directory

        parent_dir = Path(directory).parent
        self.label_dir = str(parent_dir / "labels")
        if not Path(self.label_dir).exists():
            self.label_dir = directory

        self.lbl_dir_info.setText(
            f"图片: {Path(self.image_dir).name}\n标注: {Path(self.label_dir).name}"
        )

        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.image_files = sorted(
            [f for f in os.listdir(directory) if Path(f).suffix.lower() in valid_exts]
        )

        self.list_images.clear()
        self.list_images.addItems(self.image_files)

        for classes_path in (
            Path(directory) / "classes.txt",
            parent_dir / "classes.txt",
            parent_dir / "labels" / "classes.txt",
        ):
            if classes_path.exists():
                self._load_classes_file(str(classes_path))
                break

        if self.image_files:
            self.list_images.setCurrentRow(0)

    def on_load_classes(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 classes.txt 文件",
            "",
            "文本文件 (*.txt)",
        )
        if path:
            self._load_classes_file(path)

    def _load_classes_file(self, path: str):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                classes = [line.strip() for line in handle.readlines() if line.strip()]
            if classes:
                self.classes = classes
                self.combo_classes.clear()
                self.combo_classes.addItems(self.classes)
        except Exception as exc:
            QMessageBox.warning(self, "错误", f"加载类别文件失败: {exc}")

    def on_class_changed(self, index: int):
        if index >= 0:
            self.canvas.current_class_id = index
            self.canvas.current_class_name = self.classes[index]

    def on_image_selected(self, current_row: int):
        if current_row < 0 or current_row >= len(self.image_files):
            return

        if self.current_idx != -1 and self.current_idx != current_row:
            self.on_save_label()

        self.current_idx = current_row
        img_name = self.image_files[current_row]
        img_path = os.path.join(self.image_dir, img_name)

        self.lbl_current_img.setText(f"{img_name} ({current_row + 1}/{len(self.image_files)})")
        self.canvas.load_image(img_path)

        txt_name = Path(img_name).stem + ".txt"
        txt_path = os.path.join(self.label_dir, txt_name)
        if os.path.exists(txt_path):
            self.load_yolo_labels(txt_path)
        else:
            self.canvas.boxes = []
            self.canvas.update()

    def load_yolo_labels(self, txt_path):
        try:
            with open(txt_path, "r", encoding="utf-8") as handle:
                lines = handle.readlines()

            width = self.canvas.img_pixmap.width()
            height = self.canvas.img_pixmap.height()
            boxes = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:5])

                    rect_w = bw * width
                    rect_h = bh * height
                    x = cx * width - rect_w / 2
                    y = cy * height - rect_h / 2

                    class_name = (
                        self.classes[class_id]
                        if class_id < len(self.classes)
                        else f"cls_{class_id}"
                    )
                    boxes.append((class_id, class_name, QRectF(x, y, rect_w, rect_h)))
            self.canvas.boxes = boxes
            self.canvas.update()
        except Exception as exc:
            logger.warning("Failed to load YOLO labels from %s: %s", txt_path, exc)
            QMessageBox.warning(self, "Label load failed", f"Unable to load labels:\n{exc}")

    def on_save_label(self):
        if self.current_idx < 0:
            return
        if not hasattr(self.canvas, "img_pixmap") or not self.canvas.img_pixmap:
            return

        img_name = self.image_files[self.current_idx]
        txt_name = Path(img_name).stem + ".txt"

        os.makedirs(self.label_dir, exist_ok=True)
        txt_path = os.path.join(self.label_dir, txt_name)

        width = self.canvas.img_pixmap.width()
        height = self.canvas.img_pixmap.height()

        lines = []
        for class_id, _, rect in self.canvas.boxes:
            cx = (rect.x() + rect.width() / 2) / width
            cy = (rect.y() + rect.height() / 2) / height
            bw = rect.width() / width
            bh = rect.height() / height

            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            bw = max(0.0, min(1.0, bw))
            bh = max(0.0, min(1.0, bh))

            lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        try:
            with open(txt_path, "w", encoding="utf-8") as handle:
                handle.write(("\n".join(lines) + "\n") if lines else "")
        except Exception as exc:
            logger.error("Failed to save YOLO labels to %s: %s", txt_path, exc)
            QMessageBox.critical(self, "Label save failed", f"Unable to save labels:\n{exc}")

    def on_prev_image(self):
        if self.current_idx > 0:
            self.list_images.setCurrentRow(self.current_idx - 1)

    def on_next_image(self):
        if self.current_idx < len(self.image_files) - 1:
            self.list_images.setCurrentRow(self.current_idx + 1)

    def on_smart_annotate(self):
        if self.current_idx < 0:
            QMessageBox.warning(self, "提示", "请先选择一张图片")
            return

        img_name = self.image_files[self.current_idx]
        img_path = os.path.join(self.image_dir, img_name)

        runtime = None
        try:
            from yolov8.core.raw_inference_runtime import (
                RawInferenceRuntime,
                load_raw_inference_runtime,
            )
            from yolov8.utils.inference_config import build_inference_params

            cfg = ConfigManager()
            runtime = load_raw_inference_runtime(
                None,
                cfg,
                runtime_factory=RawInferenceRuntime,
            )
            conf = build_inference_params(cfg)["conf"]
            results = runtime.predict(img_path, conf=conf, verbose=False)

            if not results:
                QMessageBox.information(self, "提示", "未检测到目标")
                return

            new_boxes = []
            for box in results[0].boxes:
                box_xywh = box.xywh[0].cpu().numpy()
                class_id_model = int(box.cls[0].item())
                class_name = runtime.names[class_id_model]

                if class_name not in self.classes:
                    self.classes.append(class_name)
                    self.combo_classes.addItem(class_name)

                class_id = self.classes.index(class_name)

                rect_w = float(box_xywh[2])
                rect_h = float(box_xywh[3])
                x = float(box_xywh[0]) - rect_w / 2
                y = float(box_xywh[1]) - rect_h / 2
                new_boxes.append((class_id, class_name, QRectF(x, y, rect_w, rect_h)))

            self.canvas.boxes.extend(new_boxes)
            self.canvas.update()

        except ImportError:
            QMessageBox.warning(
                self,
                "错误",
                "未安装 ultralytics，无法使用智能标注。",
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                "推理错误",
                f"智能标注失败:\n{exc}",
            )
        finally:
            if runtime is not None:
                runtime.release()

    def on_version_control(self):
        if not self.image_dir:
            QMessageBox.warning(self, "提示", "请先打开图片目录。")
            return

        try:
            from yolov8.gui.widgets.version_control_dialog import VersionControlDialog

            os.makedirs(self.label_dir, exist_ok=True)
            dialog = VersionControlDialog(self.image_dir, self.label_dir, self)
            if dialog.exec():
                self.open_directory(self.image_dir)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "错误",
                f"无法打开版本管理面板:\n{exc}",
            )


install_manual_annotation_tab_sections(ManualAnnotationTab)


__all__ = ["ManualAnnotationTab", "AnnotationCanvas"]
