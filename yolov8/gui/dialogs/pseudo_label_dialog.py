#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
半监督伪标签提纯引擎 (Pseudo-Label Dialog)
此对话框允许用户选择强大的教师模型来自动为主目录下的海量图像生成高置信度 YOLO 伪标签。
"""

import os
from pathlib import Path
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QLineEdit, QFileDialog, QSpinBox, 
    QDoubleSpinBox, QTextEdit, QMessageBox
)

class _PseudoLabelThread(QThread):
    log_msg = Signal(str)
    result_ready = Signal(dict)
    error_occurred = Signal(str)
    
    def __init__(self, model_path: str, img_dir: str, out_dir: str, conf: float, min_area: int, margin: int, parent=None):
        super().__init__(parent)
        self.model_path = model_path
        self.img_dir = img_dir
        self.out_dir = out_dir if out_dir else None
        self.conf = conf
        self.min_area = min_area
        self.margin = margin
        
    def run(self):
        try:
            from yolov8.data.pseudo_labeler import PseudoLabeler
            import logging
            from yolov8.utils.model_manager import model_manager
            
            # 捕获日志
            class _Handler(logging.Handler):
                def __init__(self, sig):
                    super().__init__()
                def emit(self, record):
                    self.sig.emit(self.format(record))
                    
            logger = logging.getLogger("yolov8.data.pseudo_labeler")
            h = _Handler(self.log_msg)
            h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
            logger.addHandler(h)
            logger.setLevel(logging.INFO)
            
            labeler = PseudoLabeler(self.model_path)
            res = labeler.generate_yolo_labels(
                unlabeled_dir=self.img_dir,
                output_labels_dir=self.out_dir,
                conf_thres=self.conf,
                min_box_area=self.min_area,
                ignore_edge_margin=self.margin
            )
            logger.removeHandler(h)
            self.result_ready.emit(res)
        except Exception as e:
            self.error_occurred.emit(str(e))

class PseudoLabelDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("🏷️ 半监督伪打标与提纯引擎")
        self.resize(650, 480)
        self.setStyleSheet(
            "QDialog{background:#111827;} QLabel{color:#E5E7EB;}"
            "QPushButton{background:#374151;color:#F3F4F6;border-radius:4px;padding:6px;}"
            "QPushButton[objectName='Primary']{background:#3B82F6;font-weight:bold;}"
            "QLineEdit,QSpinBox,QDoubleSpinBox{background:#1F2937;color:#F9FAFB;border:1px solid #4B5563;border-radius:3px;padding:3px;}"
        )
        self._build_ui()
        
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)
        
        # Paths
        self._add_path_row(root, "教师模型 (Teacher):", "_model_path", "选择 YOLO 模型 (.pt/.engine)")
        self._add_path_row(root, "无标签图库 (Unlabeled):", "_img_dir", "选择图片目录", is_dir=True)
        self._add_path_row(root, "输出标签目录 (可选):", "_out_dir", "留空则在同一级创建 pseudo_labels", is_dir=True)
        
        # Thresholds
        h1 = QHBoxLayout()
        h1.addWidget(QLabel("置信度防线 (Conf):"))
        self._conf_spn = QDoubleSpinBox()
        self._conf_spn.setRange(0.1, 1.0)
        self._conf_spn.setValue(0.75)
        self._conf_spn.setSingleStep(0.05)
        h1.addWidget(self._conf_spn)
        
        h1.addWidget(QLabel("  最小区域 (Pixels):"))
        self._area_spn = QSpinBox()
        self._area_spn.setRange(0, 10000)
        self._area_spn.setValue(400)
        self._area_spn.setSingleStep(100)
        h1.addWidget(self._area_spn)
        
        h1.addWidget(QLabel("  边缘忽略边距:"))
        self._margin_spn = QSpinBox()
        self._margin_spn.setRange(0, 500)
        self._margin_spn.setValue(5)
        h1.addWidget(self._margin_spn)
        h1.addStretch()
        root.addLayout(h1)
        
        # Run btn
        self.btn_run = QPushButton("⚡ 生成高配伪标签库")
        self.btn_run.setObjectName("Primary")
        self.btn_run.clicked.connect(self._on_run)
        root.addWidget(self.btn_run)
        
        # Log
        self.log_txt = QTextEdit()
        self.log_txt.setReadOnly(True)
        self.log_txt.setStyleSheet("background:#0A0E1A; color:#A5B4FC; font-family:Consolas,monospace;")
        root.addWidget(self.log_txt)

    def _add_path_row(self, layout, label, attr, placeholder, is_dir=False):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        edit = QLineEdit(); edit.setPlaceholderText(placeholder)
        setattr(self, attr, edit)
        row.addWidget(edit)
        btn = QPushButton("浏览")
        def _pick():
            if is_dir:
                p = QFileDialog.getExistingDirectory(self, "选择文件夹")
            else:
                p, _ = QFileDialog.getOpenFileName(self, "选择文件")
            if p: edit.setText(p)
        btn.clicked.connect(_pick)
        row.addWidget(btn)
        layout.addLayout(row)
        
    def _on_run(self):
        m = self._model_path.text()
        i = self._img_dir.text()
        if not m or not i:
            QMessageBox.warning(self, "错误", "请先选择教师模型和无标签图库路径！")
            return
            
        self.btn_run.setEnabled(False)
        self.log_txt.clear()
        self.log_txt.append("=> 初始化伪标签提纯引擎...")
        
        self.t = _PseudoLabelThread(
            m, i, self._out_dir.text(), 
            self._conf_spn.value(), self._area_spn.value(), self._margin_spn.value()
        )
        self.t.log_msg.connect(self.log_txt.append)
        self.t.error_occurred.connect(lambda e: self.log_txt.append(f"[致命错误] {e}"))
        self.t.result_ready.connect(lambda r: self.log_txt.append(f"\n✅ 任务成功结束。\n生成成功件数: {r['success']}\n提纯/过滤无效件数: {r['empty_or_filtered']}\n位置: {r['output_dir']}"))
        self.t.finished.connect(lambda: self.btn_run.setEnabled(True))
        self.t.start()
