#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型精度无损对准验证器 (Precision Align Dialog)
比较 .pt 与 .engine/.onnx 之间的推理的一致性。
"""

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QLineEdit, QFileDialog, QTextEdit, QMessageBox
)

class _AlignThread(QThread):
    log_msg = Signal(str)
    result_ready = Signal(dict)
    
    def __init__(self, pt_path, eg_path, test_img, parent=None):
        super().__init__(parent)
        self.pt_path = pt_path
        self.eg_path = eg_path
        self.test_img = test_img
        
    def run(self):
        try:
            from yolov8.utils.model_manager import model_manager
            from yolov8.optimization.precision_aligner import PrecisionAligner
            
            self.log_msg.emit("=> 正在载入基准模型 (PT)...")
            m_pt = model_manager.get_model(self.pt_path)
            self.log_msg.emit("=> 正在载入待测加速模型 (Engine/ONNX)...")
            m_eg = model_manager.get_model(self.eg_path)
            
            aligner = PrecisionAligner(m_pt, m_eg)
            self.log_msg.emit(f"=> 开始执行单图对准像素级比对: {self.test_img}")
            res = aligner.compare_on_image(self.test_img)
            self.result_ready.emit(res)
        except Exception as e:
            self.log_msg.emit(f"[错误] 对准失败: {e}")

class PrecisionAlignDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("🎯 模型转换精度对准验证 (Precision Alignment)")
        self.resize(550, 450)
        self.setStyleSheet(
            "QDialog{background:#111827;} QLabel{color:#E5E7EB;}"
            "QPushButton{background:#374151;color:#F3F4F6;border-radius:4px;padding:6px;}"
            "QPushButton[objectName='Primary']{background:#8B5CF6;font-weight:bold;}"
            "QLineEdit{background:#1F2937;color:#F9FAFB;border:1px solid #4B5563;border-radius:3px;padding:3px;}"
        )
        self._build_ui()
        
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)
        
        self.pt_edit = self._add_row(root, "原始权重 (FP32 .pt):")
        self.eg_edit = self._add_row(root, "转换后权重 (.engine/.onnx):")
        self.img_edit = self._add_row(root, "测试参考图像 (Reference Img):")
        
        self.btn_run = QPushButton("⚡ 执行跨平台一致性对准测试")
        self.btn_run.setObjectName("Primary")
        self.btn_run.clicked.connect(self._run)
        root.addWidget(self.btn_run)
        
        self.log_txt = QTextEdit(); self.log_txt.setReadOnly(True)
        self.log_txt.setStyleSheet("background:#080B14; color:#A78BFA; font-family:'Cascadia Code','Consolas','Courier New';")
        root.addWidget(self.log_txt)
        
    def _add_row(self, layout, text):
        row = QHBoxLayout()
        row.addWidget(QLabel(text))
        e = QLineEdit()
        row.addWidget(e)
        btn = QPushButton("浏览")
        btn.clicked.connect(lambda: e.setText(QFileDialog.getOpenFileName(self, "选择模型文件")[0]))
        row.addWidget(btn)
        layout.addLayout(row)
        return e
        
    def _run(self):
        p, e, i = self.pt_edit.text(), self.eg_edit.text(), self.img_edit.text()
        if not p or not e or not i:
            QMessageBox.warning(self, "信息缺失", "必须同时提供 基准项 和 待测项 进行比对。")
            return
            
        self.btn_run.setEnabled(False)
        self.log_txt.clear()
        
        self.thread = _AlignThread(p, e, i)
        self.thread.log_msg.connect(self.log_txt.append)
        
        def _ok(r):
            self.log_txt.append("\n" + "="*45)
            self.log_txt.append(f"📊 精度对准结论: {r['alignment_status']}")
            self.log_txt.append(f"  - 框中心距离偏离均值 (MAE): {r['mean_box_mae_px']:.3f} px")
            self.log_txt.append(f"  - 置信度数值偏离均值: {r['mean_conf_mae']:.4f}")
            self.log_txt.append(f"  - 平均重合度 (Mean IoU): {r['mean_iou']:.4f}")
            self.log_txt.append(f"  - 加速倍率 (Speedup): {r['speedup_ratio']:.2f}x")
            self.log_txt.append("="*45)
            self.btn_run.setEnabled(True)
            
        self.thread.result_ready.connect(_ok)
        self.thread.start()
