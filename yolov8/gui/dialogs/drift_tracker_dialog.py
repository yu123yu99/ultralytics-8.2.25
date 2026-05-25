#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据分布漂移与一致性跟踪器 (Drift Tracker Dialog)
"""

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QLineEdit, QFileDialog, QTextEdit, QMessageBox
)

class _DriftThread(QThread):
    log_msg = Signal(str)
    result_ready = Signal(dict)
    error_occurred = Signal(str)
    
    def __init__(self, src_dir: str, tgt_dir: str, parent=None):
        super().__init__(parent)
        self.src_dir = src_dir
        self.tgt_dir = tgt_dir
        
    def run(self):
        try:
            from yolov8.data.drift_tracker import DriftTracker
            import logging
            
            tracker = DriftTracker(bins=64)
            self.log_msg.emit("=> 分析基准源图库 HSV 色彩分布与概率表征...")
            p_dist = tracker.analyze_distribution(self.src_dir)
            
            self.log_msg.emit("=> 分析目标环境图库 HSV 色彩分布与概率表征...")
            q_dist = tracker.analyze_distribution(self.tgt_dir)
            
            kl_val = float(tracker.calculate_kl_divergence(p_dist, q_dist))
            
            lvl = "正常 (Normal)"
            if kl_val > 0.8: lvl = "剧烈漂移 (Severe Drift) - 模型可能失效！"
            elif kl_val > 0.35: lvl = "中度警报 (Moderate Drift) - 建议混入微调"
            
            res = {"kl_divergence": kl_val, "drift_assessment": lvl}
            self.result_ready.emit(res)
        except Exception as e:
            self.error_occurred.emit(str(e))

class DriftTrackerDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("📉 分布一致性与特征漂移预警 (Drift Tracker)")
        self.resize(550, 400)
        self._build_ui()
        
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)
        
        self.src_edit = self._add_dir_row(root, "基准训练集 (Source):", "选择完美采样的原初训练底库")
        self.tgt_edit = self._add_dir_row(root, "生产截获集 (Target):", "选择现场截回或推理部署中的实际图片流")
        
        self.btn_run = QPushButton("⚖️ 执行双向 KL 散度测量评测")
        self.btn_run.setObjectName("BtnWarning")
        self.btn_run.clicked.connect(self._run)
        root.addWidget(self.btn_run)
        
        self.log_txt = QTextEdit()
        self.log_txt.setReadOnly(True)
        self.log_txt.setObjectName("DriftLogDisplay")
        root.addWidget(self.log_txt)
        
    def _add_dir_row(self, layout, label, placeholder):
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        edit = QLineEdit(); edit.setPlaceholderText(placeholder)
        row.addWidget(edit)
        btn = QPushButton("浏览")
        btn.clicked.connect(lambda: edit.setText(QFileDialog.getExistingDirectory(self, "选择文件夹")))
        row.addWidget(btn)
        layout.addLayout(row)
        return edit
        
    def _run(self):
        s = self.src_edit.text()
        t = self.tgt_edit.text()
        if not s or not t:
            QMessageBox.warning(self, "提示", "请完整选择参与对比的两端数据集目录。")
            return
            
        self.btn_run.setEnabled(False)
        self.log_txt.clear()
        
        self.t = _DriftThread(s, t)
        self.t.log_msg.connect(self.log_txt.append)
        self.t.error_occurred.connect(lambda e: self.log_txt.append(f"[失败] {e}"))
        
        def _ok(res):
            self.log_txt.append("\n" + "="*40)
            self.log_txt.append(f"📊 宏观非参分布差异 KL Divergence: {res['kl_divergence']:.4f}")
            self.log_txt.append(f"🚨 系统漂移定性定级评估: {res['drift_assessment']}")
            self.log_txt.append("="*40)
            
        self.t.result_ready.connect(_ok)
        self.t.finished.connect(lambda: self.btn_run.setEnabled(True))
        self.t.start()
