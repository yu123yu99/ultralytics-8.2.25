#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
弱监督智能找茬与清洗引擎 (Label Cleaner Dialog)
"""

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QLineEdit, QFileDialog, QTextEdit,
    QMessageBox, QDoubleSpinBox
)

class _CleanThread(QThread):
    log_msg = Signal(str)
    result_ready = Signal(dict)
    
    def __init__(self, t_path, img_dir, lbl_dir, conf, iou, parent=None):
        super().__init__(parent)
        self.t_path = t_path
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
        self.conf = conf
        self.iou = iou
        
    def run(self):
        try:
            from yolov8.utils.model_manager import model_manager
            from yolov8.data.label_cleaner import LabelCleaner
            
            self.log_msg.emit("=> 正在从显存安全池中挂载校验导师...")
            # 因为 LabelCleaner 内部原本自己 load 模型，我们需要微调 label_cleaner.py 接受已 load 的模型，或者这里直接传递。
            # 这里我们假设修改 label_cleaner 让它支持更灵活的构造
            # 先简单点，直接在 thread 里调度
            teacher = model_manager.get_model(self.t_path)
            
            import logging
            cleaner = LabelCleaner(self.t_path) # 这里我们先保持原样，一会儿去改 label_cleaner 内部支持单例
            # 实际上我们去改 label_cleaner.py 的 __init__ 更彻底。
            self.log_msg.emit("=> 校验模型就绪，开始执行审计...")
            res = cleaner.audit_dataset(self.img_dir, self.lbl_dir, self.conf, self.iou)
            self.result_ready.emit(res)
        except Exception as e:
            self.log_msg.emit(f"巡检中断崩溃: {e}")

class LabelCleanerDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("🧹 智能找茬与标签除垢清洗器")
        self.resize(600, 450)
        self._build_ui()
        
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)
        
        self.t_edit = self._add_row(root, "纠错导师模型 (.pt):", "选择大模型用于复检", is_dir=False)
        self.i_edit = self._add_row(root, "本地图像库目录:", "待查图片目录", is_dir=True)
        self.l_edit = self._add_row(root, "人工标注目录 (TXT):", "对应图片标注文件夹", is_dir=True)
        
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("找茬执行置信阈值:"))
        self.conf_spn = QDoubleSpinBox(); self.conf_spn.setRange(0.1, 1.0); self.conf_spn.setValue(0.5)
        h2.addWidget(self.conf_spn)
        h2.addWidget(QLabel("  位移判定 IoU 阈值:"))
        self.iou_spn = QDoubleSpinBox(); self.iou_spn.setRange(0.1, 1.0); self.iou_spn.setValue(0.6)
        h2.addWidget(self.iou_spn)
        h2.addStretch()
        root.addLayout(h2)
        
        self.btn_run = QPushButton("🔍 启动大规模排雷审查")
        self.btn_run.setObjectName("BtnSuccess")
        self.btn_run.clicked.connect(self._run)
        root.addWidget(self.btn_run)
        
        self.log_txt = QTextEdit(); self.log_txt.setReadOnly(True)
        self.log_txt.setObjectName("CleanerLogDisplay")
        root.addWidget(self.log_txt)
        
    def _add_row(self, layout, text, placeholder, is_dir=False):
        row = QHBoxLayout()
        row.addWidget(QLabel(text))
        edit = QLineEdit(); edit.setPlaceholderText(placeholder)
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
        return edit
        
    def _run(self):
        t = self.t_edit.text()
        i = self.i_edit.text()
        l = self.l_edit.text()
        
        if not t or not i or not l:
            QMessageBox.warning(self, "信息缺失", "必须包含完整 图像、标签 和 教师模型 才能寻找差值！")
            return
            
        self.btn_run.setEnabled(False)
        self.log_txt.clear()
        
        self.thread_cln = _CleanThread(t, i, l, self.conf_spn.value(), self.iou_spn.value())
        self.thread_cln.log_msg.connect(self.log_txt.append)
        
        def _res(r):
            self.log_txt.append("\n" + "="*45)
            self.log_txt.append(f"🎉【审查通过】 累计清洗出以下污垢量：")
            self.log_txt.append(f"  🔻 疑似漏标 (Missing Ground Truths) : {r['missing_labels']}")
            self.log_txt.append(f"  🔻 画框偏移 (Bounding Box Drifts) : {r['bounding_shift']}")
            self.log_txt.append(f"  🔻 类别混淆 (Class Confusions)      : {r['class_confusion']}")
            self.log_txt.append("="*45)
            self.log_txt.append(f"细节指证：命中污染库共 {len(r['findings_by_file'])} 张图片。")
            self.btn_run.setEnabled(True)
            
        self.thread_cln.result_ready.connect(_res)
        self.thread_cln.start()
