#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多路混合网络对抗预测器 (Hybrid Ensemble Dialog)
"""

import cv2
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QFileDialog, QListWidget, QDoubleSpinBox, QMessageBox
)

class _EnsembleThread(QThread):
    result_ready = Signal(object, list)
    error_occurred = Signal(str)
    
    def __init__(self, models: list, image_path: str, iou: float, conf: float, parent=None):
        super().__init__(parent)
        self.models = models
        self.image_path = image_path
        self.iou = iou
        self.conf = conf
        
    def run(self):
        try:
            from yolov8.core.ensemble_predictor import EnsembleHybridPredictor
            import numpy as np
            
            img = cv2.imread(self.image_path)
            if img is None:
                raise ValueError("读取图像失败")
                
            predictor = EnsembleHybridPredictor(self.models)
            results = predictor.predict_hybrid(img, conf=self.conf, iou_threshold=self.iou)
            
            # 画框供预览
            for res in results:
                bx = res['bbox']
                c = res['conf']
                src = res['model_origin']
                
                # 不同模型来源画不同颜色
                color = (0, 255, 0) if src == 0 else (255, 100, 0) if src == 1 else (0, 100, 255)
                cv2.rectangle(img, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), color, 2)
                cv2.putText(img, f"M{src}:{c:.2f}", (int(bx[0]), int(bx[1])-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
            # BGR TO RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, c = img_rgb.shape
            qimg = QImage(img_rgb.data, w, h, w*c, QImage.Format.Format_RGB888)
            pix = QPixmap.fromImage(qimg)
            self.result_ready.emit(pix, results)
        except Exception as e:
            self.error_occurred.emit(str(e))

class HybridEnsembleDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("⚔️ 多模型混合推理沙盘 (Ensemble & WBF)")
        self.resize(800, 600)
        self._build_ui()
        
    def _build_ui(self):
        root = QVBoxLayout(self)
        
        # Models List
        h1 = QHBoxLayout()
        self.model_list = QListWidget()
        self.model_list.setFixedHeight(100)
        h1.addWidget(self.model_list)
        
        v1 = QVBoxLayout()
        btn_add = QPushButton("➕ 添加对抗模型")
        btn_add.clicked.connect(self._add_model)
        v1.addWidget(btn_add)
        btn_rm = QPushButton("➖ 移除选中")
        btn_rm.clicked.connect(self._rm_model)
        v1.addWidget(btn_rm)
        h1.addLayout(v1)
        root.addLayout(h1)
        
        # Test Image
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("测试图像验证:"))
        self.img_lbl = QLabel("未选择")
        self.img_lbl.setObjectName("MutedText")
        h2.addWidget(self.img_lbl, 1)
        btn_img = QPushButton("选择文件")
        btn_img.clicked.connect(self._pick_img)
        h2.addWidget(btn_img)
        root.addLayout(h2)
        
        # Params
        h3 = QHBoxLayout()
        h3.addWidget(QLabel("置信度:"))
        self.conf = QDoubleSpinBox(); self.conf.setRange(0.01, 1.0); self.conf.setValue(0.25)
        h3.addWidget(self.conf)
        h3.addWidget(QLabel("  融合抑制 IoU:"))
        self.iou = QDoubleSpinBox(); self.iou.setRange(0.01, 1.0); self.iou.setValue(0.50)
        h3.addWidget(self.iou)
        h3.addStretch()
        self.btn_run = QPushButton("⚡ 执行混合对抗推理")
        self.btn_run.setObjectName("BtnPrimary")
        self.btn_run.clicked.connect(self._run)
        h3.addWidget(self.btn_run)
        root.addLayout(h3)
        
        # Canvas
        self.canvas = QLabel("加载图片和模型进行效果比对...")
        self.canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.setObjectName("EnsembleCanvas")
        root.addWidget(self.canvas, 1)
        
        self.img_path = ""
        
    def _add_model(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择协同模型")
        if p: self.model_list.addItem(p)
        
    def _rm_model(self):
        it = self.model_list.takeItem(self.model_list.currentRow())
        if it: del it
        
    def _pick_img(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择图片")
        if p: 
            self.img_path = p
            self.img_lbl.setText(p)
            
    def _run(self):
        models = [self.model_list.item(i).text() for i in range(self.model_list.count())]
        if len(models) < 2:
            QMessageBox.warning(self, "需要组队", "对抗融合至少需要导入 2 个模型！")
            return
        if not self.img_path:
            QMessageBox.warning(self, "缺图", "请选择验证图片！")
            return
            
        self.btn_run.setEnabled(False)
        self.canvas.setText("正在执行重型多并发推导...")
        self.t = _EnsembleThread(models, self.img_path, self.iou.value(), self.conf.value(), self)
        
        def _ok(pix, res):
            self.canvas.setPixmap(pix.scaled(self.canvas.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            sum_txt = f"成功融合！最终筛出 {len(res)} 个金子目标。"
            QMessageBox.information(self, "成功", sum_txt)
            
        self.t.result_ready.connect(_ok)
        self.t.error_occurred.connect(lambda e: self.canvas.setText(f"发生错误: {e}"))
        self.t.finished.connect(lambda: self.btn_run.setEnabled(True))
        self.t.start()
