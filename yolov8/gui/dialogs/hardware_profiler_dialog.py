#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
硬件极限压测剖析器 (Hardware Profiler Dialog)
"""

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QLineEdit, QFileDialog, QSpinBox, 
    QTextEdit, QMessageBox, QGroupBox, QFormLayout
)

class _ProfileThread(QThread):
    log_msg = Signal(str)
    result_ready = Signal(dict, dict)
    error_occurred = Signal(str)
    
    def __init__(self, model_path: str, imgsz: int, parent=None):
        super().__init__(parent)
        self.model_path = model_path
        self.imgsz = imgsz
        
    def run(self):
        try:
            from yolov8.optimization.hardware_profiler import HardwareProfiler
            p = HardwareProfiler(self.model_path)
            self.log_msg.emit("=> 开始阶段1：动态探测最大安全 Batch Size...")
            res_batch = p.profile_max_batch_size(self.imgsz)
            
            self.log_msg.emit("=> 开始阶段2：端到端延迟分布剖析 (FPS测试)...")
            res_latency = p.profile_latency_breakdown(self.imgsz, num_iters=30)
            
            self.result_ready.emit(res_batch, res_latency)
        except Exception as e:
            self.error_occurred.emit(str(e))

class HardwareProfilerDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("⚡ 硬件极限性能压测器")
        self.resize(550, 450)
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        
        row = QHBoxLayout()
        row.addWidget(QLabel("目标模型 (.pt/.engine):"))
        self.model_edit = QLineEdit()
        row.addWidget(self.model_edit)
        btn_m = QPushButton("浏览")
        btn_m.setObjectName("BtnSecondary")
        btn_m.clicked.connect(lambda: self.model_edit.setText(QFileDialog.getOpenFileName(self, "选择模型")[0]))
        row.addWidget(btn_m)
        root.addLayout(row)
        
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("测算输入尺寸 (Img Size):"))
        self.imgsz_spn = QSpinBox()
        self.imgsz_spn.setRange(32, 2048)
        self.imgsz_spn.setValue(640)
        self.imgsz_spn.setSingleStep(32)
        r2.addWidget(self.imgsz_spn)
        r2.addStretch()
        root.addLayout(r2)
        
        self.btn_run = QPushButton("🚀 启动破坏性深层压测 (可能引起闪屏)")
        self.btn_run.setObjectName("BtnPrimary")
        self.btn_run.clicked.connect(self._on_run)
        root.addWidget(self.btn_run)
        
        self.log_txt = QTextEdit()
        self.log_txt.setReadOnly(True)
        self.log_txt.setObjectName("IngestLogDisplay")
        root.addWidget(self.log_txt)
        
    def _on_run(self):
        m = self.model_edit.text()
        if not m:
            QMessageBox.warning(self, "错误", "请选择要压测的模型")
            return
            
        self.btn_run.setEnabled(False)
        self.log_txt.clear()
        self.log_txt.append("警告：即将产生巨大 VRAM 吞吐，请勿在此时进行其他任务...")
        
        self.t = _ProfileThread(m, self.imgsz_spn.value())
        self.t.log_msg.connect(self.log_txt.append)
        self.t.error_occurred.connect(lambda e: self.log_txt.append(f"[压测中断] {e}"))
        
        def _on_ok(r1, r2):
            self.log_txt.append("\n" + "="*40)
            self.log_txt.append(f"✅ 压测报告完毕：")
            self.log_txt.append(f"  [防 OOM 边界] 显卡最大支持并发 Batch Size: {r1.get('max_safe_batch_size', '未知')}")
            self.log_txt.append(f"  [流水线耗时] 前处理(CPU->GPU): {r2.get('avg_preprocess_ms',0):.2f}ms")
            self.log_txt.append(f"  [流水线耗时] 芯核网络推理:    {r2.get('avg_inference_ms',0):.2f}ms")
            self.log_txt.append(f"  [流水线耗时] 后置清洗与NMS:   {r2.get('avg_postprocess_ms',0):.2f}ms")
            self.log_txt.append(f"  [极限预测值] 理论端到端 FPS:  {r2.get('simulated_fps',0):.1f} FPS")
            self.log_txt.append("="*40)
            
        self.t.result_ready.connect(_on_ok)
        self.t.finished.connect(lambda: self.btn_run.setEnabled(True))
        self.t.start()
