#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多格式接入转换器与版本历史管理器
合二为一的 Dataset Ingestion & Version Control Dialog
"""

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QLineEdit, QFileDialog, QTabWidget,
    QWidget, QTextEdit, QMessageBox, QComboBox
)

class _IngestThread(QThread):
    log_msg = Signal(str)
    finished_ok = Signal(dict)
    
    def __init__(self, mode, src_path, dst_path, parent=None):
        super().__init__(parent)
        self.mode = mode
        self.src = src_path
        self.dst = dst_path
        
    def run(self):
        try:
            from yolov8.data.format_ingester import FormatIngester
            ingester = FormatIngester()
            self.log_msg.emit(f"开始接管清洗异构格式 => 工作极性模式: {self.mode}")
            if self.mode == "VOC (.xml)":
                res = ingester.convert_voc_to_yolo(self.src, self.dst)
            else:
                res = ingester.convert_coco_to_yolo(self.src, self.dst)
            
            if "error" in res:
                self.log_msg.emit(f"[失败] {res['error']}")
            else:
                self.finished_ok.emit(res)
        except Exception as e:
            self.log_msg.emit(f"[奔溃] {str(e)}")

class _VersionThread(QThread):
    log_msg = Signal(str)
    
    def __init__(self, mode, target_dir, version_id=None, msg=None, parent=None):
        super().__init__(parent)
        self.mode = mode
        self.data_dir = target_dir
        self.ver = version_id
        self.msg = msg
        
    def run(self):
        try:
            from yolov8.data.version_manager import DatasetVersionManager
            import time
            vm = DatasetVersionManager(self.data_dir)
            if self.mode == "snapshot":
                self.log_msg.emit("正在扫描全盘特征并压缩，这可能需要数分钟...")
                res = vm.create_snapshot(self.msg)
                if "error" in res: self.log_msg.emit(res['error'])
                else: self.log_msg.emit(f"✅ 快照封装完美。分配哈希识别码: {res['version_id']}，压缩实体尺寸 {res['zip_size_mb']:.1f} MB。")
            elif self.mode == "rollback":
                self.log_msg.emit(f"⚠️ 正在无情粉碎当前磁盘，执行最高优先级底层覆写恢复至 {self.ver}...")
                time.sleep(1.0) # mock delay
                res = vm.rollback_to(self.ver)
                if "error" in res: self.log_msg.emit(res['error'])
                else: self.log_msg.emit("✅ 卷影还原成功。")
        except Exception as e:
            self.log_msg.emit(f"系统级错误: {str(e)}")


class DataIngestVersionDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("🐙 数据集异构接管网络与基线版本管理器")
        self.resize(600, 480)
        self._build_ui()
        
    def _build_ui(self):
        root = QVBoxLayout(self)
        
        tabs = QTabWidget()
        tabs.addTab(self._build_ingest(), "🔌 异构接入点引擎 (Ingestor)")
        tabs.addTab(self._build_version(), "💾 只读卷影版本控制 (Snapshots)")
        root.addWidget(tabs)
        
    def _build_ingest(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        
        h1 = QHBoxLayout()
        h1.addWidget(QLabel("原始格式载体:"))
        self.fmt_cmb = QComboBox()
        self.fmt_cmb.addItems(["VOC (.xml) 目录", "COCO (.json) 单体描述符"])
        h1.addWidget(self.fmt_cmb)
        lay.addLayout(h1)
        
        self.ing_src = self._add_row(lay, "源头位置:")
        self.ing_dst = self._add_row(lay, "规范化 YOLO 汇出空地:", is_dir=True)
        
        self.btn_ingest = QPushButton("🔥 执行源格式拆解并重装为 YOLO 绝对张量域")
        self.btn_ingest.setObjectName("BtnSuccess")
        self.btn_ingest.clicked.connect(self._run_ingest)
        lay.addWidget(self.btn_ingest)
        
        self.ing_log = QTextEdit(); self.ing_log.setReadOnly(True)
        self.ing_log.setObjectName("IngestLogDisplay")
        lay.addWidget(self.ing_log)
        return w
        
    def _build_version(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        
        self.target_repo = self._add_row(lay, "作用根目录 (Dataset Root):", is_dir=True)
        self.snap_msg = self._add_row(lay, "基线留言备注 (Snapshot Note):", is_dir=None)
        
        h2 = QHBoxLayout()
        self.btn_snap = QPushButton("🔐 生成并持久化磁盘只读快照")
        self.btn_snap.setObjectName("BtnPrimary")
        self.btn_snap.clicked.connect(self._run_snapshot)
        h2.addWidget(self.btn_snap)
        
        self.btn_roll = QPushButton("⏮️ 从指定快照执行硬回滚 (破坏性覆写)")
        self.btn_roll.setObjectName("BtnDanger")
        self.btn_roll.clicked.connect(self._run_rollback)
        h2.addWidget(self.btn_roll)
        lay.addLayout(h2)
        
        self.ver_log = QTextEdit(); self.ver_log.setReadOnly(True)
        self.ver_log.setObjectName("VersionLogDisplay")
        lay.addWidget(self.ver_log)
        return w

    def _add_row(self, layout, text, is_dir=False):
        row = QHBoxLayout()
        row.addWidget(QLabel(text))
        edit = QLineEdit()
        row.addWidget(edit)
        if is_dir is not None:
            btn = QPushButton("浏览")
            def _p():
                if "COCO" in getattr(self, "fmt_cmb", QComboBox()).currentText() and not is_dir and is_dir is not None:
                     p, _ = QFileDialog.getOpenFileName(self, "选择JSON")
                else:
                     p = QFileDialog.getExistingDirectory(self, "选择文件夹")
                if p: edit.setText(p)
            btn.clicked.connect(_p)
            row.addWidget(btn)
        layout.addLayout(row)
        return edit

    def _run_ingest(self):
        if not self.ing_src.text() or not self.ing_dst.text(): return
        self.btn_ingest.setEnabled(False)
        m = "VOC (.xml)" if "VOC" in self.fmt_cmb.currentText() else "COCO (.json)"
        self.t_ing = _IngestThread(m, self.ing_src.text(), self.ing_dst.text())
        self.t_ing.log_msg.connect(self.ing_log.append)
        def _ok(res):
            self.ing_log.append(f"✅ 处理完成，成功剥离出 {res['success']} 个样本。")
            self.ing_log.append(f"发现标签拓扑结构字典: {res['classes_detected']}")
            self.btn_ingest.setEnabled(True)
        self.t_ing.finished_ok.connect(_ok)
        self.t_ing.start()

    def _run_snapshot(self):
        if not self.target_repo.text(): return
        self.btn_snap.setEnabled(False)
        self.t_v1 = _VersionThread("snapshot", self.target_repo.text(), msg=self.snap_msg.text())
        self.t_v1.log_msg.connect(self.ver_log.append)
        self.t_v1.finished.connect(lambda: self.btn_snap.setEnabled(True))
        self.t_v1.start()
        
    def _run_rollback(self):
        if not self.target_repo.text(): return
        ver, ok = \
            QFileDialog.getOpenFileName(self, "选择历史存档 (Snapshot .zip)", "dataset_snapshots", "ZIP (*.zip)")
        if not ok or not ver: return
        import os
        vid = os.path.basename(ver).replace(".zip", "")
        self.btn_roll.setEnabled(False)
        self.t_v2 = _VersionThread("rollback", self.target_repo.text(), version_id=vid)
        self.t_v2.log_msg.connect(self.ver_log.append)
        self.t_v2.finished.connect(lambda: self.btn_roll.setEnabled(True))
        self.t_v2.start()
