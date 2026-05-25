#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集版本控制对话框
用于创建数据集快照、预览版本差异和回滚操作。
"""

import os
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QPushButton, QLabel, QMessageBox, QSplitter, QTextEdit, QInputDialog, QWidget
)
from yolov8.data.dataset_versioning import DatasetVersionManager

class VersionControlDialog(QDialog):
    def __init__(self, images_dir: str, labels_dir: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("📚 数据集版本控制中心")
        self.resize(800, 500)
        
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        
        # Determine datasets_dir and versions_dir based on current image dir
        # If images_dir is <dataset_root>/images, then datasets_dir is <dataset_root>.
        self.datasets_dir = str(Path(self.images_dir).parent)
        self.versions_dir = os.path.join(self.datasets_dir, "versions")
        
        self.manager = DatasetVersionManager(
            datasets_dir=self.datasets_dir,
            versions_dir=self.versions_dir
        )
        
        self.init_ui()
        self.load_versions()

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        
        # Header
        header = QLabel(f"当前管理的数据集: {self.datasets_dir}")
        header.setStyleSheet("color: #E5E7EB; font-weight: bold;")
        main_layout.addWidget(header)
        
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Left Panel - Version List
        left_panel = QVBoxLayout()
        self.list_versions = QListWidget()
        self.list_versions.currentRowChanged.connect(self.on_version_selected)
        left_panel.addWidget(QLabel("历史版本快照:"))
        left_panel.addWidget(self.list_versions)
        
        btn_layout = QHBoxLayout()
        btn_create = QPushButton("➕ 创建新快照")
        btn_create.setObjectName("BtnPrimary")
        btn_create.clicked.connect(self.on_create_snapshot)
        btn_layout.addWidget(btn_create)
        
        left_panel.addLayout(btn_layout)
        
        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        splitter.addWidget(left_widget)
        
        # Right Panel - Version Detail & Actions
        right_panel = QVBoxLayout()
        self.text_detail = QTextEdit()
        self.text_detail.setReadOnly(True)
        self.text_detail.setStyleSheet("background: #0D1117; color: #A5B4FC;")
        right_panel.addWidget(QLabel("版本详情:"))
        right_panel.addWidget(self.text_detail)
        
        action_layout = QHBoxLayout()
        btn_compare = QPushButton("🔍 与上一版本比较")
        btn_compare.clicked.connect(self.on_compare)
        btn_rollback = QPushButton("↩️ 回滚至此版本")
        btn_rollback.setObjectName("BtnDanger")
        btn_rollback.clicked.connect(self.on_rollback)
        
        action_layout.addWidget(btn_compare)
        action_layout.addWidget(btn_rollback)
        right_panel.addLayout(action_layout)
        
        right_widget = QWidget()
        right_widget.setLayout(right_panel)
        splitter.addWidget(right_widget)
        
        splitter.setSizes([300, 500])
        main_layout.addWidget(splitter)

    def load_versions(self):
        self.list_versions.clear()
        versions = self.manager.list_versions()
        for v in versions:
            item = QListWidgetItem(f"[{v.created_at[:10]}] {v.name}")
            item.setData(Qt.ItemDataRole.UserRole, v.version_id)
            self.list_versions.addItem(item)
            
        if self.list_versions.count() > 0:
            self.list_versions.setCurrentRow(0)
        else:
            self.text_detail.setText("暂无历史版本。")

    def on_version_selected(self, row: int):
        if row < 0:
            return
        item = self.list_versions.item(row)
        vid = item.data(Qt.ItemDataRole.UserRole)
        v = self.manager.versions.get(vid)
        if not v:
            return
            
        detail = f"版本 ID: {v.version_id}\n"
        detail += f"名称: {v.name}\n"
        detail += f"时间: {v.created_at}\n"
        detail += f"描述: {v.description}\n\n"
        detail += f"图像数量: {v.images_count}\n"
        detail += f"标签数量: {v.labels_count}\n"
        detail += f"类别: {', '.join(v.classes) if v.classes else '无'}\n"
        
        self.text_detail.setText(detail)

    def on_create_snapshot(self):
        name, ok = QInputDialog.getText(self, "创建快照", "请输入快照名称:")
        if ok and name.strip():
            desc, ok2 = QInputDialog.getText(self, "创建快照", "请输入描述 (可选):")
            classes_file = os.path.join(self.datasets_dir, "classes.txt")
            if not os.path.exists(classes_file):
                classes_file = None
                
            try:
                self.manager.create_version(
                    name=name.strip(),
                    description=desc if ok2 else "",
                    images_dir=self.images_dir,
                    labels_dir=self.labels_dir,
                    classes_file=classes_file
                )
                QMessageBox.information(self, "成功", "快照创建成功！")
                self.load_versions()
            except Exception as e:
                QMessageBox.critical(self, "错误", f"快照创建失败:\n{e}")

    def on_compare(self):
        row = self.list_versions.currentRow()
        if row < 0 or self.list_versions.count() < 2:
            QMessageBox.information(self, "提示", "找不着可以比较的两个版本。")
            return
            
        if row + 1 >= self.list_versions.count():
            QMessageBox.information(self, "提示", "这是最初的版本，没有更早的版本可供比较。")
            return
            
        v1_id = self.list_versions.item(row + 1).data(Qt.ItemDataRole.UserRole)
        v2_id = self.list_versions.item(row).data(Qt.ItemDataRole.UserRole)
        
        diff = self.manager.compare_versions(v1_id, v2_id)
        if 'error' in diff:
            QMessageBox.warning(self, "错误", diff['error'])
            return
            
        d = diff['differences']
        msg = f"与前一版本相比的变更:\n\n"
        msg += f"图像增减: {d['images_diff']}\n"
        msg += f"标签增减: {d['labels_diff']}\n"
        msg += f"新增类别: {', '.join(d['classes_added'])}\n"
        msg += f"移除类别: {', '.join(d['classes_removed'])}\n"
        msg += f"训练集增减: {d['train_diff']}\n"
        
        QMessageBox.information(self, "版本比较", msg)

    def on_rollback(self):
        row = self.list_versions.currentRow()
        if row < 0:
            return
            
        item = self.list_versions.item(row)
        vid = item.data(Qt.ItemDataRole.UserRole)
        
        ans = QMessageBox.question(
            self, "确认回滚", "警告：回滚将覆盖当前工作目录中的图像和标签（已启用系统备份）。是否确定回滚？"
        )
        if ans == QMessageBox.StandardButton.Yes:
            success = self.manager.rollback_to_version(
                vid, 
                target_images_dir=self.images_dir,
                target_labels_dir=self.labels_dir
            )
            if success:
                QMessageBox.information(self, "成功", "回滚成功！标注画布需要刷新。")
                self.accept()
            else:
                QMessageBox.critical(self, "失败", "回滚失败，请检查日志。")
