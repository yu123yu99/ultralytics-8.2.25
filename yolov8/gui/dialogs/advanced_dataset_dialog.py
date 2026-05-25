#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级数据集分析工具集 GUI 对话框
包含语义嵌入可视化、去重、主动学习采样、热图分析及高级任务验证。
"""

import os
import tempfile
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtWidgets import (
    QDialog, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget,
    QPushButton, QLabel, QLineEdit, QFileDialog, QTextEdit,
    QSpinBox, QDoubleSpinBox, QComboBox, QCheckBox, QMessageBox,
    QScrollArea, QSplitter, QListWidget, QListWidgetItem, QProgressBar,
    QGroupBox
)

import numpy as np


# ─── Worker Threads ──────────────────────────────────────────────────────────

class _EmbedThread(QThread):
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(self, images_dir: str, method: str, parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.method = method

    def run(self):
        try:
            from yolov8.data.embedding_visualizer import EmbeddingVisualizer
            viz = EmbeddingVisualizer(self.images_dir)
            result = viz.run(method=self.method)
            self.result_ready.emit(result)
        except Exception as e:
            self.error_occurred.emit(str(e))


class _DedupThread(QThread):
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(self, images_dir: str, phash_thr: int, cosine_thr: float, parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.phash_thr = phash_thr
        self.cosine_thr = cosine_thr

    def run(self):
        try:
            from yolov8.data.deduplicator import Deduplicator
            dup = Deduplicator(self.images_dir)
            result = dup.find_duplicates(self.phash_thr, self.cosine_thr)
            self.result_ready.emit(result)
        except Exception as e:
            self.error_occurred.emit(str(e))


class _ActiveThread(QThread):
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(self, images_dir: str, strategy: str, budget: int,
                 labeled_dir: Optional[str] = None, parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.strategy = strategy
        self.budget = budget
        self.labeled_dir = labeled_dir

    def run(self):
        try:
            from yolov8.data.active_sampler import ActiveSampler
            sampler = ActiveSampler(self.images_dir)
            if self.strategy == "uncertainty":
                result = sampler.uncertainty_sampling(budget=self.budget)
            else:
                result = sampler.diversity_sampling(
                    labeled_images_dir=self.labeled_dir,
                    budget=self.budget
                )
            self.result_ready.emit(result)
        except Exception as e:
            self.error_occurred.emit(str(e))


class _HeatmapThread(QThread):
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(self, labels_dir: str, canvas_size: int, sigma: int, parent=None):
        super().__init__(parent)
        self.labels_dir = labels_dir
        self.canvas_size = canvas_size
        self.sigma = sigma

    def run(self):
        try:
            from yolov8.data.annotation_heatmap import AnnotationHeatmap
            hm = AnnotationHeatmap(self.labels_dir)
            result = hm.compute_heatmap(canvas_size=self.canvas_size, sigma=self.sigma)
            # 将 BGR ndarray 转为 PNG bytes 便于 Qt 加载
            import cv2
            _, buf = cv2.imencode(".png", result["heatmap_bgr"])
            result["heatmap_png"] = bytes(buf)
            result.pop("heatmap_bgr")
            self.result_ready.emit(result)
        except Exception as e:
            self.error_occurred.emit(str(e))


class _AdvValidThread(QThread):
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(self, labels_dir: str, task: str, num_kpts: int, auto_fix: bool, parent=None):
        super().__init__(parent)
        self.labels_dir = labels_dir
        self.task = task
        self.num_kpts = num_kpts
        self.auto_fix = auto_fix

    def run(self):
        try:
            if self.task == "segment":
                from yolov8.data.validators.segment_validator import SegmentValidator
                result = SegmentValidator(self.labels_dir).validate(auto_fix=self.auto_fix)
            else:
                from yolov8.data.validators.keypoint_validator import KeypointValidator
                result = KeypointValidator(self.labels_dir, num_keypoints=self.num_kpts).validate(auto_fix=self.auto_fix)
            self.result_ready.emit(result)
        except Exception as e:
            self.error_occurred.emit(str(e))


# ─── Tab Builders ─────────────────────────────────────────────────────────────

def _lbl(text: str) -> QLabel:
    l = QLabel(text)
    l.setObjectName("SecondaryText")
    return l


def _dir_row(parent: QWidget, layout: "QVBoxLayout", label: str, attr_name: str) -> QLabel:
    """Helper: add a directory-selection row to a layout."""
    row = QHBoxLayout()
    row.addWidget(_lbl(label))
    lbl = QLabel("— 未选择 —")
    lbl.setObjectName("MutedText")
    row.addWidget(lbl, 1)
    btn = QPushButton("浏览")
    btn.setObjectName("BtnSecondary")
    btn.setFixedWidth(56)
    def pick():
        d = QFileDialog.getExistingDirectory(parent, f"选择{label}")
        if d:
            setattr(parent, attr_name, d)
            lbl.setText(Path(d).name)
    btn.clicked.connect(pick)
    row.addWidget(btn)
    layout.addLayout(row)
    return lbl


def build_embed_tab(parent: "AdvancedDatasetDialog") -> QWidget:
    """Tab: 语义嵌入可视化"""
    w = QWidget()
    layout = QVBoxLayout(w)
    layout.setSpacing(8)

    _dir_row(parent, layout, "图像目录:", "_embed_images_dir")

    row_m = QHBoxLayout()
    row_m.addWidget(_lbl("方法:"))
    combo = QComboBox()
    combo.addItems(["umap", "tsne", "pca"])
    combo.setFixedWidth(100)
    parent._embed_method_combo = combo
    row_m.addWidget(combo)
    row_m.addStretch()
    layout.addLayout(row_m)

    btn = QPushButton("🔍 开始分析")
    btn.setObjectName("BtnPrimary")
    btn.setFixedWidth(120)
    parent._embed_run_btn = btn
    layout.addWidget(btn)

    text = QTextEdit()
    text.setReadOnly(True)
    text.setObjectName("CodeDisplay")
    parent._embed_log = text
    layout.addWidget(text, 1)

    def run():
        d = getattr(parent, "_embed_images_dir", "")
        if not d:
            QMessageBox.warning(parent, "提示", "请先选择图像目录")
            return
        btn.setEnabled(False)
        btn.setText("分析中…")
        text.clear()
        text.append("正在提取嵌入向量，请稍候…")
        method = combo.currentText()
        parent._embed_thread = _EmbedThread(d, method)
        parent._embed_thread.result_ready.connect(lambda r: _on_embed_done(parent, r))
        parent._embed_thread.error_occurred.connect(lambda e: (
            text.append(f"❌ 错误: {e}"),
            btn.setEnabled(True), btn.setText("🔍 开始分析")
        ))
        parent._embed_thread.finished.connect(lambda: (
            btn.setEnabled(True), btn.setText("🔍 开始分析")
        ))
        parent._embed_thread.start()

    btn.clicked.connect(run)
    return w


def _on_embed_done(parent: "AdvancedDatasetDialog", result: dict):
    n = len(result.get("image_paths", []))
    outliers = sum(result.get("outlier_mask", []))
    parent._embed_log.append(f"✅ 分析完成：共 {n} 张图片")
    parent._embed_log.append(f"🔴 离群点（疑似脏数据/异常样本）：{outliers} 张")
    parent._embed_log.append("")
    mask = result.get("outlier_mask", [])
    paths = result.get("image_paths", [])
    outlier_paths = [paths[i] for i, m in enumerate(mask) if m]
    if outlier_paths:
        parent._embed_log.append("疑似离群点文件:")
        for p in outlier_paths[:30]:
            parent._embed_log.append(f"  · {Path(p).name}")
        if len(outlier_paths) > 30:
            parent._embed_log.append(f"  … 还有 {len(outlier_paths) - 30} 个")


def build_dedup_tab(parent: "AdvancedDatasetDialog") -> QWidget:
    """Tab: 语义去重"""
    w = QWidget()
    layout = QVBoxLayout(w)
    layout.setSpacing(8)

    _dir_row(parent, layout, "图像目录:", "_dedup_images_dir")
    _dir_row(parent, layout, "标签目录 (可选):", "_dedup_labels_dir")

    row_p = QHBoxLayout()
    row_p.addWidget(_lbl("pHash 阈值 (0-64):"))
    spn_phash = QSpinBox()
    spn_phash.setRange(1, 32)
    spn_phash.setValue(8)
    spn_phash.setFixedWidth(70)
    parent._dedup_phash_spn = spn_phash
    row_p.addWidget(spn_phash)
    row_p.addSpacing(16)
    row_p.addWidget(_lbl("余弦阈值:"))
    spn_cosine = QDoubleSpinBox()
    spn_cosine.setRange(0.5, 1.0)
    spn_cosine.setValue(0.95)
    spn_cosine.setSingleStep(0.01)
    spn_cosine.setDecimals(2)
    spn_cosine.setFixedWidth(70)
    parent._dedup_cosine_spn = spn_cosine
    row_p.addWidget(spn_cosine)
    row_p.addStretch()
    layout.addLayout(row_p)

    row_b = QHBoxLayout()
    btn_find = QPushButton("🔎 查找重复")
    btn_find.setObjectName("BtnPrimary")
    btn_find.setFixedWidth(120)
    parent._dedup_find_btn = btn_find
    parent._dedup_result = {}
    row_b.addWidget(btn_find)

    chk_dry = QCheckBox("仅模拟（勾掉则真正删除）")
    chk_dry.setChecked(True)
    parent._dedup_dry_chk = chk_dry
    row_b.addWidget(chk_dry)

    btn_del = QPushButton("🗑️ 删除重复项")
    btn_del.setObjectName("BtnDanger")
    btn_del.setFixedWidth(120)
    btn_del.setEnabled(False)
    parent._dedup_del_btn = btn_del
    row_b.addWidget(btn_del)
    row_b.addStretch()
    layout.addLayout(row_b)

    text = QTextEdit()
    text.setReadOnly(True)
    text.setObjectName("CodeDisplay")
    parent._dedup_log = text
    layout.addWidget(text, 1)

    def run_find():
        d = getattr(parent, "_dedup_images_dir", "")
        if not d:
            QMessageBox.warning(parent, "提示", "请先选择图像目录")
            return
        btn_find.setEnabled(False)
        btn_del.setEnabled(False)
        text.clear()
        text.append("开始检测重复图片…")
        parent._dedup_thread = _DedupThread(d, spn_phash.value(), spn_cosine.value())
        def on_done(r):
            parent._dedup_result = r
            n = r.get("total_duplicates", 0)
            groups = r.get("duplicate_groups", [])
            text.append(f"✅ 检测完成：发现 {len(groups)} 组重复，共 {n} 张可删除")
            for i, g in enumerate(groups[:10]):
                text.append(f"  组 {i+1}: {', '.join(Path(p).name for p in g)}")
            if len(groups) > 10:
                text.append(f"  … 还有 {len(groups) - 10} 组")
            btn_del.setEnabled(n > 0)
        parent._dedup_thread.result_ready.connect(on_done)
        parent._dedup_thread.error_occurred.connect(lambda e: text.append(f"❌ {e}"))
        parent._dedup_thread.finished.connect(lambda: btn_find.setEnabled(True))
        parent._dedup_thread.start()

    def run_del():
        r = parent._dedup_result
        suggestions = r.get("suggested_remove", [])
        dry = chk_dry.isChecked()
        labels_dir = getattr(parent, "_dedup_labels_dir", None)
        if not dry:
            ans = QMessageBox.question(parent, "确认删除", f"将永久删除 {len(suggestions)} 张图片，是否继续？")
            if ans != QMessageBox.StandardButton.Yes:
                return
        from yolov8.data.deduplicator import Deduplicator
        dup = Deduplicator(getattr(parent, "_dedup_images_dir", ""))
        count = dup.remove_duplicates(suggestions, labels_dir=labels_dir, dry_run=dry)
        mode_str = "[模拟]" if dry else "[真实]"
        text.append(f"  {mode_str} 共处理 {count} 张文件")

    btn_find.clicked.connect(run_find)
    btn_del.clicked.connect(run_del)
    return w


def build_active_tab(parent: "AdvancedDatasetDialog") -> QWidget:
    """Tab: 主动学习采样"""
    w = QWidget()
    layout = QVBoxLayout(w)
    layout.setSpacing(8)

    _dir_row(parent, layout, "候选图像目录:", "_active_candidate_dir")
    _dir_row(parent, layout, "已标注目录 (多样性采样用):", "_active_labeled_dir")

    row_s = QHBoxLayout()
    row_s.addWidget(_lbl("策略:"))
    combo = QComboBox()
    combo.addItems(["uncertainty", "diversity"])
    combo.setFixedWidth(130)
    parent._active_strat_combo = combo
    row_s.addWidget(combo)
    row_s.addSpacing(16)
    row_s.addWidget(_lbl("采样数量:"))
    spn = QSpinBox()
    spn.setRange(1, 2000)
    spn.setValue(50)
    spn.setFixedWidth(80)
    parent._active_budget_spn = spn
    row_s.addWidget(spn)
    row_s.addStretch()
    layout.addLayout(row_s)

    btn = QPushButton("🎯 开始采样")
    btn.setObjectName("BtnPrimary")
    btn.setFixedWidth(120)
    parent._active_run_btn = btn
    layout.addWidget(btn)

    text = QTextEdit()
    text.setReadOnly(True)
    text.setObjectName("CodeDisplay")
    parent._active_log = text
    layout.addWidget(text, 1)

    def run():
        d = getattr(parent, "_active_candidate_dir", "")
        if not d:
            QMessageBox.warning(parent, "提示", "请先选择候选图像目录")
            return
        btn.setEnabled(False)
        btn.setText("采样中…")
        text.clear()
        text.append(f"采样策略: {combo.currentText()}，预算: {spn.value()} 张")
        labeled = getattr(parent, "_active_labeled_dir", None)
        parent._active_thread = _ActiveThread(
            d, combo.currentText(), spn.value(), labeled
        )
        def on_done(r):
            paths = r.get("sampled_paths", [])
            strat = r.get("strategy", "?")
            text.append(f"✅ 采样完成，共选出 {len(paths)} 张图片（策略: {strat}）")
            text.append("推荐优先标注以下图片:")
            for p in paths[:50]:
                text.append(f"  · {Path(p).name}")
            if len(paths) > 50:
                text.append(f"  … 还有 {len(paths) - 50} 张")
        parent._active_thread.result_ready.connect(on_done)
        parent._active_thread.error_occurred.connect(lambda e: text.append(f"❌ {e}"))
        parent._active_thread.finished.connect(lambda: (
            btn.setEnabled(True), btn.setText("🎯 开始采样")
        ))
        parent._active_thread.start()

    btn.clicked.connect(run)
    return w


def build_heatmap_tab(parent: "AdvancedDatasetDialog") -> QWidget:
    """Tab: 标注热图分析"""
    w = QWidget()
    layout = QVBoxLayout(w)
    layout.setSpacing(8)

    _dir_row(parent, layout, "标签目录:", "_heatmap_labels_dir")

    row_p = QHBoxLayout()
    row_p.addWidget(_lbl("热图分辨率:"))
    spn_size = QSpinBox()
    spn_size.setRange(128, 1024)
    spn_size.setValue(512)
    spn_size.setSingleStep(128)
    spn_size.setFixedWidth(80)
    parent._heatmap_size_spn = spn_size
    row_p.addWidget(spn_size)
    row_p.addSpacing(16)
    row_p.addWidget(_lbl("平滑 σ:"))
    spn_sigma = QSpinBox()
    spn_sigma.setRange(1, 80)
    spn_sigma.setValue(15)
    spn_sigma.setFixedWidth(70)
    parent._heatmap_sigma_spn = spn_sigma
    row_p.addWidget(spn_sigma)
    row_p.addStretch()
    layout.addLayout(row_p)

    btn = QPushButton("🌡️ 生成热图")
    btn.setObjectName("BtnPrimary")
    btn.setFixedWidth(120)
    parent._heatmap_run_btn = btn
    layout.addWidget(btn)

    splitter = QSplitter(Qt.Orientation.Horizontal)

    hm_lbl = QLabel("（热图将在此展示）")
    hm_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    hm_lbl.setObjectName("HeatmapDisplay")
    hm_lbl.setMinimumSize(400, 400)
    parent._heatmap_display = hm_lbl
    splitter.addWidget(hm_lbl)

    report_text = QTextEdit()
    report_text.setReadOnly(True)
    report_text.setObjectName("CodeDisplay")
    parent._heatmap_report = report_text
    splitter.addWidget(report_text)
    layout.addWidget(splitter, 1)

    def run():
        d = getattr(parent, "_heatmap_labels_dir", "")
        if not d:
            QMessageBox.warning(parent, "提示", "请先选择标签目录")
            return
        btn.setEnabled(False)
        btn.setText("生成中…")
        report_text.clear()
        report_text.append("正在计算标注分布热图…")
        parent._heatmap_thread = _HeatmapThread(
            d, spn_size.value(), spn_sigma.value()
        )
        def on_done(r):
            png_bytes = r.get("heatmap_png", b"")
            img = QImage.fromData(png_bytes)
            if not img.isNull():
                pixmap = QPixmap.fromImage(img)
                hm_lbl.setPixmap(pixmap.scaled(
                    hm_lbl.size(), Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                ))
            # Report
            report_text.clear()
            report_text.append(f"总标注框数: {r.get('total_annotations', 0)}")
            cb = r.get("center_bias", 0)
            eb = r.get("edge_bias", 0)
            hb = r.get("horizontal_bias", 0)
            vb = r.get("vertical_bias", 0)
            report_text.append(f"中心密度: {cb:.1%} {'⚠️ 存在中心偏见' if cb > 0.7 else '✅ 正常'}")
            report_text.append(f"边缘密度: {eb:.1%} {'⚠️ 存在边缘偏见' if eb > 0.3 else '✅ 正常'}")
            report_text.append(f"水平偏差: {hb:+.1%} {'⚠️ 偏差较大' if abs(hb) > 0.15 else '✅ 正常'}")
            report_text.append(f"垂直偏差: {vb:+.1%} {'⚠️ 偏差较大' if abs(vb) > 0.15 else '✅ 正常'}")
        parent._heatmap_thread.result_ready.connect(on_done)
        parent._heatmap_thread.error_occurred.connect(lambda e: report_text.append(f"❌ {e}"))
        parent._heatmap_thread.finished.connect(lambda: (
            btn.setEnabled(True), btn.setText("🌡️ 生成热图")
        ))
        parent._heatmap_thread.start()

    btn.clicked.connect(run)
    return w


def build_adv_validate_tab(parent: "AdvancedDatasetDialog") -> QWidget:
    """Tab: 高级任务校验（Segment / Keypoint）"""
    w = QWidget()
    layout = QVBoxLayout(w)
    layout.setSpacing(8)

    _dir_row(parent, layout, "标签目录:", "_advval_labels_dir")

    row_t = QHBoxLayout()
    row_t.addWidget(_lbl("任务类型:"))
    task_combo = QComboBox()
    task_combo.addItems(["segment", "keypoint"])
    task_combo.setFixedWidth(120)
    parent._advval_task_combo = task_combo
    row_t.addWidget(task_combo)
    row_t.addSpacing(16)
    row_t.addWidget(_lbl("关键点数量 (Pose):"))
    kpt_spn = QSpinBox()
    kpt_spn.setRange(1, 100)
    kpt_spn.setValue(17)
    kpt_spn.setFixedWidth(70)
    parent._advval_kpt_spn = kpt_spn
    row_t.addWidget(kpt_spn)
    row_t.addStretch()
    layout.addLayout(row_t)

    row_b = QHBoxLayout()
    chk_fix = QCheckBox("自动修复错误")
    chk_fix.setChecked(False)
    parent._advval_fix_chk = chk_fix
    row_b.addWidget(chk_fix)
    btn = QPushButton("✅ 开始校验")
    btn.setObjectName("BtnPrimary")
    btn.setFixedWidth(120)
    parent._advval_run_btn = btn
    row_b.addWidget(btn)
    row_b.addStretch()
    layout.addLayout(row_b)

    text = QTextEdit()
    text.setReadOnly(True)
    text.setObjectName("CodeDisplay")
    parent._advval_log = text
    layout.addWidget(text, 1)

    def run():
        d = getattr(parent, "_advval_labels_dir", "")
        if not d:
            QMessageBox.warning(parent, "提示", "请先选择标签目录")
            return
        btn.setEnabled(False)
        btn.setText("校验中…")
        text.clear()
        text.append(f"校验任务: {task_combo.currentText()}")
        parent._advval_thread = _AdvValidThread(
            d, task_combo.currentText(), kpt_spn.value(), chk_fix.isChecked()
        )
        def on_done(r):
            errors = r.get("errors", [])
            warnings = r.get("warnings", [])
            fixed = r.get("fixed", [])
            valid = r.get("is_valid", False)
            text.append(f"{'✅ 通过' if valid else '❌ 存在错误'} | 错误: {len(errors)}  警告: {len(warnings)}  已修复: {len(fixed)}")
            if errors:
                text.append("─── 错误列表 ───")
                for e in errors[:20]:
                    text.append(f"  · {e}")
                if len(errors) > 20:
                    text.append(f"  … 还有 {len(errors)-20} 个")
            if warnings:
                text.append("─── 警告列表 ───")
                for w2 in warnings[:20]:
                    text.append(f"  ⚠ {w2}")
        parent._advval_thread.result_ready.connect(on_done)
        parent._advval_thread.error_occurred.connect(lambda e: text.append(f"❌ {e}"))
        parent._advval_thread.finished.connect(lambda: (
            btn.setEnabled(True), btn.setText("✅ 开始校验")
        ))
        parent._advval_thread.start()

    btn.clicked.connect(run)
    return w


# ─── Main Dialog ──────────────────────────────────────────────────────────────

class AdvancedDatasetDialog(QDialog):
    """高级数据集分析工具集。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("🔬 高级数据集分析工具")
        self.resize(900, 620)
        root = QVBoxLayout(self)
        tabs = QTabWidget()
        tabs.addTab(build_embed_tab(self),        "🌐 语义嵌入可视化")
        tabs.addTab(build_dedup_tab(self),         "🧹 语义去重")
        tabs.addTab(build_active_tab(self),        "🎯 主动学习采样")
        tabs.addTab(build_heatmap_tab(self),       "🌡️ 标注热图")
        tabs.addTab(build_adv_validate_tab(self),  "🔬 高级任务校验")
        root.addWidget(tabs)
