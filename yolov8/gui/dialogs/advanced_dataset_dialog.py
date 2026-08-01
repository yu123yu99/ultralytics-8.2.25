#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级数据集分析工具集 GUI 对话框
包含语义嵌入可视化、去重、主动学习采样、热图分析及高级任务验证。
"""

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QCloseEvent, QPixmap, QImage
from PySide6.QtWidgets import (
    QDialog,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QTabWidget,
    QPushButton,
    QLabel,
    QFileDialog,
    QTextEdit,
    QSpinBox,
    QDoubleSpinBox,
    QComboBox,
    QCheckBox,
    QMessageBox,
    QSplitter,
)

from yolov8.data.annotation_heatmap_config import AnnotationHeatmapSettings
from yolov8.data.embedding_visualizer_config import EmbeddingVisualizerSettings
from yolov8.utils.ai.active_learning_config import ActiveLearningSettings
from yolov8.gui.widgets.background_thread_lifecycle import (
    shutdown_thread_attributes,
    thread_is_running,
)
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.ui_components import warning_button


_THREAD_ATTRS = (
    "_embed_thread",
    "_dedup_thread",
    "_active_thread",
    "_heatmap_thread",
    "_advval_thread",
)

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
            if self.isInterruptionRequested():
                return
            from yolov8.data.embedding_visualizer import EmbeddingVisualizer

            viz = EmbeddingVisualizer(self.images_dir)
            result = viz.run(
                method=self.method,
                should_cancel=self.isInterruptionRequested,
            )
            if not self.isInterruptionRequested():
                self.result_ready.emit(result)
        except Exception as e:
            if not self.isInterruptionRequested():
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
            if self.isInterruptionRequested():
                return
            from yolov8.data.deduplicator import Deduplicator

            dup = Deduplicator(self.images_dir)
            result = dup.find_duplicates(self.phash_thr, self.cosine_thr)
            if not self.isInterruptionRequested():
                self.result_ready.emit(result)
        except Exception as e:
            if not self.isInterruptionRequested():
                self.error_occurred.emit(str(e))


class _ActiveThread(QThread):
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(
        self,
        images_dir: str,
        strategy: str,
        budget: int,
        labeled_dir: Optional[str] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.images_dir = images_dir
        self.strategy = strategy
        self.budget = budget
        self.labeled_dir = labeled_dir

    def run(self):
        sampler = None
        try:
            if self.isInterruptionRequested():
                return
            from yolov8.data.active_sampler import ActiveSampler

            sampler = ActiveSampler(self.images_dir)
            if self.strategy == "uncertainty":
                result = sampler.uncertainty_sampling(
                    budget=self.budget,
                    should_cancel=self.isInterruptionRequested,
                )
            elif self.strategy == "diversity":
                result = sampler.diversity_sampling(
                    labeled_images_dir=self.labeled_dir,
                    budget=self.budget,
                    should_cancel=self.isInterruptionRequested,
                )
            elif self.strategy == "hybrid":
                result = sampler.hybrid_sampling(
                    labeled_images_dir=self.labeled_dir,
                    budget=self.budget,
                    should_cancel=self.isInterruptionRequested,
                )
            else:
                raise ValueError(f"不支持的主动学习策略: {self.strategy}")
            if not self.isInterruptionRequested():
                self.result_ready.emit(result)
        except Exception as e:
            if not self.isInterruptionRequested():
                self.error_occurred.emit(str(e))
        finally:
            close = getattr(sampler, "close", None)
            if callable(close):
                close()


class _HeatmapThread(QThread):
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(
        self,
        labels_dir: str,
        canvas_size: int,
        sigma: float,
        parent=None,
    ):
        super().__init__(parent)
        self.labels_dir = labels_dir
        self.canvas_size = canvas_size
        self.sigma = sigma

    def run(self):
        try:
            if self.isInterruptionRequested():
                return
            from yolov8.data.annotation_heatmap import AnnotationHeatmap

            hm = AnnotationHeatmap(self.labels_dir)
            result = hm.compute_heatmap(canvas_size=self.canvas_size, sigma=self.sigma)
            # 将 BGR ndarray 转为 PNG bytes 便于 Qt 加载
            import cv2

            encoded, buf = cv2.imencode(".png", result["heatmap_bgr"])
            if not encoded or buf is None:
                raise RuntimeError("热力图 PNG 编码失败")
            result["heatmap_png"] = bytes(buf)
            result.pop("heatmap_bgr")
            if not self.isInterruptionRequested():
                self.result_ready.emit(result)
        except Exception as e:
            if not self.isInterruptionRequested():
                self.error_occurred.emit(str(e))


class _AdvValidThread(QThread):
    result_ready = Signal(dict)
    error_occurred = Signal(str)

    def __init__(
        self, labels_dir: str, task: str, num_kpts: int, auto_fix: bool, parent=None
    ):
        super().__init__(parent)
        self.labels_dir = labels_dir
        self.task = task
        self.num_kpts = num_kpts
        self.auto_fix = auto_fix

    def run(self):
        try:
            if self.isInterruptionRequested():
                return
            if self.task == "segment":
                from yolov8.data.validators.segment_validator import SegmentValidator

                result = SegmentValidator(self.labels_dir).validate(
                    auto_fix=self.auto_fix
                )
            else:
                from yolov8.data.validators.keypoint_validator import KeypointValidator

                result = KeypointValidator(
                    self.labels_dir, num_keypoints=self.num_kpts
                ).validate(auto_fix=self.auto_fix)
            if not self.isInterruptionRequested():
                self.result_ready.emit(result)
        except Exception as e:
            if not self.isInterruptionRequested():
                self.error_occurred.emit(str(e))


# ─── Tab Builders ─────────────────────────────────────────────────────────────


def _lbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("SecondaryText")
    return label


def format_active_sampling_result(
    result: dict,
    candidate_dir: str,
    *,
    max_paths: int,
) -> list[str]:
    paths = list(result.get("sampled_paths", []))
    strategy = result.get("strategy", "?")
    status = result.get("status", "ok")
    if status == "failed":
        lines = [f"采样失败（策略: {strategy}）"]
        for failure in result.get("failures", []):
            if isinstance(failure, dict):
                lines.append(
                    f"  {failure.get('stage', 'sampling')}: "
                    f"{failure.get('error', '未知错误')}"
                )
            else:
                lines.append(f"  {failure}")
        return lines

    evaluated = int(result.get("evaluated_count", len(paths)))
    failed = int(result.get("failed_count", 0))
    coverage = float(result.get("coverage", 1.0 if paths else 0.0))
    state_text = "部分完成" if status == "partial" else "完成"
    lines = [
        f"采样{state_text}，选出 {len(paths)} 张图片（策略: {strategy}）",
        f"评估 {evaluated} 张，失败 {failed} 张，覆盖率 {coverage:.1%}",
        "推荐优先标注以下图片:",
    ]
    evidence_by_path = {
        item.get("path"): item
        for item in result.get("evidence", [])
        if isinstance(item, dict)
    }
    scores = result.get("scores", result.get("diversity_scores", []))
    for index, path in enumerate(paths[:max_paths]):
        try:
            display_path = str(Path(path).relative_to(Path(candidate_dir)))
        except ValueError:
            display_path = str(Path(path))
        evidence = evidence_by_path.get(path, {})
        score = evidence.get("selection_score")
        if score is None and index < len(scores):
            score = scores[index]
        suffix = f"  分数 {float(score):.4f}" if score is not None else ""
        lines.append(f"  {display_path}{suffix}")
    if len(paths) > max_paths:
        lines.append(f"  还有 {len(paths) - max_paths} 张")
    return lines


def _dir_row(
    parent: QWidget, layout: "QVBoxLayout", label: str, attr_name: str
) -> QLabel:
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
    settings = EmbeddingVisualizerSettings.from_config()

    _dir_row(parent, layout, "图像目录:", "_embed_images_dir")

    row_m = QHBoxLayout()
    row_m.addWidget(_lbl("方法:"))
    combo = QComboBox()
    methods = [
        method
        for method in ("umap", "tsne", "pca")
        if method in settings.SUPPORTED_REDUCTION_METHODS
    ]
    combo.addItems(methods)
    combo.setCurrentText(settings.reduction_method)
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
        if parent._is_thread_running("_embed_thread"):
            return
        btn.setEnabled(False)
        btn.setText("分析中…")
        text.clear()
        text.append("正在提取嵌入向量，请稍候…")
        method = combo.currentText()
        thread = _EmbedThread(d, method, parent=parent)
        parent._bind_worker("_embed_thread", thread)
        thread.result_ready.connect(lambda r: _on_embed_done(parent, r))
        thread.error_occurred.connect(
            lambda e: (
                text.append(f"❌ 错误: {e}"),
                btn.setEnabled(True),
                btn.setText("🔍 开始分析"),
            )
        )
        thread.finished.connect(
            lambda: (btn.setEnabled(True), btn.setText("🔍 开始分析"))
        )
        thread.start()

    btn.clicked.connect(run)
    return w


def _on_embed_done(parent: "AdvancedDatasetDialog", result: dict):
    n = len(result.get("image_paths", []))
    outliers = sum(result.get("outlier_mask", []))
    parent._embed_log.append(f"✅ 分析完成：共 {n} 张图片")
    parent._embed_log.append(f"🔴 离群点（疑似脏数据/异常样本）：{outliers} 张")
    parent._embed_log.append(
        "特征后端: "
        f"{result.get('feature_backend', 'unknown')}，"
        "降维方法: "
        f"{result.get('reduction_method', 'unknown')}"
    )
    failed_images = result.get("failed_images", 0)
    if failed_images:
        parent._embed_log.append(f"⚠️ 无法读取或处理的图片：{failed_images} 张")
    for warning in result.get("warnings", ()):
        parent._embed_log.append(f"⚠️ {warning}")
    parent._embed_log.append("")
    mask = result.get("outlier_mask", [])
    paths = result.get("image_paths", [])
    outlier_paths = [paths[i] for i, m in enumerate(mask) if m]
    max_display_paths = result.get("ui_max_display_paths", 1)
    if outlier_paths:
        parent._embed_log.append("疑似离群点文件:")
        for p in outlier_paths[:max_display_paths]:
            parent._embed_log.append(f"  · {Path(p).name}")
        if len(outlier_paths) > max_display_paths:
            parent._embed_log.append(
                f"  … 还有 {len(outlier_paths) - max_display_paths} 个"
            )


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
        if parent._is_thread_running("_dedup_thread"):
            return
        btn_find.setEnabled(False)
        btn_del.setEnabled(False)
        text.clear()
        text.append("开始检测重复图片…")
        thread = _DedupThread(
            d,
            spn_phash.value(),
            spn_cosine.value(),
            parent=parent,
        )
        parent._bind_worker("_dedup_thread", thread)

        def on_done(r):
            parent._dedup_result = r
            n = r.get("total_duplicates", 0)
            groups = r.get("duplicate_groups", [])
            text.append(f"✅ 检测完成：发现 {len(groups)} 组重复，共 {n} 张可删除")
            for i, g in enumerate(groups[:10]):
                text.append(f"  组 {i + 1}: {', '.join(Path(p).name for p in g)}")
            if len(groups) > 10:
                text.append(f"  … 还有 {len(groups) - 10} 组")
            btn_del.setEnabled(n > 0)

        thread.result_ready.connect(on_done)
        thread.error_occurred.connect(lambda e: text.append(f"❌ {e}"))
        thread.finished.connect(lambda: btn_find.setEnabled(True))
        thread.start()

    def run_del():
        r = parent._dedup_result
        suggestions = r.get("suggested_remove", [])
        dry = chk_dry.isChecked()
        labels_dir = getattr(parent, "_dedup_labels_dir", None)
        if not dry:
            ans = QMessageBox.question(
                parent, "确认删除", f"将永久删除 {len(suggestions)} 张图片，是否继续？"
            )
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
    settings = ActiveLearningSettings.from_config()
    w = QWidget()
    layout = QVBoxLayout(w)
    layout.setSpacing(8)

    _dir_row(parent, layout, "候选图像目录:", "_active_candidate_dir")
    _dir_row(parent, layout, "已标注目录 (多样性采样用):", "_active_labeled_dir")

    row_s = QHBoxLayout()
    row_s.addWidget(_lbl("策略:"))
    combo = QComboBox()
    combo.addItems(["uncertainty", "diversity", "hybrid"])
    combo.setFixedWidth(130)
    parent._active_strat_combo = combo
    row_s.addWidget(combo)
    row_s.addSpacing(16)
    row_s.addWidget(_lbl("采样数量:"))
    spn = QSpinBox()
    spn.setRange(1, settings.ui_max_budget)
    spn.setValue(min(settings.budget, settings.ui_max_budget))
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
        if parent._is_thread_running("_active_thread"):
            return
        btn.setEnabled(False)
        btn.setText("采样中…")
        text.clear()
        text.append(f"采样策略: {combo.currentText()}，预算: {spn.value()} 张")
        labeled = getattr(parent, "_active_labeled_dir", None)
        thread = _ActiveThread(
            d,
            combo.currentText(),
            spn.value(),
            labeled,
            parent=parent,
        )
        parent._bind_worker("_active_thread", thread)

        def on_done(r):
            for line in format_active_sampling_result(
                r,
                d,
                max_paths=settings.ui_max_display_paths,
            ):
                text.append(line)

        thread.result_ready.connect(on_done)
        thread.error_occurred.connect(lambda e: text.append(f"❌ {e}"))
        thread.finished.connect(
            lambda: (btn.setEnabled(True), btn.setText("🎯 开始采样"))
        )
        thread.start()

    btn.clicked.connect(run)
    return w


def build_heatmap_tab(parent: "AdvancedDatasetDialog") -> QWidget:
    """Tab: 标注热图分析"""
    w = QWidget()
    layout = QVBoxLayout(w)
    layout.setSpacing(8)
    settings = AnnotationHeatmapSettings.from_config()

    _dir_row(parent, layout, "标签目录:", "_heatmap_labels_dir")

    row_p = QHBoxLayout()
    row_p.addWidget(_lbl("热图分辨率:"))
    spn_size = QSpinBox()
    spn_size.setRange(settings.canvas_size_min, settings.canvas_size_max)
    spn_size.setValue(settings.canvas_size)
    spn_size.setSingleStep(settings.canvas_size_step)
    spn_size.setFixedWidth(80)
    parent._heatmap_size_spn = spn_size
    row_p.addWidget(spn_size)
    row_p.addSpacing(16)
    row_p.addWidget(_lbl("平滑 σ:"))
    spn_sigma = QDoubleSpinBox()
    spn_sigma.setRange(settings.sigma_min, settings.sigma_max)
    spn_sigma.setValue(settings.sigma)
    spn_sigma.setDecimals(1)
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
        if parent._is_thread_running("_heatmap_thread"):
            return
        btn.setEnabled(False)
        btn.setText("生成中…")
        report_text.clear()
        report_text.append("正在计算标注分布热图…")
        thread = _HeatmapThread(
            d,
            spn_size.value(),
            spn_sigma.value(),
            parent=parent,
        )
        parent._bind_worker("_heatmap_thread", thread)

        def on_done(r):
            png_bytes = r.get("heatmap_png", b"")
            img = QImage.fromData(png_bytes)
            if not img.isNull():
                pixmap = QPixmap.fromImage(img)
                hm_lbl.setPixmap(
                    pixmap.scaled(
                        hm_lbl.size(),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
            # Report
            report_text.clear()
            report_text.append(f"总标注框数: {r.get('total_annotations', 0)}")
            cb = r.get("center_bias", 0)
            eb = r.get("edge_bias", 0)
            hb = r.get("horizontal_bias", 0)
            vb = r.get("vertical_bias", 0)
            thresholds = r.get("thresholds", settings.thresholds())
            center_threshold = thresholds["center_bias"]
            edge_threshold = thresholds["edge_bias"]
            directional_threshold = thresholds["directional_bias"]
            report_text.append(
                f"中心密度: {cb:.1%} "
                f"{'⚠️ 存在中心偏见' if cb > center_threshold else '✅ 正常'}"
            )
            report_text.append(
                f"边缘密度: {eb:.1%} "
                f"{'⚠️ 存在边缘偏见' if eb > edge_threshold else '✅ 正常'}"
            )
            report_text.append(
                f"水平偏差: {hb:+.1%} "
                f"{'⚠️ 偏差较大' if abs(hb) > directional_threshold else '✅ 正常'}"
            )
            report_text.append(
                f"垂直偏差: {vb:+.1%} "
                f"{'⚠️ 偏差较大' if abs(vb) > directional_threshold else '✅ 正常'}"
            )
            invalid = r.get("invalid_annotations", 0)
            failed_files = r.get("failed_files", 0)
            if invalid or failed_files:
                report_text.append(
                    f"无效标注: {invalid}，读取失败文件: {failed_files}"
                )
            for warning in r.get("warnings", ()):
                report_text.append(f"警告: {warning}")
            for error in r.get("errors", ()):
                report_text.append(f"错误: {error}")

        thread.result_ready.connect(on_done)
        thread.error_occurred.connect(
            lambda e: report_text.append(f"❌ {e}")
        )
        thread.finished.connect(
            lambda: (btn.setEnabled(True), btn.setText("🌡️ 生成热图"))
        )
        thread.start()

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
        if parent._is_thread_running("_advval_thread"):
            return
        btn.setEnabled(False)
        btn.setText("校验中…")
        text.clear()
        text.append(f"校验任务: {task_combo.currentText()}")
        thread = _AdvValidThread(
            d,
            task_combo.currentText(),
            kpt_spn.value(),
            chk_fix.isChecked(),
            parent=parent,
        )
        parent._bind_worker("_advval_thread", thread)

        def on_done(r):
            errors = r.get("errors", [])
            warnings = r.get("warnings", [])
            fixed = r.get("fixed", [])
            valid = r.get("is_valid", False)
            text.append(
                f"{'✅ 通过' if valid else '❌ 存在错误'} | 错误: {len(errors)}  警告: {len(warnings)}  已修复: {len(fixed)}"
            )
            if errors:
                text.append("─── 错误列表 ───")
                for e in errors[:20]:
                    text.append(f"  · {e}")
                if len(errors) > 20:
                    text.append(f"  … 还有 {len(errors) - 20} 个")
            if warnings:
                text.append("─── 警告列表 ───")
                for w2 in warnings[:20]:
                    text.append(f"  ⚠ {w2}")

        thread.result_ready.connect(on_done)
        thread.error_occurred.connect(lambda e: text.append(f"❌ {e}"))
        thread.finished.connect(
            lambda: (btn.setEnabled(True), btn.setText("✅ 开始校验"))
        )
        thread.start()

    btn.clicked.connect(run)
    return w


# ─── Main Dialog ──────────────────────────────────────────────────────────────


class AdvancedDatasetDialog(QDialog):
    """高级数据集分析工具集。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        for attr_name in _THREAD_ATTRS:
            setattr(self, attr_name, None)
        self.setWindowTitle("🔬 高级数据集分析工具")
        self.resize(900, 620)
        root = QVBoxLayout(self)
        tabs = QTabWidget()
        tabs.addTab(build_embed_tab(self), "🌐 语义嵌入可视化")
        tabs.addTab(build_dedup_tab(self), "🧹 语义去重")
        tabs.addTab(build_active_tab(self), "🎯 主动学习采样")
        tabs.addTab(build_heatmap_tab(self), "🌡️ 标注热图")
        tabs.addTab(build_adv_validate_tab(self), "🔬 高级任务校验")
        root.addWidget(tabs)

        lifecycle_row = QHBoxLayout()
        self._lifecycle_status = QLabel("")
        self._lifecycle_status.setObjectName("MutedText")
        lifecycle_row.addWidget(self._lifecycle_status, 1)
        self._cancel_btn = warning_button("取消后台任务")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self._cancel_background_tasks)
        lifecycle_row.addWidget(self._cancel_btn)
        root.addLayout(lifecycle_row)

    def _is_thread_running(self, attr_name: str) -> bool:
        return thread_is_running(getattr(self, attr_name, None))

    def _bind_worker(self, attr_name: str, thread: QThread) -> None:
        setattr(self, attr_name, thread)
        thread.finished.connect(
            lambda: self._on_worker_finished(attr_name, thread)
        )
        thread.finished.connect(thread.deleteLater)
        self._cancel_btn.setEnabled(True)
        self._lifecycle_status.setText("后台任务运行中")

    def _on_worker_finished(self, attr_name: str, thread: QThread) -> None:
        if getattr(self, attr_name, None) is thread:
            setattr(self, attr_name, None)
        running = any(
            self._is_thread_running(name) for name in _THREAD_ATTRS
        )
        self._cancel_btn.setEnabled(running)
        if not running:
            self._lifecycle_status.setText("")

    def _cancel_background_tasks(self) -> None:
        requested = False
        for attr_name in _THREAD_ATTRS:
            thread = getattr(self, attr_name, None)
            if not thread_is_running(thread):
                continue
            thread.requestInterruption()
            requested = True
        if requested:
            self._cancel_btn.setEnabled(False)
            self._lifecycle_status.setText(
                "正在取消，将在当前处理单元结束后停止..."
            )

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        if timeout_ms is None:
            timeout_ms = get_gui_int_default(
                "advanced_dataset_dialog.background_thread_shutdown_timeout_ms"
            )
        stopped = shutdown_thread_attributes(
            self,
            _THREAD_ATTRS,
            timeout_ms,
        )
        self._cancel_btn.setEnabled(
            any(self._is_thread_running(name) for name in _THREAD_ATTRS)
        )
        return stopped

    def reject(self) -> None:
        if not self.shutdown_background_tasks():
            self._lifecycle_status.setText(
                "后台任务仍在停止，请稍后再次关闭"
            )
            return
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.shutdown_background_tasks():
            self._lifecycle_status.setText(
                "后台任务仍在停止，请稍后再次关闭"
            )
            event.ignore()
            return
        super().closeEvent(event)
