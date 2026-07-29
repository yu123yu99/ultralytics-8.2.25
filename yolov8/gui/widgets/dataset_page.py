#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据集管理页面运行逻辑。"""
from __future__ import annotations

import ast
import logging
from pathlib import Path

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import QFileDialog, QLabel, QListWidgetItem, QTableWidgetItem, QWidget

from yolov8.gui.utils.text_edit import append_plain_text
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.dataset_page_advanced_tabs import (
    install_dataset_page_advanced_tabs,
)
from yolov8.gui.widgets.dataset_page_augment_tabs import (
    install_dataset_page_augment_tab,
)
from yolov8.gui.widgets.dataset_page_browse_tabs import (
    install_dataset_page_browse_tabs,
)
from yolov8.gui.widgets.dataset_page_curation_tabs import (
    install_dataset_page_curation_tabs,
)
from yolov8.gui.widgets.dataset_page_data_ops_tabs import (
    install_dataset_page_data_ops_tabs,
)
from yolov8.gui.widgets.dataset_page_generic_registry_tab import (
    install_dataset_page_generic_registry_tab,
)
from yolov8.gui.widgets.dataset_page_industrial_experiment_tab import (
    install_dataset_page_industrial_experiment_tab,
)
from yolov8.gui.widgets.dataset_page_sections import install_dataset_page_sections
from yolov8.gui.widgets.dataset_page_traffic_intersection_tab import (
    install_dataset_page_traffic_intersection_tab,
)
from yolov8.gui.widgets.dataset_page_workers import (
    _AnalysisThread as _ExtractedAnalysisThread,
    _AugThread as _ExtractedAugThread,
    _AutoLabelThread as _ExtractedAutoLabelThread,
    _BlendThread as _ExtractedBlendThread,
    _ClusterThread as _ExtractedClusterThread,
    _ConvertThread as _ExtractedConvertThread,
    _DedupRemovalThread as _ExtractedDedupRemovalThread,
    _DedupRestoreThread as _ExtractedDedupRestoreThread,
    _DeduplicationThread as _ExtractedDeduplicationThread,
    _PoissonThread as _ExtractedPoissonThread,
    _QualityThread as _ExtractedQualityThread,
    _RemapThread as _ExtractedRemapThread,
    _SplitMergeThread as _ExtractedSplitMergeThread,
)
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.ops_feature_hub import (
    build_dataset_version_diff,
    build_dataset_version_diff_text,
    build_dataset_quality_leaderboard_text,
    create_dataset_governance_tasks,
    list_dataset_governance_tasks,
    list_dataset_quality_rankings,
    list_dataset_version_snapshots,
    record_dataset_version_snapshot,
    record_dataset_quality_result,
    resolve_dataset_quality_leaderboard_path,
    summarize_dataset_governance_tasks,
    update_dataset_governance_task,
)

logger = logging.getLogger(__name__)

_SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"


def _dataset_page_default_int(key: str) -> int:
    return get_gui_int_default(f"dataset_page.{key}")


def _dataset_page_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _dataset_page_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _dataset_page_duration_name(level: str) -> str:
    return {
        "OK": "success",
        "ERROR": "error",
        "WARN": "warning",
        "INFO": "info",
    }.get(str(level).upper(), "info")


def _show_dataset_page_toast(
    message: str, level: str, duration_name: str | None = None
) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_dataset_page_default_int(
            f"toast_{duration_name or _dataset_page_duration_name(level)}_duration_ms"
        ),
    )


_RemapThread = _ExtractedRemapThread
_QualityThread = _ExtractedQualityThread
_AugThread = _ExtractedAugThread
_ConvertThread = _ExtractedConvertThread
_AutoLabelThread = _ExtractedAutoLabelThread
_AnalysisThread = _ExtractedAnalysisThread
_SplitMergeThread = _ExtractedSplitMergeThread
_DeduplicationThread = _ExtractedDeduplicationThread
_DedupRemovalThread = _ExtractedDedupRemovalThread
_DedupRestoreThread = _ExtractedDedupRestoreThread
_ClusterThread = _ExtractedClusterThread
_PoissonThread = _ExtractedPoissonThread
_BlendThread = _ExtractedBlendThread


class DatasetPage(QWidget):
    """数据集质量、转换、整理与数据操作管理页面。"""

    _plain_log_message = Signal(object, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._thread = None
        self._plain_log_message.connect(self._append_plain_log_message)
        self._build_ui()

    def _append_plain_log(self, text_edit, message: object) -> None:
        self._plain_log_message.emit(text_edit, str(message))

    def _append_plain_log_message(self, text_edit, message: str) -> None:
        append_plain_text(text_edit, message)

    def apply_navigation_context(self, context: dict | None) -> None:
        context = dict(context or {})
        requested = str(
            context.get("dataset_tab", "")
            or context.get("target_tab", "")
            or context.get("page_id", "")
            or ""
        )
        requested = {"blend": "dataset_mix", "mix": "dataset_mix"}.get(requested, requested)
        tabs = getattr(self, "_dataset_tabs", None)
        tab_ids = list(getattr(self, "_dataset_tab_ids", []))
        if tabs is not None and requested in tab_ids:
            tabs.setCurrentIndex(tab_ids.index(requested))

    def _refresh_factory_list(self) -> None:
        """重新扫描 scripts/ 中的 DATASET_META 生成器定义。"""
        self._factory_list.clear()
        found = False
        if _SCRIPTS_DIR.exists():
            for py_file in sorted(_SCRIPTS_DIR.glob("*.py")):
                try:
                    source = py_file.read_text(encoding="utf-8", errors="ignore")
                    tree = ast.parse(source, filename=str(py_file))
                except SyntaxError:
                    continue
                for node in ast.walk(tree):
                    if not isinstance(node, ast.Assign):
                        continue
                    if not any(
                        isinstance(target, ast.Name) and target.id == "DATASET_META"
                        for target in node.targets
                    ):
                        continue
                    try:
                        meta = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        break
                    if not isinstance(meta, dict):
                        break
                    name = meta.get("display_name", py_file.stem)
                    desc = meta.get("description", "")
                    preview = _dataset_page_preview(desc, "factory_description_max_chars")
                    item = QListWidgetItem(
                        f"  {name} - {py_file.name}\n"
                        f"       {preview}"
                    )
                    item.setToolTip(f"{py_file}\n\n{desc}")
                    self._factory_list.addItem(item)
                    found = True
                    break

        if not found:
            self._factory_list.addItem("  （未发现数据集生成脚本）")

    def _on_open_factory(self) -> None:
        """打开数据集工厂对话框。"""
        try:
            from yolov8.gui.dialogs.dataset_factory_dialog import DatasetFactoryDialog

            dialog = DatasetFactoryDialog(parent=self)
            dialog.exec()
            self._refresh_factory_list()
        except Exception as exc:
            logger.exception("Failed to open dataset factory: %s", exc)
            _show_dataset_page_toast(
                f"打开失败: {_dataset_page_preview(exc, 'toast_error_message_max_chars')}",
                "ERROR",
            )

    def _pick_dir(self, label: QLabel, attr: str) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择目录")
        if path:
            setattr(self, attr, path)
            label.setText(Path(path).name)

    def _pick_images_dir(
        self,
        img_label: QLabel,
        img_attr: str,
        label_label: QLabel,
        label_attr: str,
    ) -> None:
        """选择 images/ 目录，并在存在同级 labels/ 时自动配对。"""
        path = QFileDialog.getExistingDirectory(self, "选择图像目录 (如 images/)")
        if not path:
            return

        setattr(self, img_attr, path)
        img_label.setText(Path(path).name)

        possible_labels_dir = Path(path).parent / "labels"
        if possible_labels_dir.exists() and possible_labels_dir.is_dir():
            setattr(self, label_attr, str(possible_labels_dir))
            label_label.setText("labels [自动匹配]")
            label_label.setStyleSheet("")
            label_label.setObjectName("StatusSuccessLabel")
            label_label.style().unpolish(label_label)
            label_label.style().polish(label_label)

    def _pick_convert_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择标注文件",
            "",
            "JSON 文件 (*.json)",
        )
        if path:
            self._c_src_path = path
            self._c_src_lbl.setText(Path(path).name)

    def _pick_convert_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择 XML 目录")
        if path:
            self._c_src_path = path
            self._c_src_lbl.setText(Path(path).name)

    def _on_quality_run(self) -> None:
        if self._thread and self._thread.isRunning():
            return
        image_dir = getattr(self, "_q_img_path", "")
        label_dir = getattr(self, "_q_lbl_path", "")
        if not image_dir or not label_dir:
            _show_dataset_page_toast("请先选择图像和标签目录", "WARN")
            return

        self._q_btn.setEnabled(False)
        self._q_btn.setText("检查中...")
        self._thread = _QualityThread(image_dir, label_dir, parent=self)
        self._thread.log_msg.connect(lambda message: self._q_log.append(message))
        self._thread.result_ready.connect(self._on_quality_done)
        self._thread.error_occurred.connect(
            lambda message: (
                _show_dataset_page_toast(
                    f"质量检查失败: {_dataset_page_preview(message, 'toast_error_message_max_chars')}",
                    "ERROR",
                ),
                self._q_btn.setEnabled(True),
                self._q_btn.setText("开始质量检查"),
            )
        )
        self._thread.finished.connect(
            lambda: (
                self._q_btn.setEnabled(True),
                self._q_btn.setText("开始质量检查"),
            )
        )
        self._thread.start()

    def _on_quality_done(self, result: dict) -> None:
        score = result.get("overall_score", 0)
        errors = len(result.get("errors", []))
        warnings = len(result.get("warnings", []))
        recommendations = result.get("recommendations", [])
        self._q_score_lbl.setText(
            f"评分: {score:.1f}/100  错误: {errors}  警告: {warnings}"
        )
        self._q_log.append("-" * 40)
        for recommendation in recommendations:
            self._q_log.append(f"建议: {recommendation}")
        try:
            quality_record = record_dataset_quality_result(
                getattr(self, "_q_img_path", ""),
                getattr(self, "_q_lbl_path", ""),
                result,
            )
            snapshot = record_dataset_version_snapshot(quality_record) if quality_record is not None else None
            rankings = list_dataset_quality_rankings()
            self._q_log.append("-" * 40)
            self._q_log.append(build_dataset_quality_leaderboard_text(rankings, limit=5))
            self._populate_quality_rankings(rankings)
            if hasattr(self, "_q_snapshot_status") and snapshot is not None:
                self._q_snapshot_status.setText(
                    f"已记录版本快照：{snapshot.dataset_name} | {snapshot.created_at}"
                )
        except Exception as exc:
            logger.warning("记录数据集质量排行榜失败: %s", exc)
            self._q_log.append(f"质量排行榜记录失败: {exc}")
        _show_dataset_page_toast(f"质量检查完成，评分 {score:.1f}/100", "OK")

    def _refresh_quality_rankings(self) -> None:
        try:
            records = list_dataset_quality_rankings()
        except Exception as exc:
            logger.warning("刷新数据集质量排行榜失败: %s", exc)
            if hasattr(self, "_q_rank_status"):
                self._q_rank_status.setText(f"排行榜刷新失败: {exc}")
            return
        self._populate_quality_rankings(records)

    def _populate_quality_rankings(self, records) -> None:
        if not hasattr(self, "_q_rank_table"):
            return
        self._quality_rank_records = list(records or [])
        table = self._q_rank_table
        table.setSortingEnabled(False)
        table.setRowCount(len(self._quality_rank_records))
        for row, record in enumerate(self._quality_rank_records):
            values = [
                str(row + 1),
                Path(record.image_dir).name or record.dataset_key,
                f"{record.score:.1f}",
                str(record.sample_count),
                str(len(record.class_distribution)),
                str(record.bad_images),
                str(record.empty_labels),
                str(record.out_of_bounds_labels),
                str(len(record.long_tail_classes)),
                str(record.errors),
                str(record.warnings),
                record.checked_at,
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, row)
                if col == 2:
                    item.setForeground(QColor(self._quality_score_color(record.score)))
                elif col in (5, 6, 7, 8, 9, 10) and value not in ("0", ""):
                    item.setForeground(QColor("#F59E0B"))
                table.setItem(row, col, item)
        table.setSortingEnabled(True)
        if self._quality_rank_records:
            table.selectRow(0)
            self._q_rank_status.setText(f"已加载 {len(self._quality_rank_records)} 条数据集质量记录")
        else:
            self._q_rank_detail.setPlainText("暂无数据集质量记录。请先在“质量检查”页完成一次检查。")
            self._q_rank_status.setText("暂无排行榜记录")

    @staticmethod
    def _quality_score_color(score: float) -> str:
        if score >= 90:
            return "#10B981"
        if score >= 75:
            return "#00E5FF"
        if score >= 60:
            return "#F59E0B"
        return "#EF4444"

    def _selected_quality_record(self):
        if not hasattr(self, "_q_rank_table"):
            return None
        row = self._q_rank_table.currentRow()
        if row < 0:
            return None
        item = self._q_rank_table.item(row, 0)
        index = item.data(Qt.ItemDataRole.UserRole) if item is not None else row
        try:
            index = int(index)
        except (TypeError, ValueError):
            index = row
        if 0 <= index < len(getattr(self, "_quality_rank_records", [])):
            return self._quality_rank_records[index]
        return None

    def _on_quality_rank_selection_changed(self) -> None:
        if hasattr(self, "_q_rank_batch_bar"):
            selection_model = self._q_rank_table.selectionModel()
            selected_count = len(selection_model.selectedRows()) if selection_model is not None else 0
            self._q_rank_batch_bar.set_selected_count(selected_count)
        record = self._selected_quality_record()
        if record is None:
            return
        self._q_rank_detail.setPlainText(self._format_quality_record_detail(record))
        self._refresh_governance_board(dataset_key=record.dataset_key)

    def _on_capture_quality_snapshot(self) -> None:
        record = self._selected_quality_record()
        if record is None:
            _show_dataset_page_toast("请先在排行榜中选择一条数据集记录", "INFO")
            return
        snapshot = record_dataset_version_snapshot(record)
        if hasattr(self, "_q_snapshot_status"):
            self._q_snapshot_status.setText(
                f"已手动记录版本快照：{snapshot.dataset_name} | {snapshot.created_at}"
            )
        _show_dataset_page_toast("数据集版本快照已记录", "OK")

    def _on_compare_latest_snapshot(self) -> None:
        record = self._selected_quality_record()
        if record is None:
            _show_dataset_page_toast("请先在排行榜中选择一条数据集记录", "INFO")
            return
        snapshots = list_dataset_version_snapshots(dataset_key=record.dataset_key)
        if not snapshots:
            _show_dataset_page_toast("当前数据集还没有版本快照记录", "WARN")
            return
        current = snapshots[0]
        previous = snapshots[1] if len(snapshots) > 1 else None
        diff = build_dataset_version_diff(current, previous)
        self._q_rank_detail.setPlainText(build_dataset_version_diff_text(diff))
        if hasattr(self, "_q_snapshot_status"):
            self._q_snapshot_status.setText(
                f"版本对比完成：{current.dataset_name} | 当前 {current.created_at}"
            )

    def _on_create_governance_tasks(self) -> None:
        record = self._selected_quality_record()
        if record is None:
            _show_dataset_page_toast("请先在排行榜中选择一条数据集记录", "INFO")
            return
        created = create_dataset_governance_tasks(record)
        tasks = list_dataset_governance_tasks(dataset_key=record.dataset_key)
        lines = [
            "数据闭环自动治理任务",
            "",
            f"数据集: {Path(record.image_dir).parent.name or Path(record.image_dir).name}",
            f"本次新增: {len(created)} 条",
            f"当前累计: {len(tasks)} 条",
            "",
        ]
        for task in tasks[:20]:
            lines.append(
                f"- [{task.priority}] {task.task_type} | {task.status} | {task.suggestion}"
            )
        self._q_rank_detail.setPlainText("\n".join(lines))
        self._refresh_governance_board(dataset_key=record.dataset_key)
        _show_dataset_page_toast(f"已生成 {len(created)} 条数据治理任务", "OK")

    def _refresh_governance_board(self, dataset_key: str | None = None) -> None:
        if not hasattr(self, "_governance_table"):
            return
        selected = self._selected_quality_record()
        key = dataset_key or (selected.dataset_key if selected is not None else None)
        tasks = list_dataset_governance_tasks(dataset_key=key)
        summary = summarize_dataset_governance_tasks(dataset_key=key)
        self._governance_tasks = tasks
        self._governance_table.setRowCount(len(tasks))
        for row, task in enumerate(tasks):
            values = [
                task.task_id,
                task.dataset_name,
                task.task_type,
                task.priority,
                task.status,
                task.updated_at or task.created_at,
                task.suggestion,
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(str(text))
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, row)
                self._governance_table.setItem(row, col, item)
        if hasattr(self, "_q_rank_status"):
            self._q_rank_status.setText(
                "治理任务："
                f"待处理 {summary.get('待处理', 0)} | 处理中 {summary.get('处理中', 0)} | "
                f"已完成 {summary.get('已完成', 0)} | 已忽略 {summary.get('已忽略', 0)}"
            )

    def _selected_governance_task(self):
        if not hasattr(self, "_governance_table"):
            return None
        row = self._governance_table.currentRow()
        if row < 0:
            return None
        item = self._governance_table.item(row, 0)
        index = item.data(Qt.ItemDataRole.UserRole) if item is not None else row
        try:
            index = int(index)
        except (TypeError, ValueError):
            index = row
        tasks = getattr(self, "_governance_tasks", [])
        if 0 <= index < len(tasks):
            return tasks[index]
        return None

    def _on_update_governance_status(self) -> None:
        task = self._selected_governance_task()
        if task is None:
            _show_dataset_page_toast("请先选择一条治理任务", "INFO")
            return
        status = self._governance_status_combo.currentText()
        updated = update_dataset_governance_task(task.task_id, status=status)
        self._refresh_governance_board(dataset_key=updated.dataset_key)
        _show_dataset_page_toast(f"治理任务状态已更新为：{status}", "OK")

    def _format_quality_record_detail(self, record) -> str:
        distribution = sorted(
            record.class_distribution.items(),
            key=lambda item: (-int(item[1]), str(item[0])),
        )
        distribution_text = "\n".join(
            f"- 类别 {name}: {count} 个标注"
            for name, count in distribution[:12]
        ) or "- 暂无类别分布记录"
        long_tail_text = "、".join(record.long_tail_classes[:20]) if record.long_tail_classes else "暂无明显长尾类别"
        recommendations = "\n".join(f"- {item}" for item in record.recommendations) or "- 暂无自动修复建议"
        history_text = "\n".join(
            f"- {item.get('checked_at', '-')} | 评分 {float(item.get('score', 0)):.1f} | "
            f"错误 {item.get('errors', 0)} | 警告 {item.get('warnings', 0)}"
            for item in record.history[:8]
        ) or "- 暂无历史趋势"
        return "\n".join(
            [
                "数据集质量详情",
                "",
                f"图像目录: {record.image_dir}",
                f"标签目录: {record.label_dir}",
                f"检查时间: {record.checked_at}",
                f"质量评分: {record.score:.1f}/100",
                f"样本数: {record.sample_count}",
                f"标签文件数: {record.label_count}",
                f"坏图: {record.bad_images}",
                f"空标签: {record.empty_labels}",
                f"越界标签: {record.out_of_bounds_labels}",
                f"错误/警告: {record.errors}/{record.warnings}",
                f"长尾类别: {long_tail_text}",
                "",
                "类别分布前 12 项:",
                distribution_text,
                "",
                "修复建议:",
                recommendations,
                "",
                "历史趋势:",
                history_text,
            ]
        )

    def _open_quality_leaderboard_file(self) -> None:
        path = resolve_dataset_quality_leaderboard_path()
        if path.exists():
            target = path
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            target = path.parent
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.resolve()))):
            _show_dataset_page_toast("已打开数据集质量排行榜文件", "OK")
        else:
            _show_dataset_page_toast(f"排行榜文件路径：{target}", "INFO")

    def _on_convert_run(self) -> None:
        if self._thread and self._thread.isRunning():
            return
        source = getattr(self, "_c_src_path", "")
        output = getattr(self, "_c_out_path", "")
        if not source or not output:
            _show_dataset_page_toast("请先选择源文件和输出目录", "WARN")
            return

        self._c_btn.setEnabled(False)
        self._c_btn.setText("转换中...")
        self._c_cancel_btn.setEnabled(True)
        fmt = self._fmt_combo.currentText()
        self._thread = _ConvertThread(
            fmt,
            source,
            output,
            parent=self,
            overwrite=self._c_overwrite.isChecked(),
        )
        self._thread.log_msg.connect(lambda message: self._c_log.append(message))
        self._thread.finished_ok.connect(
            lambda _: _show_dataset_page_toast(f"{fmt} 转换完成", "OK")
        )
        self._thread.cancelled.connect(
            lambda message: _show_dataset_page_toast(message, "WARN")
        )
        self._thread.error_occurred.connect(
            lambda message: _show_dataset_page_toast(
                f"转换失败: {_dataset_page_preview(message, 'toast_error_message_max_chars')}",
                "ERROR",
            )
        )
        self._thread.finished.connect(
            lambda: (
                self._c_btn.setEnabled(True),
                self._c_btn.setText("开始转换"),
                self._c_cancel_btn.setEnabled(False),
            )
        )
        self._thread.start()

    def _on_convert_cancel(self) -> None:
        if self._thread is None or not self._thread.isRunning():
            return
        self._thread.requestInterruption()
        self._c_cancel_btn.setEnabled(False)
        _show_dataset_page_toast("正在取消格式转换...", "INFO")


install_dataset_page_sections(DatasetPage)
install_dataset_page_generic_registry_tab(DatasetPage)
install_dataset_page_browse_tabs(DatasetPage)
install_dataset_page_augment_tab(DatasetPage)
install_dataset_page_advanced_tabs(DatasetPage)
install_dataset_page_curation_tabs(DatasetPage)
install_dataset_page_data_ops_tabs(DatasetPage)
install_dataset_page_traffic_intersection_tab(DatasetPage)
install_dataset_page_industrial_experiment_tab(DatasetPage)

__all__ = ["DatasetPage"]
