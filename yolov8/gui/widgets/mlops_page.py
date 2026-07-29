#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MLOps 看板页面。"""
from __future__ import annotations

import logging
import time
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFileDialog, QTableWidgetItem, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.mlops_page_helpers import (
    _CYAN,
    _ERROR,
    _SUCCESS,
    _TEXT_MUTED,
    _TEXT_PRIMARY,
    _WARN,
)
from yolov8.gui.widgets.mlops_page_sections import install_mlops_page_sections
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.yolo_support_panel import populate_yolo_support_panel
from yolov8.utils.dataset_registry import resolve_active_dataset_config
from yolov8.utils.ops_feature_hub import (
    check_training_resource_guard,
    enqueue_resource_guard_task,
    execute_scheduled_validation_job,
    list_resource_queue_items,
    list_training_schedule_records,
    retry_ready_resource_queue,
    run_due_training_schedules,
    save_training_schedule,
)
from yolov8.utils.yolo_family_adapter import build_model_profile

logger = logging.getLogger(__name__)


class MLOpsPage(QWidget):
    """用于漂移监控与任务控制的自治 MLOps 看板。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._mlops = None
        self._build_ui()
        self._refresh_schedule_table()
        self._refresh_resource_queue_table()
        self._refresh_support_panel()
        self._setup_timer()

    def _get_mlops(self):
        if self._mlops is None:
            try:
                from yolov8.core.autonomous_mlops import AutonomousMLOps

                self._mlops = AutonomousMLOps.instance()
                self._mlops.on_task_update(self._on_task_update)
            except Exception as exc:
                logger.error("[MLOpsPage] 初始化 MLOps 运行时失败: %s", exc)
        return self._mlops

    def _setup_timer(self) -> None:
        self._timer = QTimer(self)
        self._timer.setInterval(get_gui_int_default("mlops.refresh_interval_ms"))
        self._timer.timeout.connect(self._refresh_stats)
        self._timer.start()

    def _on_start(self) -> None:
        mlops = self._get_mlops()
        if not mlops:
            return
        mlops.start()
        self._log("自治调度器已启动。")
        ToastNotification.show_message("MLOps 调度器已启动", level="OK")
        self._status_lbl.setText("调度器运行中 | 漂移哨兵已激活")

    def _on_stop(self) -> None:
        if not self._mlops:
            return
        self._mlops.stop()
        self._log("自治调度器已停止。")
        self._status_lbl.setText("调度器已停止")

    def _on_reset_baseline(self) -> None:
        try:
            from yolov8.core.drift_sentinel import DriftSentinel

            DriftSentinel.instance().reset_baseline()
            self._log("漂移基线已重置，等待新的基线样本。")
            ToastNotification.show_message("漂移基线已重置", level="INFO")
        except Exception as exc:
            logger.error("[MLOpsPage] 重置基线失败: %s", exc)

    def _on_pick_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择数据集配置",
            "",
            "YAML 文件 (*.yaml *.yml)",
        )
        if path:
            self._data_lbl.setText(path)

    def _on_apply_config(self) -> None:
        mlops = self._get_mlops()
        if not mlops:
            return

        mlops.update_config(data_config=self._data_lbl.text())
        mlops._threshold_pct = self._threshold_spin.value()
        mlops._idle_start = self._idle_start_spin.value()
        mlops._idle_end = self._idle_end_spin.value()
        mlops._max_auto = self._max_auto_spin.value()
        self._refresh_support_panel()

        self._log(
            "策略已更新: "
            f"阈值={self._threshold_spin.value():.1f}%, "
            f"空闲窗口={self._idle_start_spin.value()}-{self._idle_end_spin.value()}, "
            f"最大自动训练={self._max_auto_spin.value()}"
        )
        ToastNotification.show_message("策略配置已应用", level="OK")

    def _on_manual_train(self) -> None:
        mlops = self._get_mlops()
        if not mlops:
            return
        task = mlops.submit_manual_task(data_config=self._data_lbl.text())
        self._log(f"手动训练任务已提交: task_id={task.task_id}")
        ToastNotification.show_message(
            f"训练任务 #{task.task_id} 已入队",
            level="OK",
        )
        self._refresh_task_table()

    def _current_schedule_dataset(self) -> str:
        data_path = str(self._data_lbl.text() or "").strip()
        if data_path and "未选择" not in data_path:
            return data_path
        return resolve_active_dataset_config(config=self._config)

    def _current_schedule_model(self) -> str:
        return str(
            self._config.get("training.model_path", "")
            or self._config.get("prediction.model_path", "")
            or ""
        )

    def _refresh_support_panel(self) -> None:
        model_path = self._current_schedule_model() or self._config.get_model_path()
        profile = build_model_profile(model_path, config=self._config)
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=profile,
            summary_prefix="当前 MLOps 链已纳入",
        )

    def _on_schedule_night_train(self) -> None:
        dataset_path = self._current_schedule_dataset()
        if not dataset_path:
            ToastNotification.show_message("请先选择数据集 YAML 再创建夜间训练计划", level="WARN")
            return
        record = save_training_schedule(
            "train",
            dataset_path,
            model_path=self._current_schedule_model(),
            hour=self._idle_start_spin.value(),
            note="夜间自动训练",
        )
        self._refresh_schedule_table()
        self._log(f"已创建夜间训练计划：{record.dataset_path} @ {record.hour}:00")
        ToastNotification.show_message("夜间训练计划已加入排程中心", level="OK")

    def _on_schedule_lowpeak_validate(self) -> None:
        dataset_path = self._current_schedule_dataset()
        if not dataset_path:
            ToastNotification.show_message("请先选择数据集 YAML 再创建低峰验证计划", level="WARN")
            return
        record = save_training_schedule(
            "validate",
            dataset_path,
            model_path=self._current_schedule_model(),
            hour=self._idle_end_spin.value(),
            note="低峰验证",
        )
        self._refresh_schedule_table()
        self._log(f"已创建低峰验证计划：{record.dataset_path} @ {record.hour}:00")
        ToastNotification.show_message("低峰验证计划已加入排程中心", level="OK")

    def _execute_scheduled_train(self, record) -> str:
        guard = check_training_resource_guard()
        if not guard.allowed:
            issue = "；".join(guard.issues[:2])
            enqueue_resource_guard_task(
                "scheduled_train",
                {"dataset_path": record.dataset_path},
                issue=issue,
            )
            self._refresh_resource_queue_table()
            return "资源不足，训练已进入排队中心：" + issue
        mlops = self._get_mlops()
        if not mlops:
            return "MLOps 运行时未就绪"
        task = mlops.submit_manual_task(data_config=record.dataset_path)
        self._refresh_task_table()
        return f"已提交训练任务 #{task.task_id}"

    def _execute_scheduled_validate(self, record) -> str:
        guard = check_training_resource_guard()
        if not guard.allowed:
            issue = "；".join(guard.issues[:2])
            enqueue_resource_guard_task(
                "scheduled_validate",
                {
                    "model_path": record.model_path or self._current_schedule_model(),
                    "dataset_path": record.dataset_path,
                },
                issue=issue,
            )
            self._refresh_resource_queue_table()
            return "资源不足，验证已进入排队中心：" + issue
        model_path = record.model_path or self._current_schedule_model()
        if not model_path:
            return "未找到可用于排程验证的模型"
        try:
            prediction_params = self._config.get_prediction_params()
            imgsz = int(prediction_params.get("imgsz", 640))
        except Exception:
            imgsz = 640
        result = execute_scheduled_validation_job(
            model_path,
            record.dataset_path,
            imgsz=imgsz,
        )
        metric_map50 = float(result.get("metrics", {}).get("mAP50", 0.0) or 0.0)
        return (
            f"已完成低峰验证并写入报告中心："
            f"{Path(str(result.get('model_path', '') or model_path)).name} | "
            f"mAP50={metric_map50:.4f}"
        )

    def _run_due_schedules(self) -> None:
        retried = retry_ready_resource_queue(
            {
                "scheduled_train": self._retry_queued_train,
                "scheduled_validate": self._retry_queued_validate,
            }
        )
        if retried:
            done_count = sum(1 for item in retried if item.status == "已完成")
            self._log(f"资源排队中心重试 {len(retried)} 条，完成 {done_count} 条。")
        triggered = run_due_training_schedules(
            execute_train=self._execute_scheduled_train,
            execute_validate=self._execute_scheduled_validate,
        )
        if triggered:
            for record in triggered:
                self._log(f"排程触发：{record.task_type} | {record.last_status}")
            ToastNotification.show_message(f"已执行 {len(triggered)} 条到期计划", level="OK")
        self._refresh_schedule_table()
        self._refresh_resource_queue_table()

    def _retry_queued_train(self, item) -> str:
        payload = item.payload or {}
        record = type("_QueuedTrain", (), {"dataset_path": payload.get("dataset_path", "")})()
        return self._execute_scheduled_train(record)

    def _retry_queued_validate(self, item) -> str:
        payload = item.payload or {}
        record = type(
            "_QueuedValidate",
            (),
            {
                "model_path": payload.get("model_path", ""),
                "dataset_path": payload.get("dataset_path", ""),
            },
        )()
        return self._execute_scheduled_validate(record)

    def _refresh_schedule_table(self) -> None:
        if not hasattr(self, "_schedule_table"):
            return
        records = list_training_schedule_records()
        self._schedule_table.setRowCount(len(records))
        type_map = {"train": "夜间训练", "validate": "低峰验证"}
        for row, record in enumerate(records):
            plan_name = Path(record.dataset_path).stem or record.dataset_path or record.schedule_id
            cells = [
                plan_name,
                type_map.get(record.task_type, record.task_type),
                record.next_run_at or "-",
                record.last_run_at or "-",
                record.last_status or "-",
            ]
            for col, text in enumerate(cells):
                self._schedule_table.setItem(row, col, QTableWidgetItem(text))
        if hasattr(self, "_schedule_status_lbl"):
            if records:
                self._schedule_status_lbl.setText(f"当前共有 {len(records)} 条训练/验证计划")
            else:
                self._schedule_status_lbl.setText("尚未创建训练排程")

    def _refresh_resource_queue_table(self) -> None:
        if not hasattr(self, "_resource_queue_table"):
            return
        records = list_resource_queue_items()
        self._resource_queue_table.setRowCount(len(records))
        for row, record in enumerate(records):
            payload_value = getattr(record, "payload", {})
            payload = payload_value if isinstance(payload_value, dict) else {}
            dataset_path = payload.get("dataset_path", "")
            model_path = payload.get("model_path", "")
            values = [
                record.queue_id,
                "训练" if "train" in record.task_type else "验证",
                record.status,
                Path(dataset_path).name or "-",
                Path(model_path).name or "-",
                str(record.attempts),
                record.last_issue or record.last_result or "-",
            ]
            for col, text in enumerate(values):
                self._resource_queue_table.setItem(row, col, QTableWidgetItem(str(text)))
        if hasattr(self, "_resource_queue_status_lbl"):
            waiting = sum(1 for item in records if item.status == "等待资源")
            self._resource_queue_status_lbl.setText(f"资源排队中心：{waiting} 条等待资源，累计 {len(records)} 条")

    def _on_task_update(self, task) -> None:
        QTimer.singleShot(0, self._refresh_task_table)

        from yolov8.core.autonomous_mlops import TaskStatus

        if task.status == TaskStatus.DONE:
            self._log(
                f"任务 #{task.task_id} 已完成，耗时 {task.duration_s:.0f} 秒。"
            )
        elif task.status == TaskStatus.FAILED:
            self._log(f"任务 #{task.task_id} 失败: {task.error}")

    def _refresh_stats(self) -> None:
        mlops = self._get_mlops()
        if not mlops:
            return

        self._run_due_schedules()
        stats = mlops.get_sentinel_stats()
        self._drift_gauge.update_stats(stats)

        baseline = stats.get("baseline_conf")
        current = stats.get("current_conf")
        total_samples = stats.get("total_samples", 0)
        drift_count = stats.get("drift_count", 0)
        threshold_pct = stats.get("threshold_pct", 0)

        baseline_text = f"{baseline:.3f}" if baseline is not None else "构建中..."
        current_text = f"{current:.3f}" if current is not None else "--"

        self._stats_lbl.setText(
            "基线置信度: {baseline} | 当前均值: {current}\n"
            "样本数: {samples:,} | 漂移事件: {drift} | 阈值: {threshold}%".format(
                baseline=baseline_text,
                current=current_text,
                samples=total_samples,
                drift=drift_count,
                threshold=threshold_pct,
            )
        )

    def _refresh_task_table(self) -> None:
        mlops = self._get_mlops()
        if not mlops:
            return

        tasks = mlops.get_tasks()
        self._task_table.setRowCount(len(tasks))

        status_colors = {
            "pending": _TEXT_MUTED,
            "running": _CYAN,
            "done": _SUCCESS,
            "failed": _ERROR,
            "skipped": _WARN,
        }
        status_text_map = {
            "pending": "等待中",
            "running": "运行中",
            "done": "已完成",
            "failed": "失败",
            "skipped": "已跳过",
        }
        trigger_reason_map = {
            "manual": "手动触发",
            "drift": "漂移触发",
            "schedule": "调度触发",
            "idle_window": "空闲窗口触发",
        }

        for row, task in enumerate(reversed(tasks)):
            duration = f"{task.duration_s:.0f}秒" if task.duration_s else "--"
            if task.result and task.result.get("success"):
                result_text = "成功"
            elif task.error:
                result_text = f"错误: {task.error[:20]}"
            else:
                result_text = "--"

            trigger_reason = trigger_reason_map.get(task.trigger_reason, task.trigger_reason)
            status_value = task.status.value
            cells = [
                str(task.task_id),
                trigger_reason,
                status_text_map.get(status_value, status_value),
                time.strftime("%H:%M:%S", time.localtime(task.triggered_at)),
                duration,
                result_text,
            ]

            color = QColor(status_colors.get(status_value, _TEXT_PRIMARY))
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setForeground(color)
                self._task_table.setItem(row, col, item)

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self._log_area.append(f"[{ts}] {msg}")
        scrollbar = self._log_area.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def feed_stats(self, stats: dict, cam_id: int = 0) -> None:
        """接收推理统计信息，用于后续漂移联动扩展。"""
        try:
            confidences = stats.get("confidences", [])
            if not isinstance(confidences, (list, tuple)) or not confidences:
                return
            mlops = self._get_mlops()
            if mlops:
                mlops.record_batch_conf([float(conf) for conf in confidences])
        except (TypeError, ValueError) as exc:
            logger.warning("[MLOpsPage] Ignoring invalid inference confidence payload: %s", exc)
        except Exception as exc:
            logger.error("[MLOpsPage] Failed to feed inference statistics: %s", exc, exc_info=True)


    def closeEvent(self, event) -> None:
        timer = getattr(self, "_timer", None)
        if timer is not None:
            timer.stop()
        super().closeEvent(event)


install_mlops_page_sections(MLOpsPage)


__all__ = ["MLOpsPage"]
