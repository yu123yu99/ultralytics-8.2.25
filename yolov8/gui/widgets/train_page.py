#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练管理页运行逻辑。"""
# Helper types remain visible here for split-page compatibility checks.
# ruff: noqa: F401
from __future__ import annotations

import json
import logging
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QProcess, QThread, Signal
from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.core.train import build_training_params, resolve_training_workers
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.train_page_helpers import (
    _AugParamPanel,
    _CollapsibleSection,
    _StdoutCapture,
    _TrainWorker,
    _normalize_training_cache,
)
from yolov8.gui.widgets.train_page_sections import install_train_page_sections
from yolov8.gui.widgets.yolo_support_panel import populate_yolo_support_panel
from yolov8.utils.common.path import get_path_helper
from yolov8.utils.dataset_registry import resolve_active_dataset_config
from yolov8.utils.yolo_family_adapter import (
    build_capability_hint,
    build_model_profile,
    infer_model_family,
    infer_model_task_type,
    task_prefers_directory_dataset,
)

logger = logging.getLogger(__name__)


def _train_page_default_int(key: str) -> int:
    return get_gui_int_default(f"train_page.{key}")


def _train_page_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _train_page_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _train_page_duration_name(level: str) -> str:
    return {
        "OK": "success",
        "ERROR": "error",
        "WARN": "warning",
        "INFO": "info",
    }.get(str(level).upper(), "info")


def _show_train_toast(message: str, level: str, duration_name: str | None = None) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_train_page_default_int(
            f"toast_{duration_name or _train_page_duration_name(level)}_duration_ms"
        ),
    )


class TrainPage(QWidget):
    """训练控制与实时监控页面。"""

    trained_model_synced = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[QThread] = None
        self._worker: Optional[_TrainWorker] = None
        self._process: Optional[QProcess] = None
        self._process_stdout_buffer = ""
        self._process_stderr_buffer = ""
        self._process_temp_dir: Optional[Path] = None
        self._process_payload_path: Optional[Path] = None
        self._process_stop_flag_path: Optional[Path] = None
        self._epochs_total = 0
        self._active_batch_size = 1
        self._last_train_failed = False
        self._stop_requested = False
        self._last_synced_model_path = ""
        self._train_started_at: Optional[float] = None
        self._last_progress_snapshot: Optional[tuple[float, int, int]] = None
        self._data_yaml_path: str = resolve_active_dataset_config(config=self._config)
        self._model_pt_path: str = self._config.get_training_model_path("")
        self._capability_profile = build_model_profile(
            self._model_pt_path or self._config.get_training_model_path(),
            config=self._config,
        )
        self._build_ui()
        self._reset_live_metrics()
        self._refresh_model_capability_state()

    def _current_task_type(self) -> str:
        return infer_model_task_type(self._model_pt_path or "")

    def _training_active(self) -> bool:
        thread_running = bool(self._thread and self._thread.isRunning())
        process_running = bool(self._process and self._process.state() != QProcess.ProcessState.NotRunning)
        return thread_running or process_running

    def _effective_runtime_training_details(self) -> tuple[int, str]:
        effective_workers = resolve_training_workers(self._config, platform_name=sys.platform)
        cache_mode = _normalize_training_cache(self._config.get("training.cache", "disk"))
        return effective_workers, (cache_mode if cache_mode else "off")

    def _current_training_params(self) -> dict:
        return build_training_params(
            self._config,
            get_path_helper(),
            data_config=self._data_yaml_path or "",
            device=self._config.get("training.device", "auto"),
        )

    def _apply_runtime_details(self, workers: int, cache_mode: str) -> None:
        self._runtime_workers_detail_lbl.setText(f"Workers: {workers}")
        self._runtime_cache_detail_lbl.setText(f"Cache: {cache_mode}")

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total = max(0, int(round(seconds)))
        hours, rem = divmod(total, 3600)
        minutes, secs = divmod(rem, 60)
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def _should_use_subprocess_training(self) -> bool:
        if sys.platform != "win32":
            return False
        if not bool(self._config.get("training.use_subprocess_windows", True)):
            return False
        family = infer_model_family(self._model_pt_path or self._config.get_training_model_path(""))
        bridge_families = {
            "yolov5",
            "yolov6",
            "yolov7",
            "yolov9",
            "yolov3",
            "yolov4",
            "yolox",
            "yolor",
            "yolo_nas",
            "ppyoloe",
        }
        if family in bridge_families:
            return False
        return self._capability_profile.capability_enabled("train")

    def _refresh_model_capability_state(self) -> None:
        self._capability_profile = build_model_profile(
            self._model_pt_path or self._config.get_training_model_path(),
            config=self._config,
        )
        self._refresh_support_panel()
        if self._training_active():
            return
        can_train = self._capability_profile.capability_enabled("train")
        hint = build_capability_hint(self._capability_profile, "train")
        if hasattr(self, "_btn_start"):
            self._btn_start.setEnabled(can_train)
            self._btn_start.setToolTip("" if can_train else hint)
        if hasattr(self, "_status_lbl") and not self._last_train_failed:
            if can_train:
                self._set_status(
                    f"状态: 就绪（{self._capability_profile.version} / {self._capability_profile.task_label}）",
                    "StatusDone",
                )
            else:
                self._set_status(f"状态: {hint}", "StatusWarn")

    def _refresh_support_panel(self) -> None:
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=self._capability_profile,
            summary_prefix="当前训练链已纳入",
        )

    def _on_select_dataset(self) -> None:
        """根据当前任务选择分类目录或 YAML 配置。"""
        start_dir = str(Path(self._data_yaml_path).parent) if self._data_yaml_path else ""
        if task_prefers_directory_dataset(self._current_task_type()):
            path = QFileDialog.getExistingDirectory(self, "选择分类数据集目录", start_dir)
        else:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "选择数据集配置",
                start_dir,
                "YOLO 数据集配置 (*.yaml *.yml)",
            )
        if not path:
            return
        self._data_yaml_path = path
        self._dataset_lbl.setText(Path(path).name)
        self._dataset_lbl.setToolTip(path)
        self._log.append(f"已选择数据集: {path}", "OK")

    def _on_select_model(self) -> None:
        """选择 .pt/.pth 模型权重。"""
        start_dir = str(Path(self._model_pt_path).parent) if self._model_pt_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型权重",
            start_dir,
            "PyTorch 权重 (*.pt *.pth)",
        )
        if not path:
            return
        self._model_pt_path = path
        self._model_lbl.setText(Path(path).name)
        self._model_lbl.setToolTip(path)
        self._refresh_model_capability_state()
        self._log.append(f"已选择权重: {path}", "OK")

    def _on_start_or_stop(self) -> None:
        if self._training_active():
            self._request_stop()
        else:
            self._start_train()

    def _warn_start_blocked(self, message: str) -> None:
        self._set_status(f"状态: {message}", "StatusWarn")
        _show_train_toast(message, "WARN")

    def _error_start_blocked(self, message: str) -> None:
        self._set_status(f"状态: {message}", "StatusError")
        _show_train_toast(message, "ERROR")

    def _start_train(self) -> None:
        """启动训练。"""
        from yolov8.utils.common.path import get_path_helper
        from yolov8.utils.ops_feature_hub import check_training_resource_guard

        if not self._capability_profile.capability_enabled("train"):
            _show_train_toast(build_capability_hint(self._capability_profile, "train"), "WARN")
            self._refresh_model_capability_state()
            return
        if not self._data_yaml_path:
            if task_prefers_directory_dataset(self._current_task_type()):
                self._warn_start_blocked("请先选择分类数据集目录。")
            else:
                self._warn_start_blocked("请先选择数据集 YAML 文件。")
            return
        if not Path(self._data_yaml_path).exists():
            self._error_start_blocked(f"数据集路径不存在: {Path(self._data_yaml_path).name}")
            return

        if self._model_pt_path:
            resolved_pt = get_path_helper()._resolve_path(self._model_pt_path, create=False)
            if not resolved_pt or not resolved_pt.exists():
                self._error_start_blocked(f"权重文件不存在: {Path(self._model_pt_path).name}")
                return

        guard = check_training_resource_guard()
        if not guard.allowed:
            _show_train_toast(
                "资源保护器已延后本次训练：" + "；".join(guard.issues[:2]),
                "WARN",
            )
            self._set_status("状态: 资源不足，训练已延后", "StatusWarn")
            return

        self._log.clear()
        self._chart.reset()
        self._last_train_failed = False
        self._stop_requested = False

        train_params = self._current_training_params()
        self._epochs_total = int(train_params["epochs"])
        self._active_batch_size = max(1, int(train_params["batch"]))
        self._progress_bar.setRange(0, max(1, self._epochs_total * 1000))
        self._progress_bar.setValue(0)
        self._progress_label.setText(f"0 / {self._epochs_total} 轮 (0%)")
        self._reset_live_metrics()
        self._train_started_at = time.monotonic()
        self._last_progress_snapshot = None
        workers, cache_mode = self._effective_runtime_training_details()
        self._apply_runtime_details(workers, cache_mode)
        self._update_param_display()
        self._log.append(
            "训练配置："
            f"epochs={self._epochs_total}, "
            f"imgsz={train_params['imgsz']}, "
            f"batch={train_params['batch']}, "
            f"workers={workers}, "
            f"cache={cache_mode}, "
            f"device={train_params['device']}",
            "INFO",
        )

        self._set_running_state()
        if self._should_use_subprocess_training():
            self._start_train_process()
        else:
            self._start_train_thread()

    def _start_train_thread(self) -> None:
        self._worker = _TrainWorker(
            data_yaml=self._data_yaml_path,
            model_pt=self._model_pt_path,
            resume=self._resume_cb.isChecked(),
            aug_params=self._aug_panel.get_aug_params(),
        )
        self._thread = QThread()
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.epoch_done.connect(self._on_epoch_done)
        self._worker.batch_progress.connect(self._on_batch_progress)
        self._worker.log_line.connect(self._log.append)
        self._worker.new_line.connect(self._log.write_stream)
        self._worker.overwrite_line.connect(lambda text: self._log.write_stream("\r" + text))
        self._worker.artifacts_ready.connect(self._on_model_artifacts_ready)
        self._worker.error.connect(self._on_train_error)
        self._worker.finished.connect(self._on_train_finished)
        self._worker.finished.connect(self._thread.quit)
        self._thread.start()

    def _start_train_process(self) -> None:
        """Windows 下现代 YOLO 主链改用子进程，避免训练期抢占 GUI 主线程。"""
        entry_script = Path(__file__).with_name("train_subprocess_entry.py")
        temp_root = Path(tempfile.gettempdir()) / f"yolo_gui_train_{uuid.uuid4().hex}"
        temp_root.mkdir(parents=True, exist_ok=True)
        payload_path = temp_root / "payload.json"
        stop_flag_path = temp_root / "stop.flag"
        payload = {
            "data_yaml": self._data_yaml_path,
            "model_pt": self._model_pt_path,
            "resume": bool(self._resume_cb.isChecked()),
            "aug_params": self._aug_panel.get_aug_params(),
            "project_root": str(Path(__file__).resolve().parents[3]),
            "stop_flag_path": str(stop_flag_path),
        }
        payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        process = QProcess(self)
        process.setProgram(sys.executable)
        process.setArguments(["-u", str(entry_script), "--payload", str(payload_path)])
        process.setWorkingDirectory(str(Path(__file__).resolve().parents[3]))
        process.started.connect(
            lambda: (self._log.append("训练子进程已启动，正在初始化训练环境...", "INFO"), self._log.flush_now())
        )
        process.readyReadStandardOutput.connect(self._on_process_stdout_ready)
        process.readyReadStandardError.connect(self._on_process_stderr_ready)
        process.finished.connect(self._on_process_finished)
        process.errorOccurred.connect(self._on_process_error)

        self._process = process
        self._process_stdout_buffer = ""
        self._process_stderr_buffer = ""
        self._process_temp_dir = temp_root
        self._process_payload_path = payload_path
        self._process_stop_flag_path = stop_flag_path
        self._log.append("已切换到独立训练子进程，日志将由后台训练进程回传。", "INFO")
        self._log.flush_now()
        process.start()

    def _request_stop(self) -> None:
        self._stop_requested = True
        if self._process and self._process.state() != QProcess.ProcessState.NotRunning:
            try:
                if self._process_stop_flag_path:
                    self._process_stop_flag_path.write_text("stop\n", encoding="utf-8")
                self._log.append("正在请求停止训练...", "WARN")
            except Exception:
                self._process.terminate()
                self._log.append("停止标记写入失败，已尝试终止训练进程。", "WARN")
            return
        if self._worker:
            self._worker.request_stop()
            self._log.append("正在请求停止训练...", "WARN")

    def _on_process_stdout_ready(self) -> None:
        if not self._process:
            return
        chunk = bytes(self._process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._process_stdout_buffer += chunk
        self._drain_process_buffer(stdout=True)

    def _on_process_stderr_ready(self) -> None:
        if not self._process:
            return
        chunk = bytes(self._process.readAllStandardError()).decode("utf-8", errors="replace")
        self._process_stderr_buffer += chunk
        self._drain_process_buffer(stdout=False)

    def _drain_process_buffer(self, *, stdout: bool) -> None:
        attr = "_process_stdout_buffer" if stdout else "_process_stderr_buffer"
        text = getattr(self, attr)
        if not text:
            return
        lines = text.splitlines(keepends=True)
        remainder = ""
        if lines and not lines[-1].endswith(("\n", "\r")):
            remainder = lines.pop()
        # 对于训练子进程的普通 stdout/stderr，我们不再强等换行才显示。
        # 这样像 tqdm / 进度条 / 首个 batch 的长行输出也能及时出现在 GUI 里。
        if remainder and not remainder.startswith("__CODEX_"):
            self._log.write_stream(remainder)
            self._log.flush_now()
            remainder = ""
        setattr(self, attr, remainder)
        for line in lines:
            self._handle_process_output_line(line, stdout=stdout)

    def _handle_process_output_line(self, line: str, *, stdout: bool = True) -> None:
        stripped = line.rstrip("\r\n")
        if stripped.startswith("__CODEX_EPOCH__|"):
            _, epoch_text, train_loss_text, val_loss_text = stripped.split("|", 3)
            self._on_epoch_done(int(epoch_text), float(train_loss_text), float(val_loss_text))
            return
        if stripped.startswith("__CODEX_BATCH__|"):
            _, epoch_text, total_epochs_text, batch_text, total_batches_text, loss_text, lr_text, stage = stripped.split("|", 7)
            self._on_batch_progress(
                int(epoch_text),
                int(total_epochs_text),
                int(batch_text),
                int(total_batches_text),
                float(loss_text),
                float(lr_text),
                stage,
            )
            return
        if stripped.startswith("__CODEX_ARTIFACTS__|"):
            payload = json.loads(stripped.split("|", 1)[1])
            self._on_model_artifacts_ready(payload)
            return
        if stripped.startswith("__CODEX_RUNTIME__|"):
            _, workers_text, cache_text = stripped.split("|", 2)
            self._apply_runtime_details(int(workers_text), cache_text)
            return
        if stripped.startswith("__CODEX_ERROR__|"):
            self._on_train_error(stripped.split("|", 1)[1])
            return
        if stripped == "__CODEX_STOPPED__":
            self._stop_requested = True
            return
        if stripped.startswith("__CODEX_LOG__|"):
            _, level, message = stripped.split("|", 2)
            self._log.append(message, level)
            self._log.flush_now()
            return
        # 普通训练输出仍然转到日志区；stdout/stderr 都保留
        self._log.write_stream(line)
        self._log.flush_now()

    def _on_process_finished(self, exit_code: int, _exit_status) -> None:
        if self._process_stdout_buffer:
            self._handle_process_output_line(self._process_stdout_buffer, stdout=True)
            self._process_stdout_buffer = ""
        if self._process_stderr_buffer:
            self._log.write_stream(self._process_stderr_buffer)
            self._process_stderr_buffer = ""
        if exit_code != 0 and not self._last_train_failed:
            self._on_train_error(f"训练进程异常退出，exit code={exit_code}")
        self._on_train_finished()

    def _on_process_error(self, process_error) -> None:
        if self._last_train_failed:
            return
        self._on_train_error(f"训练进程启动失败: {process_error}")

    def _on_epoch_done(self, epoch: int, train_loss: float, val_loss: float) -> None:
        total = self._epochs_total
        pct = int(epoch / total * 100) if total > 0 else 0
        self._progress_bar.setValue(min(self._progress_bar.maximum(), epoch * 1000))
        self._progress_label.setText(f"{epoch} / {total} 轮 ({pct}%)")
        self._chart.append_point(train_loss, val_loss)
        self._loss_detail_lbl.setText(f"Loss: {train_loss:.4f}")

    def _on_batch_progress(
        self,
        epoch: int,
        total_epochs: int,
        batch: int,
        total_batches: int,
        loss: float,
        lr: float,
        stage: str,
    ) -> None:
        total_epochs = max(1, total_epochs or self._epochs_total or 1)
        stage_map = {
            "train": "训练中",
            "val": "验证中",
            "epoch_end": "轮次完成",
        }
        stage_text = stage_map.get(stage, stage or "训练中")
        completed_epochs = max(0, epoch - 1)
        within_epoch = (batch / total_batches) if total_batches > 0 else 0.0
        overall_pct = ((completed_epochs + within_epoch) / total_epochs) * 100
        progress_units = int((completed_epochs + within_epoch) * 1000)
        self._progress_bar.setValue(min(self._progress_bar.maximum(), progress_units))
        if total_batches > 0:
            self._progress_label.setText(f"{epoch} / {total_epochs} 轮 | Batch {batch}/{total_batches} ({overall_pct:.1f}%)")
            self._batch_detail_lbl.setText(f"Batch: {batch}/{total_batches}")
        else:
            self._progress_label.setText(f"{epoch} / {total_epochs} 轮 ({overall_pct:.1f}%)")
            self._batch_detail_lbl.setText(f"Batch: {batch}")
        self._stage_detail_lbl.setText(f"阶段: {stage_text}")
        self._epoch_detail_lbl.setText(f"轮次: {epoch}/{total_epochs}")
        if loss > 0:
            self._loss_detail_lbl.setText(f"Loss: {loss:.4f}")
        self._lr_detail_lbl.setText(f"LR: {lr:.6f}")
        now = time.monotonic()
        if self._train_started_at is not None:
            elapsed = max(0.0, now - self._train_started_at)
            self._elapsed_detail_lbl.setText(f"已耗时: {self._format_duration(elapsed)}")
            progress_ratio = (completed_epochs + within_epoch) / total_epochs
            if progress_ratio > 0:
                remaining = max(0.0, elapsed * (1.0 - progress_ratio) / progress_ratio)
                self._eta_detail_lbl.setText(f"ETA: {self._format_duration(remaining)}")
            else:
                self._eta_detail_lbl.setText("ETA: --")
        total_progress_batches = completed_epochs * max(total_batches, 0) + max(batch, 0)
        if self._last_progress_snapshot is not None:
            prev_ts, prev_batches, prev_total = self._last_progress_snapshot
            delta_t = max(0.0, now - prev_ts)
            delta_batches = max(0, total_progress_batches - prev_batches)
            if delta_t > 0 and delta_batches > 0:
                batches_per_sec = delta_batches / delta_t
                samples_per_sec = batches_per_sec * self._active_batch_size
                self._speed_detail_lbl.setText(f"速度: {batches_per_sec:.2f} batch/s | {samples_per_sec:.1f} img/s")
        self._last_progress_snapshot = (now, total_progress_batches, total_batches)

    def _on_model_artifacts_ready(self, payload: dict) -> None:
        primary_path = str(payload.get("primary_rel_path", "") or "").strip()
        copied_paths = [
            str(path)
            for path in payload.get("copied_rel_paths", [])
            if str(path).strip()
        ]
        if not primary_path:
            return

        self._last_synced_model_path = primary_path
        self._config.set("training.model_path", primary_path)
        self._config.save()

        self._model_pt_path = primary_path
        if hasattr(self, "_model_lbl"):
            self._model_lbl.setText(Path(primary_path).name)
            self._model_lbl.setToolTip(primary_path)
        self._refresh_model_capability_state()

        copied_names = "、".join(Path(path).name for path in copied_paths) or Path(primary_path).name
        self._log.append(f"训练产物已同步到统一模型目录: {copied_names}", "OK")
        _show_train_toast(
            f"训练模型已入库，可直接用于验证：{Path(primary_path).name}",
            "OK",
        )
        self.trained_model_synced.emit(primary_path)

    def _on_train_finished(self) -> None:
        self._reset_buttons()
        if not self._last_train_failed:
            if self._stop_requested:
                self._set_status("状态: 已停止", "StatusWarn")
                self._stage_detail_lbl.setText("阶段: 已停止")
            else:
                self._set_status("状态: 训练完成", "StatusDone")
                self._stage_detail_lbl.setText("阶段: 已完成")
        self._cleanup_thread()
        self._stop_requested = False

    def _on_train_error(self, msg: str) -> None:
        self._last_train_failed = True
        self._log.append(f"训练错误: {msg}", "ERROR")
        self._reset_buttons()
        self._set_status("状态: 失败", "StatusError")
        self._stage_detail_lbl.setText("阶段: 失败")
        _show_train_toast(
            f"训练失败: {_train_page_preview(msg, 'toast_error_message_max_chars')}",
            "ERROR",
        )

    def _shutdown_process(self, wait_ms: int = 2500) -> None:
        process = self._process
        if not process:
            return
        try:
            state = process.state()
        except RuntimeError:
            state = QProcess.ProcessState.NotRunning
        if state != QProcess.ProcessState.NotRunning and wait_ms > 0:
            try:
                process.terminate()
                if not process.waitForFinished(wait_ms):
                    process.kill()
                    process.waitForFinished(1000)
            except RuntimeError:
                pass
        try:
            process.deleteLater()
        except RuntimeError:
            pass
        self._process = None

    def _cleanup_thread(self) -> None:
        """在线程/进程退出后释放资源。"""
        self._shutdown_process(wait_ms=0)
        if self._process_temp_dir:
            shutil.rmtree(self._process_temp_dir, ignore_errors=True)
            self._process_temp_dir = None
            self._process_payload_path = None
            self._process_stop_flag_path = None
        if self._worker:
            self._worker.deleteLater()
            self._worker = None
        if self._thread:
            self._thread.quit()
            self._thread.deleteLater()
            self._thread = None

    def _set_running_state(self) -> None:
        self._btn_start.setObjectName("BtnDanger")
        self._btn_start.setText("停止训练")
        self._repolish(self._btn_start)
        self._set_status("状态: 训练中...", "StatusRunning")
        self._stage_detail_lbl.setText("阶段: 初始化中")
        self._epoch_detail_lbl.setText(f"轮次: 0/{self._epochs_total}")
        self._batch_detail_lbl.setText("Batch: --")
        self._loss_detail_lbl.setText("Loss: --")
        self._lr_detail_lbl.setText("LR: --")

    def _reset_buttons(self) -> None:
        self._btn_start.setObjectName("BtnPrimary")
        self._btn_start.setText("开始训练")
        self._repolish(self._btn_start)

    def _set_status(self, text: str, object_name: str) -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setObjectName(object_name)
        self._repolish(self._status_lbl)

    @staticmethod
    def _repolish(widget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def refresh_params(self) -> None:
        """从 config.yaml 重新加载训练参数并刷新面板。"""
        self._update_param_display()
        self._aug_panel._load_from_config()

    def _get_param_display_value(self, key: str) -> str:
        if key == "training.model_path":
            return str(self._config.get_training_model_path("-"))
        return str(self._config.get(key, "-"))

    def _update_param_display(self) -> None:
        """开始新训练前刷新超参数显示。"""
        for key, lbl in self._param_labels.items():
            lbl.setText(self._get_param_display_value(key))

    def _reset_live_metrics(self) -> None:
        self._stage_detail_lbl.setText("阶段: 待启动")
        self._epoch_detail_lbl.setText("轮次: --")
        self._batch_detail_lbl.setText("Batch: --")
        self._loss_detail_lbl.setText("Loss: --")
        self._lr_detail_lbl.setText("LR: --")
        self._runtime_workers_detail_lbl.setText("Workers: --")
        self._runtime_cache_detail_lbl.setText("Cache: --")
        self._elapsed_detail_lbl.setText("已耗时: --")
        self._eta_detail_lbl.setText("ETA: --")
        self._speed_detail_lbl.setText("速度: --")
        self._train_started_at = None
        self._last_progress_snapshot = None

    def stop_all(self, force: bool = False) -> None:
        """请求停止训练，不阻塞 UI 线程。"""
        if self._training_active():
            logger.info("TrainPage: requesting training stop.")
            self._request_stop()
            if not force:
                return
            self._shutdown_process(wait_ms=2500)
            if self._thread:
                self._thread.setParent(None)
        self._cleanup_thread()
        self._reset_live_metrics()


install_train_page_sections(TrainPage)

__all__ = ["TrainPage"]
