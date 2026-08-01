#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Training worker implementation for TrainPage."""

from __future__ import annotations

from yolov8.gui.widgets.train_page_helpers_common import (
    Optional,
    Path,
    QObject,
    Signal,
    _helper_attr,
    apply_training_stop_request,
    sys,
    threading,
)
from yolov8.utils.training_dataset_guard import enforce_training_dataset_guard

class _TrainWorker(QObject):
    """
    训练后台工作器（运行于独立 QThread）。

    Signals:
        epoch_done      (int, float, float): 每轮结束，携带 epoch号/train_loss/val_loss。
        log_line        (str, str):          枚举日志（带级别）。
        new_line        (str):               stdout 捕获——新行输出。
        overwrite_line  (str):               stdout 捕获——就地覆盖当前行（\\r）。
        finished        ():                  训练结束。
        error           (str):               训练异常。
    """

    epoch_done     = Signal(int, float, float)
    batch_progress = Signal(int, int, int, int, float, float, str)
    log_line       = Signal(str, str)
    new_line       = Signal(str)
    overwrite_line = Signal(str)
    finished       = Signal()
    error          = Signal(str)
    artifacts_ready = Signal(object)

    def __init__(
        self,
        data_yaml: str,
        model_pt: str = "",
        resume: bool = False,
        aug_params: Optional[dict] = None,
    ) -> None:
        super().__init__()
        self._config      = _helper_attr('GUIConfigManager')()
        self._data_yaml   = data_yaml
        self._model_pt    = model_pt
        self._resume      = resume
        self._aug_params  = aug_params or {}
        self._stop_flag   = threading.Event()

    def request_stop(self) -> None:
        self._stop_flag.set()

    def run(self) -> None:
        """实际训练逻辑（在 QThread 中执行），重定向 stdout→GUI 日志。"""
        old_stdout, old_stderr = sys.stdout, sys.stderr
        capture = _helper_attr('_StdoutCapture')(self.new_line, self.overwrite_line)
        sys.stdout = capture
        sys.stderr = capture
        try:
            if self._model_pt:
                model_path = Path(self._model_pt)
            else:
                from yolov8.utils.common.path import get_path_helper
                model_path = get_path_helper()._resolve_path(
                    self._config.get_training_model_path(),
                    create=False,
                )

            data_cfg  = self._data_yaml
            train_params = _helper_attr("build_training_params")(
                self._config,
                _helper_attr("get_path_helper")(),
                data_config=data_cfg,
                device=self._config.get("training.device", "auto"),
            )
            guard_result = enforce_training_dataset_guard(
                data_cfg,
                train_params.get("epochs", 0),
                self._config,
            )
            if guard_result.applicable:
                self.log_line.emit(guard_result.summary, "INFO")
            epochs    = train_params["epochs"]
            batch     = train_params["batch"]
            device    = train_params["device"]
            amp       = train_params["amp"]
            workers   = train_params["workers"]
            cache_mode = _helper_attr('_normalize_training_cache')(self._config.get("training.cache", "disk"))
            cache_policy = _helper_attr('analyze_disk_cache_policy')(
                cache_mode,
                data_cfg,
                min_ready_ratio=float(self._config.get("training.cache_disk_min_ready_ratio", 0.95)),
                min_images_for_fallback=int(self._config.get("training.cache_disk_fallback_min_images", 5000)),
            )
            effective_cache_mode = cache_policy.effective_mode

            if _helper_attr('_is_windows_platform')():
                max_w = self._config.get("training.max_workers_windows", None)
                if max_w is not None and workers > int(max_w):
                    self.log_line.emit(
                        f"Windows 系统下 worker 数量被自动限制为 {max_w} (原配置为 {workers})，"
                        "以防止 WinError 1455 页面文件过小异常。", "WARN"
                    )
                    workers = int(max_w)

            if device == "auto":
                try:
                    import torch as _torch
                    device = "0" if _torch.cuda.device_count() > 0 else "cpu"
                    self.log_line.emit(f"自动设备检测: 使用 {device}", "INFO")
                except Exception as exc:
                    _helper_attr("logger").debug(f"TrainWorker auto device detection failed: {exc}", exc_info=True)
                    device = "cpu"
                    self.log_line.emit("设备检测失败，降级到 CPU 训练", "WARN")

            amp, amp_warning = _helper_attr('prepare_amp_for_training')(
                amp,
                project_root=Path(__file__).resolve().parents[3],
                probe_names=self._config.get("training.amp_probe_weights", _helper_attr('DEFAULT_AMP_PROBE_WEIGHTS')),
            )
            if amp_warning:
                self.log_line.emit(amp_warning, "WARN")

            if self._resume:
                model_path, resume_warning, resume_state = _helper_attr('resolve_resume_checkpoint')(model_path)
                if resume_warning:
                    self.log_line.emit(resume_warning, "WARN")
                if not resume_state.resumable:
                    raise RuntimeError(_helper_attr('format_non_resumable_reason')(resume_state))

            self.log_line.emit(f"加载模型: {model_path}", "INFO")
            family = _helper_attr('infer_model_family')(str(model_path))
            task_type = _helper_attr('infer_model_task_type')(str(model_path))
            if family in _helper_attr('LEGACY_YOLO_FAMILIES'):
                runtime = _helper_attr('discover_legacy_runtime')(family, config=self._config)
                if not runtime.can_train:
                    raise RuntimeError(runtime.describe())
                if task_type != "detect":
                    raise RuntimeError(
                        f"{runtime.display_name} legacy runtime 当前仅接入旧版目标检测训练链路，"
                        f"暂不支持 {task_type} 任务。"
                    )
                self.log_line.emit(
                    f"检测到 {runtime.display_name} 旧版权重，切换到 legacy runtime：{runtime.root_dir}",
                    "INFO",
                )
                training_name = str(self._config.get("training.name", model_path.stem) or model_path.stem)
                result = _helper_attr('run_legacy_training')(
                    runtime,
                    weights=str(model_path),
                    data=data_cfg,
                    imgsz=int(train_params["imgsz"]),
                    epochs=int(epochs),
                    batch=int(batch),
                    device=str(device),
                    resume=self._resume,
                    run_name=training_name,
                    workers=int(workers),
                    on_line=lambda line: self.new_line.emit(line + "\n"),
                    on_epoch=lambda current, total: self.epoch_done.emit(current, 0.0, 0.0),
                    stop_check=self._stop_flag.is_set,
                )
                self.log_line.emit("legacy 训练完成", "OK")
                sync_result = _helper_attr('sync_training_run_models')(result.save_dir)
                if sync_result.has_models:
                    joined_paths = "、".join(Path(path).name for path in sync_result.copied_rel_paths)
                    self.log_line.emit(f"训练权重已归档到统一模型目录: {joined_paths}", "OK")
                    self.artifacts_ready.emit(
                        {
                            "save_dir": sync_result.save_dir,
                            "primary_rel_path": sync_result.primary_rel_path,
                            "copied_rel_paths": list(sync_result.copied_rel_paths),
                        }
                    )
                return
            if family in _helper_attr('EXTERNAL_YOLO_FAMILIES'):
                runtime = _helper_attr('discover_ecosystem_runtime')(family, config=self._config)
                if not runtime.can_train:
                    raise RuntimeError(runtime.describe())
                if task_type != "detect":
                    raise RuntimeError(
                        f"{runtime.display_name} 外部生态当前仅接入 detect 训练桥接，"
                        f"暂不支持 {task_type} 任务。"
                    )
                self.log_line.emit(
                    f"检测到 {runtime.display_name} 外部生态权重，切换到 runtime bridge：{runtime.root_dir}",
                    "INFO",
                )
                training_name = str(self._config.get("training.name", model_path.stem) or model_path.stem)
                result = _helper_attr('run_ecosystem_training')(
                    runtime,
                    weights=str(model_path),
                    data=data_cfg,
                    imgsz=int(train_params["imgsz"]),
                    epochs=int(epochs),
                    batch=int(batch),
                    device=str(device),
                    resume=self._resume,
                    run_name=training_name,
                    workers=int(workers),
                    on_line=lambda line: self.new_line.emit(line + "\n"),
                    on_epoch=lambda current, total: self.epoch_done.emit(current, 0.0, 0.0),
                    stop_check=self._stop_flag.is_set,
                )
                self.log_line.emit("外部生态训练完成", "OK")
                sync_result = _helper_attr('sync_training_run_models')(result.save_dir)
                if sync_result.has_models:
                    joined_paths = "、".join(Path(path).name for path in sync_result.copied_rel_paths)
                    self.log_line.emit(f"训练权重已归档到统一模型目录: {joined_paths}", "OK")
                    self.artifacts_ready.emit(
                        {
                            "save_dir": sync_result.save_dir,
                            "primary_rel_path": sync_result.primary_rel_path,
                            "copied_rel_paths": list(sync_result.copied_rel_paths),
                        }
                    )
                return
            model, profile = _helper_attr('load_yolo_family_model')(str(model_path))
            if not profile.supports_train:
                raise RuntimeError(
                    f"当前模型家族 {profile.version}（{profile.task_label}）暂不支持统一训练入口"
                )

            total_epochs = int(epochs)
            total_batches = {"value": 0}
            stop_requested = {"value": False}

            def _trainer_owner(obj):
                owner = getattr(obj, "trainer", None)
                return owner if owner is not None else obj

            def _current_epoch(obj) -> int:
                owner = _trainer_owner(obj)
                try:
                    return int(getattr(owner, "epoch", 0)) + 1
                except Exception as exc:
                    _helper_attr("logger").debug(f"TrainWorker epoch snapshot failed: {exc}", exc_info=True)
                    return 1

            def _current_batch_index(obj) -> int:
                owner = _trainer_owner(obj)
                try:
                    raw = getattr(owner, "batch_i", -1)
                    if raw is None:
                        return 0
                    return int(raw) + 1
                except Exception as exc:
                    _helper_attr("logger").debug(f"TrainWorker batch index snapshot failed: {exc}", exc_info=True)
                    return 0

            def _loss_snapshot(trainer) -> float:
                trainer = _trainer_owner(trainer)
                tloss = getattr(trainer, "tloss", None)
                if tloss is not None:
                    try:
                        if hasattr(tloss, "mean"):
                            return float(tloss.mean())
                        if isinstance(tloss, (list, tuple)) and tloss:
                            return float(sum(float(v) for v in tloss) / len(tloss))
                    except Exception as exc:
                        _helper_attr("logger").debug(f"TrainWorker loss tensor snapshot failed: {exc}", exc_info=True)
                loss = getattr(trainer, "loss", None)
                if loss is None:
                    return 0.0
                try:
                    if hasattr(loss, "mean"):
                        return float(loss.mean())
                    return float(loss)
                except Exception as exc:
                    _helper_attr("logger").debug(f"TrainWorker loss snapshot failed: {exc}", exc_info=True)
                    return 0.0

            def _lr_snapshot(trainer) -> float:
                trainer = _trainer_owner(trainer)
                try:
                    return float(trainer.optimizer.param_groups[0]["lr"])
                except Exception as exc:
                    _helper_attr("logger").debug(f"TrainWorker lr snapshot failed: {exc}", exc_info=True)
                    return 0.0

            def _apply_stop_request(state_obj) -> bool:
                return apply_training_stop_request(
                    self._stop_flag.is_set,
                    stop_requested,
                    state_obj,
                )

            def on_pretrain_routine_end(trainer):
                try:
                    total_batches["value"] = int(len(trainer.train_loader))
                except Exception as exc:
                    _helper_attr("logger").debug(f"TrainWorker train loader size snapshot failed: {exc}", exc_info=True)
                    total_batches["value"] = 0
                self.log_line.emit(
                    "数据集扫描完成，准备进入正式训练。"
                    if total_batches["value"] <= 0
                    else f"数据集扫描完成，预计每轮约 {total_batches['value']} 个 batch。",
                    "INFO",
                )

            model.add_callback("on_pretrain_routine_end", on_pretrain_routine_end)

            def on_train_epoch_start(trainer):
                _apply_stop_request(trainer)
                self.batch_progress.emit(
                    _current_epoch(trainer),
                    total_epochs,
                    0,
                    total_batches["value"],
                    0.0,
                    _lr_snapshot(trainer),
                    "train",
                )

            def on_train_epoch_end(trainer):
                _apply_stop_request(trainer)
                ep   = _current_epoch(trainer)
                tl   = _loss_snapshot(trainer)
                metric_map = getattr(trainer, "metrics", {}) if hasattr(trainer, "metrics") else {}
                vl = float(
                    metric_map.get("val/box_loss")
                    or metric_map.get("val/cls_loss")
                    or metric_map.get("val/seg_loss")
                    or metric_map.get("val/pose_loss")
                    or metric_map.get("val/dfl_loss")
                    or metric_map.get("val/kobj_loss")
                    or metric_map.get("val/loss")
                    or 0.0
                )
                self.epoch_done.emit(ep, round(tl, 4), round(vl, 4))

            model.add_callback("on_train_epoch_start", on_train_epoch_start)
            model.add_callback("on_train_epoch_end", on_train_epoch_end)

            def on_train_batch_end(trainer):
                _apply_stop_request(trainer)
                current_batch = _current_batch_index(trainer)
                self.batch_progress.emit(
                    _current_epoch(trainer),
                    total_epochs,
                    current_batch,
                    total_batches["value"],
                    _loss_snapshot(trainer),
                    _lr_snapshot(trainer),
                    "train",
                )

            model.add_callback("on_train_batch_end", on_train_batch_end)

            def on_model_save(trainer):
                if not (stop_requested["value"] or self._stop_flag.is_set()):
                    return
                state = _helper_attr('preserve_resume_checkpoint')(getattr(trainer, "save_dir", None))
                if state.resumable:
                    self.log_line.emit(f"已保留可断点续训文件: {state.path}", "OK")
                else:
                    self.log_line.emit(
                        f"停止时未能保留可断点续训文件: {state.error or state.path}",
                        "WARN",
                    )

            model.add_callback("on_model_save", on_model_save)

            def on_val_start(trainer):
                _apply_stop_request(trainer)
                self.batch_progress.emit(
                    _current_epoch(trainer),
                    total_epochs,
                    _current_batch_index(trainer),
                    total_batches["value"],
                    _loss_snapshot(trainer),
                    _lr_snapshot(trainer),
                    "val",
                )

            model.add_callback("on_val_start", on_val_start)

            def on_fit_epoch_end(trainer):
                _apply_stop_request(trainer)
                self.batch_progress.emit(
                    _current_epoch(trainer),
                    total_epochs,
                    total_batches["value"],
                    total_batches["value"],
                    _loss_snapshot(trainer),
                    _lr_snapshot(trainer),
                    "epoch_end",
                )

            model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

            # ── 组装训练关键字参数（含增强超参）──────────────────────────
            train_params["amp"] = amp
            train_kwargs = _helper_attr('build_ultralytics_training_kwargs')(
                train_params,
                data_config=data_cfg,
                device=device,
                workers=workers,
                cache=effective_cache_mode,
                resume=self._resume,
                verbose=True,
            )

            # 透传增强参数到 ultralytics model.train()
            aug_key_map = {
                "mosaic":      "mosaic",
                "mixup":       "mixup",
                "copy_paste":  "copy_paste",
                "degrees":     "degrees",
                "translate":   "translate",
                "scale":       "scale",
                "shear":       "shear",
                "perspective": "perspective",
                "flipud":      "flipud",
                "fliplr":      "fliplr",
                "hsv_h":       "hsv_h",
                "hsv_s":       "hsv_s",
                "hsv_v":       "hsv_v",
            }
            for gui_key, yolo_key in aug_key_map.items():
                if gui_key in self._aug_params:
                    train_kwargs[yolo_key] = self._aug_params[gui_key]

            aug_summary = ", ".join(
                f"{k}={v:.3f}" for k, v in self._aug_params.items()
                if k in aug_key_map
            )
            if aug_summary:
                self.log_line.emit(f"在线增强参数: {aug_summary}", "INFO")

            if cache_policy.message:
                self.log_line.emit(
                    cache_policy.message,
                    "WARN" if cache_policy.fallback_applied else "INFO",
                )
            self.log_line.emit(
                f"训练缓存模式: {effective_cache_mode if effective_cache_mode else 'off'} | workers={workers}",
                "INFO",
            )

            self.log_line.emit("训练开始，日志实时转发中...", "OK")
            train_result = model.train(**train_kwargs)
            stopped = stop_requested["value"] or self._stop_flag.is_set()
            self.log_line.emit(
                "训练已按用户请求停止" if stopped else "训练完成！",
                "WARN" if stopped else "OK",
            )

            save_dir = getattr(train_result, "save_dir", None)
            if not save_dir:
                save_dir = getattr(getattr(model, "trainer", None), "save_dir", None)
            sync_result = _helper_attr('sync_training_run_models')(save_dir)
            if sync_result.has_models:
                joined_paths = "，".join(Path(path).name for path in sync_result.copied_rel_paths)
                self.log_line.emit(f"训练权重已归档到统一模型目录: {joined_paths}", "OK")
                self.artifacts_ready.emit(
                    {
                        "save_dir": sync_result.save_dir,
                        "primary_rel_path": sync_result.primary_rel_path,
                        "copied_rel_paths": list(sync_result.copied_rel_paths),
                    }
                )

        except AssertionError as exc:
            msg = str(exc)
            if "nothing to resume" in msg:
                friendly_msg = (
                    "断点续训失败：该模型（last.pt）已完成之前的全部训练轮次，无法继续恢复。"
                    "如果您希望在此模型基础上追加训练，请取消勾选【从断点继续训练】选项，"
                    "系统将其作为预训练权重开始新一轮训练。"
                )
                _helper_attr("logger").error(f"TrainWorker 断点续训异常: {friendly_msg}")
                self.error.emit(friendly_msg)
            else:
                _helper_attr("logger").error(f"TrainWorker 异常 (AssertionError): {exc}", exc_info=True)
                self.error.emit(msg)
        except Exception as exc:
            _helper_attr("logger").error(f"TrainWorker 异常: {exc}", exc_info=True)
            self.error.emit(str(exc))
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            try:
                capture.flush()
            except Exception as exc:
                _helper_attr("logger").debug(f"TrainWorker stdout capture flush failed: {exc}", exc_info=True)
            try:
                capture.close()
            except Exception as exc:
                _helper_attr("logger").debug(f"TrainWorker stdout capture close failed: {exc}", exc_info=True)
            self.finished.emit()
            self.thread().quit()


_ORIGINAL_TRAIN_WORKER_RUN = _TrainWorker.run


def _train_worker_run_v2(self: "_TrainWorker") -> None:
    old_stdout, old_stderr = sys.stdout, sys.stderr
    capture = _helper_attr('_StdoutCapture')(self.new_line, self.overwrite_line)
    sys.stdout = capture
    sys.stderr = capture
    try:
        if self._model_pt:
            model_path = Path(self._model_pt)
        else:
            from yolov8.utils.common.path import get_path_helper

            model_path = get_path_helper()._resolve_path(
                self._config.get_training_model_path(),
                create=False,
            )

        family = _helper_attr('infer_model_family')(str(model_path))
        if family not in _helper_attr('LEGACY_YOLO_FAMILIES'):
            return _ORIGINAL_TRAIN_WORKER_RUN(self)

        task_type = _helper_attr('infer_model_task_type')(str(model_path))
        runtime = _helper_attr('discover_legacy_runtime')(family, config=self._config)
        if not runtime.can_train:
            raise RuntimeError(runtime.describe())
        if not _helper_attr('legacy_task_bridge_ready')(
            family,
            task_type=task_type,
            runtime=runtime,
            model_path=str(model_path),
        ):
            raise RuntimeError(
                _helper_attr('build_legacy_bridge_reason')(
                    runtime,
                    task_type=task_type,
                    model_path=str(model_path),
                )
            )

        data_cfg = self._data_yaml
        train_params = _helper_attr("build_training_params")(
            self._config,
            _helper_attr("get_path_helper")(),
            data_config=data_cfg,
            device=self._config.get("training.device", "auto"),
        )
        epochs = train_params["epochs"]
        batch = train_params["batch"]
        device = train_params["device"]
        workers = train_params["workers"]
        if _helper_attr('_is_windows_platform')():
            max_w = self._config.get("training.max_workers_windows", None)
            if max_w is not None and workers > int(max_w):
                self.log_line.emit(
                    f"Windows 平台 worker 数量限制为 {max_w}（当前为 {workers}），以避免 WinError 1455 和 spawn EOFError 等稳定性问题。",
                    "WARN",
                )
                workers = int(max_w)

        if str(device).strip().lower() == "auto":
            try:
                import torch as _torch

                device = "0" if _torch.cuda.device_count() > 0 else "cpu"
                self.log_line.emit(f"自动设备检测：使用 {device}", "INFO")
            except Exception as exc:
                _helper_attr("logger").debug(f"TrainWorker legacy auto device detection failed: {exc}", exc_info=True)
                device = "cpu"
                self.log_line.emit("设备检测失败，降级到 CPU 训练", "WARN")

        self.log_line.emit(
            f"检测到 {runtime.display_name} {_helper_attr('task_type_to_label')(task_type)} 权重，切换到 legacy runtime：{runtime.root_dir}",
            "INFO",
        )
        training_name = str(self._config.get("training.name", model_path.stem) or model_path.stem)
        result = _helper_attr('run_legacy_training')(
            runtime,
            weights=str(model_path),
            data=data_cfg,
            imgsz=int(train_params["imgsz"]),
            epochs=int(epochs),
            batch=int(batch),
            device=str(device),
            resume=self._resume,
            run_name=training_name,
            workers=int(workers),
            on_line=lambda line: self.new_line.emit(line + "\n"),
            on_epoch=lambda current, total: self.epoch_done.emit(current, 0.0, 0.0),
            stop_check=self._stop_flag.is_set,
        )
        self.log_line.emit(f"legacy {_helper_attr('task_type_to_label')(task_type)} 训练完成", "OK")
        sync_result = _helper_attr('sync_training_run_models')(result.save_dir)
        if sync_result.has_models:
            joined_paths = "、".join(Path(path).name for path in sync_result.copied_rel_paths)
            self.log_line.emit(f"训练权重已归档到统一模型目录: {joined_paths}", "OK")
            self.artifacts_ready.emit(
                {
                    "save_dir": sync_result.save_dir,
                    "primary_rel_path": sync_result.primary_rel_path,
                    "copied_rel_paths": list(sync_result.copied_rel_paths),
                }
            )
        self.finished.emit()
    except Exception as exc:
        _helper_attr("logger").error(f"TrainWorker 错误: {exc}", exc_info=True)
        self.error.emit(str(exc))
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        try:
            capture.flush()
        except Exception as exc:
            _helper_attr("logger").debug(f"TrainWorker stdout capture flush failed: {exc}", exc_info=True)
        try:
            capture.close()
        except Exception as exc:
            _helper_attr("logger").debug(f"TrainWorker stdout capture close failed: {exc}", exc_info=True)


_TrainWorker.run = _train_worker_run_v2


__all__ = ["_TrainWorker"]
