#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Windows GUI 训练子进程入口。"""
from __future__ import annotations

import argparse
import errno
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolov8.utils.common.runtime_stdio import configure_utf8_standard_streams  # noqa: E402


configure_utf8_standard_streams()


def _emit_log(level: str, message: str) -> None:
    print(f"__CODEX_LOG__|{level}|{message}", flush=True)


def _emit_epoch(epoch: int, train_loss: float, val_loss: float) -> None:
    print(f"__CODEX_EPOCH__|{epoch}|{train_loss:.4f}|{val_loss:.4f}", flush=True)


def _emit_batch(
    epoch: int,
    total_epochs: int,
    batch: int,
    total_batches: int,
    loss: float,
    lr: float,
    stage: str,
) -> None:
    print(
        f"__CODEX_BATCH__|{epoch}|{total_epochs}|{batch}|{total_batches}|{loss:.4f}|{lr:.6f}|{stage}",
        flush=True,
    )


def _emit_artifacts(payload: dict) -> None:
    print(f"__CODEX_ARTIFACTS__|{json.dumps(payload, ensure_ascii=False)}", flush=True)


def _emit_error(message: str) -> None:
    print(f"__CODEX_ERROR__|{message}", flush=True)


def _emit_stopped() -> None:
    print("__CODEX_STOPPED__", flush=True)


def _emit_runtime(workers: int, cache_mode) -> None:
    cache_text = cache_mode if cache_mode else "off"
    print(f"__CODEX_RUNTIME__|{workers}|{cache_text}", flush=True)


def _metric_value(metrics: dict, *keys: str) -> float:
    for key in keys:
        value = metrics.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return 0.0


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_training_cache(value):
    if isinstance(value, bool):
        return "disk" if value else False
    text = str(value or "").strip().lower()
    if text in {"", "off", "false", "none", "0", "disabled"}:
        return False
    if text in {"disk", "ram"}:
        return text
    return "disk"


def _optional_path(value) -> Path | None:
    text = str(value or "").strip()
    return Path(text).expanduser() if text else None


def _require_explicit_model_file(model_path: Path) -> Path:
    if model_path.is_file():
        return model_path
    raise FileNotFoundError(
        errno.ENOENT,
        os.strerror(errno.ENOENT),
        str(model_path),
    )


def _callback_owner(state_obj):
    trainer = getattr(state_obj, "trainer", None)
    return trainer if trainer is not None else state_obj


def _callback_epoch(state_obj, progress: dict) -> int:
    owner = _callback_owner(state_obj)
    epoch = getattr(owner, "epoch", None)
    if epoch is None:
        return max(1, int(progress.get("epoch", 0) or 0))
    try:
        return int(epoch) + 1
    except (TypeError, ValueError):
        return max(1, int(progress.get("epoch", 0) or 0))


def _lr_snapshot(trainer) -> float:
    trainer = _callback_owner(trainer)
    try:
        return float(trainer.optimizer.param_groups[0]["lr"])
    except Exception:
        return 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", required=True)
    args = parser.parse_args()

    payload_path = Path(args.payload)
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    artifact_project_root = Path(
        str(payload.get("project_root", "") or PROJECT_ROOT)
    ).expanduser().resolve()
    _emit_log("INFO", "训练子进程已启动，正在初始化环境...")

    from yolov8.config.config_utils import GUIConfigManager
    from yolov8.core.train import (
        apply_training_stop_request,
        build_training_params,
        build_ultralytics_training_kwargs,
    )
    from yolov8.utils.common.path import get_path_helper
    from yolov8.utils.model_artifacts import sync_training_run_models
    from yolov8.utils.training_amp_guard import (
        DEFAULT_AMP_PROBE_WEIGHTS,
        prepare_amp_for_training,
    )
    from yolov8.utils.training_cache_policy import analyze_disk_cache_policy
    from yolov8.utils.training_dataset_guard import enforce_training_dataset_guard
    from yolov8.utils.training_resume_checkpoint import (
        format_non_resumable_reason,
        preserve_resume_checkpoint,
        resolve_resume_checkpoint,
    )
    from yolov8.utils.yolo_family_adapter import load_yolo_family_model

    config = GUIConfigManager()

    data_yaml = str(payload.get("data_yaml", "")).strip()
    model_pt = str(payload.get("model_pt", "")).strip()
    resume = bool(payload.get("resume", False))
    aug_params = dict(payload.get("aug_params", {}) or {})
    stop_flag_path = _optional_path(payload.get("stop_flag_path"))
    progress = {"running": False}

    try:
        _emit_log("INFO", "训练环境导入完成，正在准备训练参数...")

        if model_pt:
            model_path = Path(model_pt)
        else:
            model_path = Path(config.get_training_model_path())

        train_params = build_training_params(
            config,
            get_path_helper(),
            data_config=data_yaml,
            device=config.get("training.device", "auto"),
        )
        guard_result = enforce_training_dataset_guard(
            data_yaml,
            train_params.get("epochs", 0),
            config,
        )
        if guard_result.applicable:
            _emit_log("INFO", guard_result.summary)
        epochs = int(train_params["epochs"])
        device = train_params["device"]
        amp = bool(train_params["amp"])
        workers = int(train_params["workers"])
        cache_mode = _normalize_training_cache(config.get("training.cache", "disk"))
        cache_policy = analyze_disk_cache_policy(
            cache_mode,
            data_yaml,
            min_ready_ratio=float(config.get("training.cache_disk_min_ready_ratio", 0.95)),
            min_images_for_fallback=int(config.get("training.cache_disk_fallback_min_images", 5000)),
        )
        effective_cache_mode = cache_policy.effective_mode

        if sys.platform == "win32":
            max_workers = config.get("training.max_workers_windows", None)
            if max_workers is not None and workers > int(max_workers):
                _emit_log(
                    "WARN",
                    f"Windows 系统下 worker 数量被自动限制为 {max_workers} (原配置为 {workers})，以提升 GUI 稳定性。",
                )
                workers = int(max_workers)

        if str(device).strip().lower() == "auto":
            try:
                import torch

                device = "0" if torch.cuda.device_count() > 0 else "cpu"
                _emit_log("INFO", f"自动设备检测：使用 {device}")
            except Exception:
                device = "cpu"
                _emit_log("WARN", "设备检测失败，已降级到 CPU 训练")

        amp, amp_warning = prepare_amp_for_training(
            amp,
            project_root=PROJECT_ROOT,
            probe_names=config.get("training.amp_probe_weights", DEFAULT_AMP_PROBE_WEIGHTS),
        )
        if amp_warning:
            _emit_log("WARN", amp_warning)

        if resume:
            model_path, resume_warning, resume_state = resolve_resume_checkpoint(model_path)
            if resume_warning:
                _emit_log("WARN", resume_warning)
            if not resume_state.resumable:
                raise RuntimeError(format_non_resumable_reason(resume_state))

        if model_pt:
            model_path = _require_explicit_model_file(model_path)
        _emit_log("INFO", f"加载模型元信息: {model_path}")
        model, profile = load_yolo_family_model(str(model_path))
        if not profile.supports_train:
            raise RuntimeError(f"{profile.version}（{profile.task_label}）当前不支持统一训练入口。")
        _emit_runtime(int(workers), effective_cache_mode)
        if cache_policy.message:
            _emit_log("WARN" if cache_policy.fallback_applied else "INFO", cache_policy.message)
        _emit_log(
            "INFO",
            f"训练缓存模式: {effective_cache_mode if effective_cache_mode else 'off'} | workers={workers}",
        )

        progress = {
            "batch": 0,
            "total_batches": 0,
            "epochs": epochs,
            "epoch": 0,
            "last_progress_ts": time.time(),
            "running": True,
        }
        stop_requested = {"value": False}

        def _should_stop() -> bool:
            return stop_flag_path is not None and stop_flag_path.exists()

        def _apply_stop_request(state_obj) -> bool:
            return apply_training_stop_request(_should_stop, stop_requested, state_obj)

        def _start_progress_watchdog() -> None:
            def _watchdog():
                warned_first_batch = False
                while progress["running"] and not _should_stop():
                    time.sleep(10)
                    if not progress["running"]:
                        break
                    idle_for = time.time() - progress["last_progress_ts"]
                    total_batches = progress["total_batches"]
                    current_batch = progress["batch"]
                    current_epoch = progress["epoch"]
                    if current_epoch <= 0:
                        continue
                    if current_batch == 0 and idle_for >= 10 and not warned_first_batch:
                        warned_first_batch = True
                        _emit_log(
                            "INFO",
                            f"第 {current_epoch}/{progress['epochs']} 轮正在准备首个 batch，"
                            "首次磁盘读取、图片解码和数据增强可能会比较慢，请稍候。",
                        )
                        continue
                    if idle_for >= 20 and current_batch > 0:
                        if total_batches > 0:
                            _emit_log(
                                "INFO",
                                f"第 {current_epoch}/{progress['epochs']} 轮仍在处理 batch {current_batch}/{total_batches}，"
                                "当前可能在执行前向/反向传播或大图增强。",
                            )
                        else:
                            _emit_log(
                                "INFO",
                                f"第 {current_epoch}/{progress['epochs']} 轮仍在处理 batch {current_batch}，"
                                "当前可能在执行前向/反向传播或大图增强。",
                            )
                    warned_first_batch = warned_first_batch and current_batch == 0

            thread = threading.Thread(target=_watchdog, name="train-progress-watchdog", daemon=True)
            thread.start()

        def _loss_snapshot(trainer) -> float:
            trainer = _callback_owner(trainer)
            tloss = getattr(trainer, "tloss", None)
            if tloss is not None:
                try:
                    if hasattr(tloss, "mean"):
                        return float(tloss.mean())
                    if isinstance(tloss, (list, tuple)) and tloss:
                        return float(sum(float(v) for v in tloss) / len(tloss))
                except (TypeError, ValueError) as exc:
                    _emit_log("DEBUG", f"Unable to derive current training loss from tloss: {exc}")
            return _safe_float(getattr(trainer, "loss", 0.0), 0.0)

        def on_pretrain_routine_end(trainer):
            try:
                progress["total_batches"] = int(len(trainer.train_loader))
            except Exception:
                progress["total_batches"] = 0
            total_batches = progress["total_batches"]
            if total_batches > 0:
                _emit_log("INFO", f"数据集扫描完成，预计每轮约 {total_batches} 个 batch。")
            else:
                _emit_log("INFO", "数据集扫描完成，准备进入正式训练。")

        def on_train_start(trainer):
            _apply_stop_request(trainer)
            total_batches = progress["total_batches"]
            progress["last_progress_ts"] = time.time()
            _emit_log(
                "INFO",
                f"训练器初始化完成：计划训练 {progress['epochs']} 轮，"
                + (f"每轮约 {total_batches} 个 batch。" if total_batches > 0 else "batch 数正在统计中。"),
            )

        def on_train_epoch_start(trainer):
            _apply_stop_request(trainer)
            current_epoch = _callback_epoch(trainer, progress)
            progress["epoch"] = current_epoch
            progress["batch"] = 0
            progress["last_progress_ts"] = time.time()
            _emit_batch(
                current_epoch,
                progress["epochs"],
                0,
                progress["total_batches"],
                0.0,
                _lr_snapshot(trainer),
                "train",
            )
            _emit_log("INFO", f"第 {current_epoch}/{progress['epochs']} 轮开始...")

        def on_train_batch_start(trainer):
            _apply_stop_request(trainer)
            progress["last_progress_ts"] = time.time()
            total_batches = progress["total_batches"]
            upcoming_batch = progress["batch"] + 1
            current_epoch = _callback_epoch(trainer, progress)
            if upcoming_batch <= 3:
                if total_batches > 0:
                    _emit_log(
                        "INFO",
                        f"第 {current_epoch}/{progress['epochs']} 轮正在进入 batch {upcoming_batch}/{total_batches}...",
                    )
                else:
                    _emit_log(
                        "INFO",
                        f"第 {current_epoch}/{progress['epochs']} 轮正在进入 batch {upcoming_batch}...",
                    )

        def on_val_start(trainer):
            _apply_stop_request(trainer)
            current_epoch = _callback_epoch(trainer, progress)
            _emit_batch(
                current_epoch,
                progress["epochs"],
                progress["batch"],
                progress["total_batches"],
                _loss_snapshot(trainer),
                _lr_snapshot(trainer),
                "val",
            )
            _emit_log("INFO", f"第 {current_epoch}/{progress['epochs']} 轮训练批次结束，正在验证...")

        def on_train_epoch_end(trainer):
            _apply_stop_request(trainer)
            current_epoch = _callback_epoch(trainer, progress)
            metrics = getattr(trainer, "metrics", {}) if hasattr(trainer, "metrics") else {}
            train_loss = _loss_snapshot(trainer)
            val_loss = _metric_value(
                metrics,
                "val/box_loss",
                "val/cls_loss",
                "val/seg_loss",
                "val/pose_loss",
                "val/dfl_loss",
                "val/kobj_loss",
                "val/loss",
            )
            _emit_epoch(current_epoch, train_loss, val_loss)
            progress["last_progress_ts"] = time.time()
            metric_primary = _metric_value(metrics, "metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/accuracy_top1")
            if metric_primary > 0:
                _emit_log(
                    "INFO",
                    f"第 {current_epoch}/{progress['epochs']} 轮完成：train_loss={train_loss:.4f}，"
                    f"val_loss={val_loss:.4f}，主指标={metric_primary:.4f}",
                )
            else:
                _emit_log(
                    "INFO",
                    f"第 {current_epoch}/{progress['epochs']} 轮完成：train_loss={train_loss:.4f}，val_loss={val_loss:.4f}",
                )

        def on_train_batch_end(trainer):
            _apply_stop_request(trainer)
            progress["batch"] += 1
            progress["last_progress_ts"] = time.time()
            total_batches = progress["total_batches"]
            current_batch = progress["batch"]
            current_epoch = _callback_epoch(trainer, progress)
            batch_loss = _loss_snapshot(trainer)
            lr = _lr_snapshot(trainer)
            _emit_batch(
                current_epoch,
                progress["epochs"],
                current_batch,
                total_batches,
                batch_loss,
                lr,
                "train",
            )
            interval = max(1, total_batches // 50) if total_batches > 0 else 20
            if (
                current_batch <= 5
                or (total_batches > 0 and current_batch == total_batches)
                or current_batch % interval == 0
            ):
                if total_batches > 0:
                    _emit_log(
                        "INFO",
                        f"第 {current_epoch}/{progress['epochs']} 轮进度：batch {current_batch}/{total_batches}，"
                        f"loss≈{batch_loss:.4f}，lr={lr:.6f}",
                    )
                else:
                    _emit_log(
                        "INFO",
                        f"第 {current_epoch}/{progress['epochs']} 轮进度：batch {current_batch}，"
                        f"loss≈{batch_loss:.4f}，lr={lr:.6f}",
                    )

        def on_fit_epoch_end(trainer):
            _apply_stop_request(trainer)
            progress["last_progress_ts"] = time.time()
            current_epoch = _callback_epoch(trainer, progress)
            metrics = getattr(trainer, "metrics", {}) if hasattr(trainer, "metrics") else {}
            train_loss = _loss_snapshot(trainer)
            val_loss = _metric_value(
                metrics,
                "val/box_loss",
                "val/cls_loss",
                "val/seg_loss",
                "val/pose_loss",
                "val/dfl_loss",
                "val/kobj_loss",
                "val/loss",
            )
            metric_primary = _metric_value(
                metrics,
                "metrics/mAP50(B)",
                "metrics/mAP50-95(B)",
                "metrics/accuracy_top1",
                "metrics/mAP50(M)",
                "metrics/mAP50-95(M)",
            )
            suffix = f"，主指标={metric_primary:.4f}" if metric_primary > 0 else ""
            _emit_batch(
                current_epoch,
                progress["epochs"],
                progress["total_batches"],
                progress["total_batches"],
                train_loss,
                _lr_snapshot(trainer),
                "epoch_end",
            )
            _emit_log(
                "INFO",
                f"第 {current_epoch}/{progress['epochs']} 轮验证完成：train_loss={train_loss:.4f}，"
                f"val_loss={val_loss:.4f}{suffix}",
            )

        model.add_callback("on_pretrain_routine_end", on_pretrain_routine_end)
        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_train_epoch_start", on_train_epoch_start)
        model.add_callback("on_train_batch_start", on_train_batch_start)
        model.add_callback("on_val_start", on_val_start)
        model.add_callback("on_train_epoch_end", on_train_epoch_end)
        model.add_callback("on_train_batch_end", on_train_batch_end)

        def on_model_save(trainer):
            if not (stop_requested["value"] or _should_stop()):
                return
            state = preserve_resume_checkpoint(getattr(trainer, "save_dir", None))
            if state.resumable:
                _emit_log("OK", f"已保留可断点续训文件: {state.path}")
            else:
                _emit_log("WARN", f"停止时未能保留可断点续训文件: {state.error or state.path}")

        model.add_callback("on_model_save", on_model_save)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        _start_progress_watchdog()

        train_params["amp"] = amp
        train_kwargs = build_ultralytics_training_kwargs(
            train_params,
            data_config=data_yaml,
            device=device,
            workers=workers,
            cache=effective_cache_mode,
            resume=resume,
            verbose=True,
        )
        for key in (
            "mosaic",
            "mixup",
            "copy_paste",
            "fliplr",
            "flipud",
            "degrees",
            "translate",
            "scale",
            "shear",
            "perspective",
            "hsv_h",
            "hsv_s",
            "hsv_v",
        ):
            if key in aug_params:
                train_kwargs[key] = aug_params[key]

        aug_summary = ", ".join(
            f"{key}={value:.3f}"
            for key, value in aug_params.items()
            if isinstance(value, (int, float))
        )
        _emit_log("INFO", f"加载模型: {model_path}")
        if aug_summary:
            _emit_log("INFO", f"在线增强参数: {aug_summary}")
        _emit_log("INFO", "正在启动 Ultralytics 训练器，首次扫描大型数据集时可能会在 0/100 停留一段时间。")
        _emit_log("OK", "训练开始，日志实时转发中...")

        train_result = model.train(**train_kwargs)
        progress["running"] = False
        stopped = stop_requested["value"] or _should_stop()
        if stopped:
            _emit_stopped()
            _emit_log("WARN", "训练已按用户请求停止")
        else:
            _emit_log("OK", "训练完成")

        save_dir = getattr(train_result, "save_dir", None)
        if not save_dir:
            save_dir = getattr(getattr(model, "trainer", None), "save_dir", None)
        sync_result = sync_training_run_models(
            save_dir,
            project_root=artifact_project_root,
        )
        if sync_result.has_models:
            _emit_artifacts(
                {
                    "save_dir": sync_result.save_dir,
                    "primary_rel_path": sync_result.primary_rel_path,
                    "copied_rel_paths": list(sync_result.copied_rel_paths),
                }
            )
        return 0
    except Exception as exc:
        progress["running"] = False
        traceback.print_exc()
        _emit_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
