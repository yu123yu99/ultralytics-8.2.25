"""Canonical YOLO trainer used by the CLI and desktop application."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from yolov8.core.interfaces import AbstractTrainer
from yolov8.core.trainer_utils import (
    get_config_value,
    record_training_failure,
    record_training_start,
    record_training_success,
    setup_distributed,
    setup_performance_predictor,
    setup_training_monitor,
    update_training_stats,
)
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.dataset_registry import resolve_active_dataset_config
from yolov8.utils.model_loader import load_yolo_module_with_retry
from yolov8.utils.path import get_path_helper
from yolov8.utils.training_dataset_guard import (
    TrainingDatasetGuardSettings,
    enforce_training_dataset_guard,
)


class YOLOTrainer(AbstractTrainer):
    """Resolve unified training configuration and invoke the YOLO runtime."""

    def __init__(self, config_manager: Any) -> None:
        self.config = config_manager
        self.logger = get_logger(__name__)
        self.path_helper = get_path_helper()
        self.model = None
        self.model_path = ""
        self.train_params: dict[str, Any] = {}
        self.performance_predictor = None
        self._is_stopped = False

    def _resolve_model_path(self, cfg: Any) -> str:
        configured_model = get_config_value(
            cfg,
            "training.model_path",
            default=get_config_value(
                cfg,
                "model.weights_path",
                default=get_config_value(cfg, "model.paths.train"),
            ),
        )
        configured_model = str(
            configured_model or self.path_helper.get_model_path("train")
        )
        configured_path = Path(configured_model)

        if configured_path.is_absolute():
            return str(configured_path)
        if hasattr(self.path_helper, "resolve_model_path"):
            resolved_path = Path(
                self.path_helper.resolve_model_path(configured_model)
            )
        else:
            resolved_path = configured_path
        if resolved_path.exists():
            return str(resolved_path)
        if hasattr(self.path_helper, "get_model_dir"):
            candidate = Path(self.path_helper.get_model_dir()) / configured_path.name
            if candidate.exists():
                return str(candidate)
        return str(resolved_path)

    def _resolve_data_config(self, cfg: Any) -> str:
        active_dataset = resolve_active_dataset_config(config=cfg)
        if active_dataset:
            return active_dataset
        data_config = get_config_value(
            cfg,
            "training.data_config",
            default=get_config_value(
                cfg,
                "data.dataset_path",
                default=get_config_value(
                    cfg,
                    "paths.data_config",
                    default=get_config_value(cfg, "dataset.config"),
                ),
            ),
        )
        if data_config:
            return str(data_config)
        return str(self.path_helper.get_dataset_config())

    def _resolve_project_dir(self, cfg: Any) -> str:
        project_dir = get_config_value(
            cfg,
            "training.project",
            default=get_config_value(cfg, "model.export_dir", default=None),
        )
        if project_dir:
            return self._normalize_project_dir(project_dir)
        return self._normalize_project_dir(
            self.path_helper.get_train_output_dir()
        )

    def _normalize_project_dir(self, project_dir: Any) -> str:
        project_path = Path(str(project_dir)).expanduser()
        if project_path.is_absolute():
            return str(project_path.resolve())

        base_dir = getattr(
            self.path_helper,
            "project_root",
            getattr(self.path_helper, "base_dir", Path.cwd()),
        )
        return str((Path(base_dir) / project_path).resolve())

    def setup(self, config: Any = None) -> None:
        cfg = config or self.config
        self.logger.info("Initializing YOLO trainer environment...")

        _, yolo_cls = load_yolo_module_with_retry(logger=self.logger)
        if yolo_cls is None:
            raise RuntimeError("Failed to load Ultralytics YOLO module.")

        self.model_path = self._resolve_model_path(cfg)
        self.logger.info("Loading base model from: %s", self.model_path)
        self.model = yolo_cls(self.model_path)

        _distributed, device = setup_distributed(cfg, self.logger)
        self.train_params = {
            "data": self._resolve_data_config(cfg),
            "epochs": get_config_value(cfg, "training.epochs"),
            "batch": get_config_value(
                cfg,
                "training.batch_size",
                default=get_config_value(cfg, "training.batch"),
            ),
            "imgsz": get_config_value(cfg, "training.imgsz"),
            "device": device,
            "optimizer": get_config_value(cfg, "training.optimizer"),
            "lr0": get_config_value(
                cfg,
                "training.learning_rate",
                default=get_config_value(cfg, "training.lr0"),
            ),
            "amp": get_config_value(cfg, "training.amp"),
            "resume": get_config_value(cfg, "training.resume"),
            "project": self._resolve_project_dir(cfg),
            "name": get_config_value(cfg, "training.name"),
            "save": get_config_value(cfg, "training.save"),
            "exist_ok": True,
        }

        monitor = setup_training_monitor(cfg, self.logger, self.path_helper)
        if monitor and hasattr(self.model, "add_callback"):
            from yolov8.utils.training_callbacks import (
                create_training_monitor_callback,
            )

            callback = create_training_monitor_callback(monitor, self.logger)
            self.model.add_callback(
                "on_train_epoch_end",
                callback.on_train_epoch_end,
            )
        self.performance_predictor = setup_performance_predictor(
            cfg,
            self.logger,
            self.train_params["data"],
            self.model_path,
            self.train_params,
        )

    def run(self) -> Any:
        return self.train()

    def _guard_training_request(self, overrides: dict[str, Any]) -> None:
        if not TrainingDatasetGuardSettings.from_config(self.config).enabled:
            return

        data_config = overrides.get("data")
        if data_config is None:
            data_config = self.train_params.get("data")
        if data_config is None:
            data_config = self._resolve_data_config(self.config)

        epochs = overrides.get("epochs")
        if epochs is None:
            epochs = self.train_params.get("epochs")
        guard_result = enforce_training_dataset_guard(
            data_config,
            epochs,
            self.config,
        )
        if guard_result.applicable:
            self.logger.info(guard_result.summary)

    def train(self, **kwargs: Any) -> Any:
        self._guard_training_request(kwargs)
        if self.model is None:
            self.setup()
        params = self.train_params.copy()
        params.update(kwargs)
        if params.get("project"):
            params["project"] = self._normalize_project_dir(params["project"])
        if self.performance_predictor is not None:
            try:
                self.performance_predictor.restart_training_run(
                    epochs=params.get("epochs"),
                    batch_size=params.get("batch"),
                    input_size=params.get("imgsz"),
                    device=params.get("device"),
                )
            except Exception as exc:
                self.logger.warning(
                    "Failed to refresh performance prediction context: %s",
                    exc,
                )
        self.logger.info("Starting training with params: %s", params)
        record_training_start()
        training_start = time.time()
        try:
            results = self.model.train(**params)
        except KeyboardInterrupt:
            record_training_failure()
            self.logger.warning(
                "Training interrupted; latest checkpoint should be preserved."
            )
            raise
        except Exception:
            record_training_failure()
            raise

        record_training_success()
        training_time = time.time() - training_start
        update_training_stats(training_time, params, results)
        if self.performance_predictor is not None:
            try:
                self.performance_predictor.complete_training_run(
                    training_time,
                    batch_size=params.get("batch"),
                    epochs=params.get("epochs"),
                    input_size=params.get("imgsz"),
                    device=params.get("device"),
                )
            except Exception as exc:
                self.logger.warning(
                    "Failed to persist performance prediction history: %s",
                    exc,
                )
        self.logger.info("Training completed successfully.")
        return results

    def resume(self, checkpoint_path: str) -> Any:
        self.logger.info("Resuming training from checkpoint: %s", checkpoint_path)
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        _, yolo_cls = load_yolo_module_with_retry(logger=self.logger)
        if yolo_cls is None:
            raise RuntimeError("Failed to load Ultralytics YOLO module.")
        self.model = yolo_cls(checkpoint_path)
        self.model_path = checkpoint_path
        return self.train(resume=True)

    def stop(self) -> None:
        self.logger.info("Stopping training...")
        self._is_stopped = True
        if self.model is not None:
            stop_hook = getattr(self.model, "stop", None)
            if callable(stop_hook):
                stop_hook()


__all__ = ["YOLOTrainer"]
