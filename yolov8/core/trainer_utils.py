# -*- coding: utf-8 -*-
"""
Training utilities and helper functions.
Contains statistics management, config access helpers, and component setup functions.
"""
import os
import logging
from enum import Enum
from typing import Any, Dict

logger = logging.getLogger(__name__)

# --- Configuration Helpers ---


def get_config_value(config_obj: Any, path: str, default: Any = None) -> Any:
    """
    Safely retrieve a configuration value from a config object.
    Supports ConfigManager, SystemConfig, and dicts.
    """
    try:
        # Check for ConfigManager-like interface (get method)
        if hasattr(config_obj, "get") and callable(getattr(config_obj, "get", None)):
            if not isinstance(config_obj, dict):
                value = config_obj.get(path, default)
                if isinstance(value, Enum):
                    return value.value
                return value

        # Check for dict interface
        if isinstance(config_obj, dict):
            value = config_obj.get(path, default)
            if isinstance(value, Enum):
                return value.value
            return value

        # Dot-notation traversal for objects
        parts = path.split(".")
        current = config_obj
        for part in parts:
            if hasattr(current, part):
                current = getattr(current, part)
            elif isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return default

        if isinstance(current, Enum):
            return current.value
        return current
    except (AttributeError, KeyError, TypeError):
        return default


# --- Statistics Management ---

_training_stats = {
    "total_trainings": 0,
    "successful_trainings": 0,
    "failed_trainings": 0,
    "total_training_time": 0.0,
    "total_epochs": 0,
    "best_map50": 0.0,
    "best_map50_95": 0.0,
    "models_trained": [],
}


def get_training_statistics() -> Dict[str, Any]:
    return {
        "total_trainings": _training_stats["total_trainings"],
        "successful_trainings": _training_stats["successful_trainings"],
        "failed_trainings": _training_stats["failed_trainings"],
        "success_rate": (
            (_training_stats["successful_trainings"] / _training_stats["total_trainings"])
            if _training_stats["total_trainings"] > 0
            else 0.0
        ),
        "total_training_time": _training_stats["total_training_time"],
        "average_training_time": (
            (_training_stats["total_training_time"] / _training_stats["total_trainings"])
            if _training_stats["total_trainings"] > 0
            else 0.0
        ),
        "total_epochs": _training_stats["total_epochs"],
        "best_map50": _training_stats["best_map50"],
        "best_map50_95": _training_stats["best_map50_95"],
        "models_trained_count": len(_training_stats["models_trained"]),
    }


def reset_training_statistics():
    _training_stats.update(
        {
            "total_trainings": 0,
            "successful_trainings": 0,
            "failed_trainings": 0,
            "total_training_time": 0.0,
            "total_epochs": 0,
            "best_map50": 0.0,
            "best_map50_95": 0.0,
            "models_trained": [],
        }
    )


def record_training_start():
    _training_stats["total_trainings"] += 1


def record_training_success():
    _training_stats["successful_trainings"] += 1


def record_training_failure():
    _training_stats["failed_trainings"] += 1


def update_training_stats(training_time: float, train_params: Dict, results: Any):
    _training_stats["total_training_time"] += training_time
    if "epochs" in train_params:
        _training_stats["total_epochs"] += train_params["epochs"]

    if results and hasattr(results, "results_dict"):
        metrics = results.results_dict
        if "metrics/mAP50(B)" in metrics:
            map50 = metrics["metrics/mAP50(B)"]
            if map50 > _training_stats["best_map50"]:
                _training_stats["best_map50"] = map50
        if "metrics/mAP50-95(B)" in metrics:
            map50_95 = metrics["metrics/mAP50-95(B)"]
            if map50_95 > _training_stats["best_map50_95"]:
                _training_stats["best_map50_95"] = map50_95

    _training_stats["models_trained"].append(
        {
            "training_time": training_time,
            "epochs": train_params.get("epochs", 0),
            "best_map50": _training_stats["best_map50"],
            "best_map50_95": _training_stats["best_map50_95"],
        }
    )


# --- Component Setup Helpers ---


def setup_training_monitor(config, logger, path_helper):
    if get_config_value(config, "training.monitor.enabled", default=True):
        try:
            from yolov8.utils.training_monitor import create_training_monitor

            monitor_save_dir = str(
                path_helper.get_train_output_dir() / get_config_value(config, "training.name", default="train")
            )
            monitor = create_training_monitor(logger=logger, save_dir=monitor_save_dir)
            monitor.start_training(get_config_value(config, "training.epochs", default=200))
            logger.info("✓ Training monitor enabled")
            return monitor
        except Exception as e:
            logger.warning(f"Failed to setup training monitor: {e}")
    return None


def setup_performance_tracker(config, logger, model_path):
    if get_config_value(config, "performance_tracking.enabled", default=False):
        try:
            from yolov8.utils.model_performance_tracker import ModelPerformanceTracker

            history_file = get_config_value(config, "performance_tracking.history_file", default=None)
            tracker = ModelPerformanceTracker(
                model_path=model_path,
                history_file=history_file,
                alert_threshold=get_config_value(config, "performance_tracking.alert_threshold", default=0.05),
                logger=logger,
            )
            logger.info("✓ Performance tracker enabled")
            return tracker
        except Exception as e:
            logger.warning(f"Failed to setup performance tracker: {e}")
    return None


def setup_experiment_manager(config, logger):
    if get_config_value(config, "experiment.enabled", default=False):
        try:
            from yolov8.utils.experiment_manager import create_experiment_manager

            experiments_dir = get_config_value(config, "experiments.manager_dir", default=None)
            manager = create_experiment_manager(experiments_dir=experiments_dir, logger=logger)
            return manager
        except Exception as e:
            logger.warning(f"Failed to setup experiment manager: {e}")
    return None


def create_experiment_record(manager, config, logger):
    try:
        experiment_name = get_config_value(
            config, "experiment.name", default=f"train_{get_config_value(config, 'training.name', 'train')}"
        )
        description = get_config_value(config, "experiment.description", default="")
        hyperparameters = {
            "epochs": get_config_value(config, "training.epochs", default=200),
            "batch": get_config_value(config, "training.batch", default=16),
            "lr0": get_config_value(config, "training.lr0", default=0.01),
            "optimizer": get_config_value(config, "training.optimizer", default="SGD"),
            "device": get_config_value(
                config,
                "training.device",
                default=get_config_value(config, "prediction.device", default="auto"),
            ),
        }
        tags = get_config_value(config, "experiment.tags", default=[])

        eid = manager.create_experiment(
            name=experiment_name, description=description, hyperparameters=hyperparameters, tags=tags
        )
        logger.info(f"✓ Experiment record created: {eid}")
        return eid
    except Exception as e:
        logger.warning(f"Failed to create experiment record: {e}")
        return None


def setup_tensorboard(config, logger, path_helper):
    if get_config_value(config, "training.tensorboard.enabled", default=False):
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_dir = str(
                path_helper.get_train_output_dir()
                / get_config_value(config, "training.name", default="train")
                / "tensorboard"
            )
            os.makedirs(tb_dir, exist_ok=True)
            writer = SummaryWriter(tb_dir)
            logger.info(f"✓ TensorBoard enabled: {tb_dir}")
            return writer
        except ImportError:
            logger.warning("TensorBoard not installed (pip install tensorboard)")
    return None


def setup_progress_recorder(config, logger, path_helper):
    if get_config_value(config, "training.progress_recording.enabled", default=True):
        try:
            from yolov8.utils.training_progress import TrainingProgressRecorder

            default_path = str(
                path_helper.get_train_output_dir()
                / get_config_value(config, "training.name", default="train")
                / "training_progress.json"
            )
            progress_file = get_config_value(config, "training.progress_recording.file", default=default_path)
            recorder = TrainingProgressRecorder(progress_file)
            logger.info(f"✓ Progress recorder enabled: {progress_file}")
            return recorder
        except Exception as e:
            logger.warning(f"Failed to setup progress recorder: {e}")
    return None


def setup_crash_recovery(config, logger, path_helper, checkpoint_dir):
    if get_config_value(config, "training.crash_recovery.enabled", default=False):
        try:
            from yolov8.utils.crash_recovery import create_crash_recovery_manager

            default_pid = str(
                path_helper.get_train_output_dir()
                / get_config_value(config, "training.name", default="train")
                / "training.pid"
            )
            pid_file = get_config_value(config, "training.crash_recovery.pid_file", default=default_pid)

            manager = create_crash_recovery_manager(
                checkpoint_dir=checkpoint_dir, training_pid_file=pid_file, logger=logger
            )
            manager.register_training_process(os.getpid())
            logger.info("✓ Crash recovery enabled")
            return manager
        except Exception as e:
            logger.warning(f"Failed to setup crash recovery: {e}")
    return None


def setup_auto_retry(config, logger):
    if get_config_value(config, "training.auto_retry.enabled", default=False):
        try:
            from yolov8.utils.training_auto_retry import create_training_auto_retry

            retry_config = get_config_value(config, "training.auto_retry", default={})
            retry = create_training_auto_retry(
                max_retries=retry_config.get("max_retries", 3),
                strategy=retry_config.get("strategy", "exponential"),
                initial_delay=retry_config.get("initial_delay", 5.0),
                logger=logger,
            )
            logger.info("✓ Auto-retry enabled")
            return retry
        except Exception as exc:
            logger.warning(f"Failed to setup auto-retry: {exc}")
    return None


def setup_distributed(config, logger):
    if get_config_value(config, "training.distributed.enabled", default=False):
        try:
            from yolov8.utils.distributed_training import get_distributed_manager

            dist_manager = get_distributed_manager(logger)
            num_gpus = get_config_value(config, "training.distributed.num_gpus", default=None)

            if num_gpus is None:
                available = dist_manager.detect_available_gpus()
                num_gpus = len(available)
                logger.info(f"Detected {num_gpus} GPUs")

            if num_gpus > 1:
                logger.info(f"Distributed training enabled ({num_gpus} GPUs)")
                return True, list(range(num_gpus))
            else:
                logger.warning("Not enough GPUs for distributed training")
        except Exception as e:
            logger.warning(f"Distributed setup failed: {e}")

    # ✅ 获取设备配置，并处理 'auto' 和 CUDA 不可用的情况
    device_config = get_config_value(config, "training.device", default="auto")

    # ✅ 如果设备是 'auto'，自动检测 CUDA 是否可用
    if device_config == "auto" or device_config == "Auto":
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                device = 0  # 使用第一个 GPU
                logger.info(f"自动检测到 CUDA 可用，使用设备: {device}")
            else:
                device = "cpu"
                logger.warning(
                    f"CUDA 不可用（torch.cuda.is_available()={torch.cuda.is_available()}, device_count={torch.cuda.device_count() if hasattr(torch.cuda, 'device_count') else 0}），回退到 CPU"
                )
        except Exception as e:
            logger.warning(f"检测 CUDA 时出错: {e}，回退到 CPU")
            device = "cpu"
    else:
        device = device_config
        # ✅ 如果指定了 CUDA 设备但 CUDA 不可用，回退到 CPU
        if isinstance(device, int) or (isinstance(device, str) and device.isdigit()):
            try:
                import torch

                if not torch.cuda.is_available():
                    logger.warning(f"指定了 CUDA 设备 {device}，但 CUDA 不可用，回退到 CPU")
                    device = "cpu"
            except Exception:
                device = "cpu"

    return False, device


def setup_performance_predictor(config, logger, data_config, model_path, train_params):
    if get_config_value(config, "training.performance_prediction.enabled", default=False):
        try:
            from yolov8.utils.model.model_performance_predictor import (
                ModelPerformancePredictor,
            )
            from yolov8.utils.model.performance_prediction_dataset import (
                resolve_training_image_count,
            )

            history = get_config_value(config, "training.performance_prediction.history_file", default=None)
            predictor = ModelPerformancePredictor(
                history_file=history,
                logger=logger,
                config=config,
            )
            dataset_size = resolve_training_image_count(
                data_config,
                config=config,
            )
            model_size = predictor.resolve_model_profile(
                model_path,
                allow_default=True,
            )
            epochs = train_params.get("epochs")
            batch_size = train_params.get("batch")
            input_size = train_params.get("imgsz")
            if epochs is None or batch_size is None or input_size is None:
                raise ValueError("训练参数缺少 epochs、batch 或 imgsz")

            pred = predictor.begin_training_run(
                dataset_size=dataset_size,
                epochs=epochs,
                batch_size=batch_size,
                model_size=model_size,
                device=train_params.get("device"),
                input_size=input_size,
            )

            logger.info("=" * 50)
            logger.info("Performance Prediction:")
            logger.info(f"  Dataset Images: {dataset_size}")
            logger.info(f"  Est. Time: {pred['total_hours']:.2f}h")
            logger.info(f"  Est. Completion: {pred['estimated_completion']}")
            logger.info(
                "  Evidence: %s, confidence=%s, history_samples=%d",
                pred["source"],
                pred["confidence"],
                pred["history_samples_used"],
            )
            logger.info("=" * 50)
            return predictor
        except Exception as e:
            logger.warning(f"Performance prediction failed: {e}")
    return None
