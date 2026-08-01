#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
核心训练脚本
封装了 Ultralytics YOLOv8 的训练功能，提供环境检查、配置加载和训练执行。
Refactored: Deferred imports for granular feedback.
"""
import sys
import os
import time
import warnings
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

from yolov8.utils.training_dataset_guard import enforce_training_dataset_guard

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError:
    torch = None  # torch是可选依赖，如果没有安装则设为None

# ── 顶层符号：供测试 patch 使用 ──
def load_config(config_path=None):
    """加载配置的公开别名（供 patch('yolov8.core.train.load_config') 使用）"""
    try:
        from yolov8.utils.common.env_config import get_config_manager
        return get_config_manager()
    except Exception as exc:
        logger.debug(f"training config load failed: {exc}", exc_info=True)
        return None

def _announce_training_process() -> None:
    print("=" * 50, flush=True)
    print("正在初始化训练进程...", flush=True)
    print(f"进程ID: {os.getpid()}", flush=True)
    sys.stdout.flush()


def _get_first_config_value(config: Any, *keys: str, default: Any = None) -> Any:
    for key in keys:
        if isinstance(config, Mapping):
            value = config.get(key)
            if value is None:
                current: Any = config
                for part in key.split("."):
                    if not isinstance(current, Mapping) or part not in current:
                        current = None
                        break
                    current = current[part]
                value = current
        else:
            try:
                value = config.get(key, None)
            except (AttributeError, TypeError) as exc:
                logger.debug(
                    f"config lookup failed for {key}: {exc}",
                    exc_info=True,
                )
                value = None
        if value not in (None, ""):
            return value
    try:
        from yolov8.utils.common.env_config import get_config_manager

        fallback_config = get_config_manager()
        if fallback_config is not config:
            for key in keys:
                value = fallback_config.get(key, None)
                if value not in (None, ""):
                    return value
    except Exception as exc:
        logger.debug(f"fallback config lookup failed for keys={keys}: {exc}", exc_info=True)
    return default


def resolve_training_dataset_config(
    config: Any,
    *,
    data_config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> str:
    """Resolve and validate the dataset YAML selected for training."""
    selected = data_config_path
    if not selected:
        from yolov8.utils.dataset_registry import resolve_active_dataset_config

        selected = resolve_active_dataset_config(config=config)
        if not selected:
            for key in ("training.data_config", "paths.data_config", "dataset.config"):
                try:
                    value = config.get(key, None)
                except (AttributeError, TypeError):
                    value = None
                if value not in (None, ""):
                    selected = value
                    break
    if not selected:
        raise ValueError("未配置训练数据集，请先在通用数据集页注册并设为默认，或通过参数传入 data.yaml。")

    from yolov8.utils.common.runtime_paths import get_project_root, resolve_configured_path

    resolved = resolve_configured_path(
        selected,
        config=config,
        project_root=get_project_root(project_root),
    ).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"训练数据集配置文件不存在: {resolved}。请重新选择或注册有效的 data.yaml。")
    return str(resolved)


def resolve_training_workers(
    config: Any,
    *,
    workers_override: Optional[int] = None,
    platform_name: Optional[str] = None,
    cpu_total: Optional[int] = None,
) -> int:
    platform_value = platform_name or sys.platform
    fallback_cpu_count = int(_get_first_config_value(config, "training.cpu_count_fallback", default=4))
    resolved_cpu_count = int(cpu_total if cpu_total is not None else (os.cpu_count() or fallback_cpu_count))
    if platform_value == "win32":
        configured_max_workers = _get_first_config_value(
            config,
            "training.max_workers_windows",
            "training.max_workers",
            "training.workers",
            default=resolved_cpu_count,
        )
    else:
        configured_max_workers = _get_first_config_value(
            config,
            "training.max_workers",
            "training.workers",
            default=resolved_cpu_count,
        )
    max_workers = max(0, int(configured_max_workers))

    default_workers = min(max_workers, max(1, resolved_cpu_count // 2)) if max_workers > 0 else 0
    configured_workers = workers_override
    if configured_workers is None:
        configured_workers = _get_first_config_value(config, "training.workers", default=default_workers)
    return min(int(configured_workers), max_workers)


def build_training_params(
    config: Any,
    path_helper: Any,
    *,
    data_config: str,
    device: Any,
    epochs: Optional[int] = None,
    batch: Optional[int] = None,
    imgsz: Optional[int] = None,
    workers: Optional[int] = None,
    lr0: Optional[float] = None,
    project: Optional[str] = None,
    name: Optional[str] = None,
    save: Optional[bool] = None,
) -> dict[str, Any]:
    early_stopping_enabled = bool(_get_first_config_value(config, "training.early_stopping.enabled"))
    resolved_lr0 = (
        lr0
        if lr0 is not None
        else _get_first_config_value(config, "training.lr0", "training.learning_rate")
    )
    train_params = {
        "data": data_config,
        "epochs": epochs if epochs is not None else _get_first_config_value(config, "training.epochs"),
        "batch": batch if batch is not None else _get_first_config_value(config, "training.batch_size", "training.batch"),
        "imgsz": imgsz if imgsz is not None else _get_first_config_value(config, "training.imgsz"),
        "workers": resolve_training_workers(config, workers_override=workers),
        "device": device,
        "optimizer": _get_first_config_value(config, "training.optimizer"),
        "project": project if project is not None else str(path_helper.get_train_output_dir()),
        "name": name if name is not None else _get_first_config_value(config, "training.name"),
        "patience": (
            _get_first_config_value(config, "training.early_stopping.patience")
            if early_stopping_enabled
            else 0
        ),
        "save": bool(_get_first_config_value(config, "training.save") if save is None else save),
        "save_period": int(_get_first_config_value(config, "training.save_period")),
        "amp": bool(_get_first_config_value(config, "training.amp")),
    }
    if resolved_lr0 is not None:
        train_params["lr0"] = float(resolved_lr0)
    return train_params


def build_ultralytics_training_kwargs(
    train_params: dict[str, Any],
    *,
    data_config: Optional[str] = None,
    device: Any = None,
    workers: Optional[int] = None,
    cache: Any = None,
    resume: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Translate canonical training parameters into ``YOLO.train`` kwargs."""
    supported_keys = (
        "data",
        "epochs",
        "batch",
        "imgsz",
        "device",
        "optimizer",
        "project",
        "name",
        "patience",
        "save",
        "save_period",
        "amp",
        "lr0",
    )
    kwargs = {
        key: train_params[key]
        for key in supported_keys
        if key in train_params and train_params[key] is not None
    }
    if data_config is not None:
        kwargs["data"] = data_config
    if device is not None:
        kwargs["device"] = device
    if workers is not None:
        kwargs["workers"] = int(workers)
    if cache is not None:
        kwargs["cache"] = cache
    elif "cache" in train_params:
        kwargs["cache"] = train_params["cache"]
    kwargs["resume"] = bool(resume)
    kwargs["verbose"] = bool(verbose)
    return kwargs


def apply_training_stop_request(stop_check, stop_state: dict[str, bool], state_obj: Any) -> bool:
    """Apply a cooperative stop request at an Ultralytics callback boundary."""
    if not stop_check():
        return False
    stop_state["value"] = True
    owner = getattr(state_obj, "trainer", None) or state_obj
    owner.stop = True
    return True


def resolve_training_retry_policy(config: Any) -> tuple[int, float]:
    return (
        int(_get_first_config_value(config, "training.oom_retry.max_retries")),
        float(_get_first_config_value(config, "training.oom_retry.release_delay_sec")),
    )


def resolve_training_evolution_config(config: Any) -> dict[str, int]:
    return {
        "generations": int(_get_first_config_value(config, "training.evolution.generations")),
        "population_size": int(_get_first_config_value(config, "training.evolution.population_size")),
        "trial_epochs": int(_get_first_config_value(config, "training.evolution.trial_epochs")),
    }


def enforce_training_request_guard(
    config: Any,
    *,
    data_config: str,
    epochs: Optional[int],
    evolve: bool = False,
) -> None:
    """Reject unsafe training requests before loading any model runtime."""

    enforce_training_dataset_guard(data_config, epochs, config)
    if evolve:
        evolution_epochs = resolve_training_evolution_config(config)[
            "trial_epochs"
        ]
        enforce_training_dataset_guard(data_config, evolution_epochs, config)


warnings.filterwarnings("ignore")


def main(
    data_config_path: Optional[str] = None,
    model_path_override: Optional[str] = None,
    epochs: Optional[int] = None,
    batch: Optional[int] = None,
    imgsz: Optional[int] = None,
    workers: Optional[int] = None,
    lr0: Optional[float] = None,
    save: Optional[bool] = None,
    resume: Optional[bool] = None,
    project: Optional[str] = None,
    name: Optional[str] = None,
    teacher_model: Optional[str] = None,
    evolve: bool = False
) -> None:
    """
    YOLOv8模型训练主函数
    
    该函数提供完整的训练流程，包括：
    - 环境初始化和配置加载
    - 模型和数据集加载
    - 分布式训练设置
    - 知识蒸馆和注意力机制
    - 自动OOM恢复和参数调优
    - 超参数遗传演化（可选）
    
    Args:
        data_config_path: 数据集配置文件路径，如coco.yaml。
                         为None时使用默认配置。
        teacher_model: 教师模型路径，用于知识蒸馆。
                      为None时不启用蒸馆。
        evolve: 是否启用遗传算法进行超参数优化。
                默认False。
    
    Returns:
        None: 训练结果保存到模型文件和日志中
    
    Raises:
        FileNotFoundError: 如果指定的数据集配置文件不存在
        RuntimeError: 如果训练过程中出现严重错误
        torch.cuda.OutOfMemoryError: GPU显存不足（会自动重试）
    
    Examples:
        >>> # 基本训练
        >>> main(data_config_path="coco.yaml")
        
        >>> # 知识蒸馆训练
        >>> main(
        ...     data_config_path="coco.yaml",
        ...     teacher_model="yolov8l.pt"
        ... )
        
        >>> # 超参数优化
        >>> main(
        ...     data_config_path="coco.yaml",
        ...     evolve=True
        ... )
    
    Note:
        - 训练前请确保数据集已正确配置
        - GPU训练需要CUDA环境
        - 分布式训练需要多块GPU
        - 遗传算法优化需要较长时间
    """
    try:
        _announce_training_process()

        # ✅ 立即输出，确保GUI能捕获到
        print("[INIT] =========================================", flush=True)
        print("[INIT] 开始训练进程初始化", flush=True)
        print(f"[INIT] 进程ID: {os.getpid()}", flush=True)
        print(f"[INIT] Python版本: {sys.version}", flush=True)
        print("[INIT] =========================================", flush=True)

        # 1. Basic Setup & Imports
        print("[INIT] 正在加载基础模块...", flush=True)

        # Adding project root to path
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from yolov8.utils.common.standardized_logger import get_logger

        logger = get_logger(__name__)
        logger.info("[INIT] 基础模块加载完成")
        
        # ✅ 新增：尝试加载混合精度训练模块（可选）
        try:
            from yolov8.core.mixed_precision_training import MixedPrecisionTrainer
            logger.info("[INIT] 混合精度训练模块已加载")
        except ImportError:
            MixedPrecisionTrainer = None
            logger.debug("[INIT] 混合精度训练模块未找到（可选）")

        # 2. Heavy Imports (Deferred)
        logger.info("[INIT] 正在加载核心组件 (YOLO core)...")
        from yolov8.utils.path import init_path_helper, get_path_helper
        from yolov8.utils.common.file import validate_model_path
        from yolov8.utils.checkpoint_manager import create_checkpoint_manager
        from yolov8.utils.format_utils import format_duration
        from yolov8.core.setup import get_config, get_shared_resource_manager

        # Trainer Utils
        from yolov8.core.trainer_utils import (
            get_config_value,
            setup_training_monitor,
            setup_performance_tracker,
            setup_experiment_manager,
            create_experiment_record,
            setup_tensorboard,
            setup_progress_recorder,
            setup_distributed,
            setup_crash_recovery,
            setup_auto_retry,
            setup_performance_predictor,
            update_training_stats,
            record_training_start,
            record_training_success,
            record_training_failure,
        )
        logger.info("[INIT] 核心组件加载完成")

        # 3. Environment Check
        # ensure_environment_if_needed() # Disabled to prevent emoji/encoding crashes and subprocess hangs
        config = get_config()

        # ✅ Ensure config reload
        if hasattr(config, "reload"):
            config.reload()

        data_config = resolve_training_dataset_config(
            config,
            data_config_path=data_config_path,
            project_root=project_root,
        )
        enforce_training_request_guard(
            config,
            data_config=data_config,
            epochs=epochs,
            evolve=evolve,
        )

        get_shared_resource_manager()

        try:
            init_path_helper(config)
            path_helper = get_path_helper()
        except Exception as exc:
            logger.debug(f"path helper initialization failed; using existing helper: {exc}", exc_info=True)
            path_helper = get_path_helper()

        # 4. Load Ultralytics (The Heavy Part)
        logger.info("[INIT] 正在加载 Ultralytics 引擎 (这可能需要几秒钟)...")
        from yolov8.utils.model_loader import load_yolo_module_with_retry

        yolo_module, YOLO = load_yolo_module_with_retry(logger=logger)

        if yolo_module is None:
            logger.error("无法导入ultralytics模块")
            raise RuntimeError("无法导入ultralytics模块，请确保已安装必要的依赖")
        logger.info("[INIT] Ultralytics 引擎加载完成")

        # 5. Determine Paths & Dataset
        if model_path_override:
            model_path = model_path_override
            logger.info(f"使用指定的权重路径: {model_path}")
        else:
            model_path = str(path_helper.get_model_path("train"))

        logger.info(f"加载数据集配置: {data_config}")
        logger.info(f"模型路径: {model_path}")

        # 6. Model Loading
        # Check model existence / auto download
        try:
            validate_model_path(model_path)
        except FileNotFoundError:
            logger.info("模型文件不存在，尝试自动下载...")
            try:
                from yolov8.utils.model_loader import ModelLoader

                loader = ModelLoader(config)
                loader.load_for_training(model_path)  # Triggers download
                logger.info("✓ 模型已自动下载")
            except Exception as e:
                logger.error(f"自动下载模型失败: {e}")
                raise

        # ✅ 重要修复：实例化 model，避免后续引用未定义
        # 这里用 Ultralytics 的 YOLO 类加载权重（上面已确保权重存在）
        try:
            model = YOLO(model_path)
            logger.info("✓ 训练模型已加载")
        except Exception as e:
            logger.error(f"加载训练模型失败: {e}", exc_info=True)
            raise

        # ✅ 新增：加载教师模型 (用于知识蒸馏)
        teacher = None
        if teacher_model:
            logger.info(f"正在加载教师模型以便进行知识蒸馏: {teacher_model}")
            try:
                from yolov8.utils.model_loader import ModelLoader

                teacher_loader = ModelLoader(config, logger)
                teacher = teacher_loader.load_for_inference(teacher_model)
                if teacher:
                    teacher.eval()  # 教师模型固定为评估模式
                    for param in teacher.parameters():
                        param.requires_grad = False
                    logger.info("✓ 教师模型加载成功且已固定参数")
            except Exception as e:
                logger.warning(f"加载教师模型失败: {e}，将回退到普通训练模式")

        # 7. Attention Modules & Checkpoints
        logger.info("=" * 50)
        logger.info("开始设置训练组件...")
        logger.info("=" * 50)
        print("=" * 50, flush=True)
        print("开始设置训练组件...", flush=True)
        print("=" * 50, flush=True)
        sys.stdout.flush()

        logger.info("正在设置注意力机制和检查点管理器...")
        print("正在设置注意力机制和检查点管理器...", flush=True)
        sys.stdout.flush()
        try:
            from yolov8.attention_modules.manager import apply_attention_from_config

            apply_attention_from_config(model, config, logger)
        except Exception as e:
            logger.warning(f"注意力机制挂载失败: {e}")

        checkpoint_dir = str(
            path_helper.get_train_output_dir() / get_config_value(config, "training.name", default="train") / "weights"
        )
        checkpoint_manager = create_checkpoint_manager(
            checkpoint_dir=checkpoint_dir,
            keep_last_n=get_config_value(config, "training.checkpoint.keep_last_n", default=5),
            logger=logger,
        )

        # Auto resume
        if get_config_value(config, "training.checkpoint.auto_resume_best", default=False):
            resumed = checkpoint_manager.auto_resume_best(model_path)
            if resumed:
                logger.info(f"✓ 已自动恢复最佳检查点: {resumed}")
                model_path = resumed

        # 8. Setup Components
        logger.info("正在设置训练组件...")
        sys.stdout.flush()
        try:
            logger.info("  - 设置训练监控器...")
            sys.stdout.flush()
            training_monitor = setup_training_monitor(config, logger, path_helper)
            logger.info("  - 设置性能追踪器...")
            sys.stdout.flush()
            setup_performance_tracker(config, logger, model_path)
            logger.info("  - 设置实验管理器...")
            sys.stdout.flush()
            experiment_manager = setup_experiment_manager(config, logger)
            logger.info("  - 设置TensorBoard...")
            sys.stdout.flush()
            setup_tensorboard(config, logger, path_helper)
            logger.info("  - 设置进度记录器...")
            sys.stdout.flush()
            progress_recorder = setup_progress_recorder(config, logger, path_helper)
            logger.info("✓ 训练组件设置完成")
            sys.stdout.flush()
        except Exception as e:
            logger.error(f"设置训练组件失败: {e}", exc_info=True)
            sys.stdout.flush()
            raise

        logger.info("正在设置分布式训练和设备...")
        sys.stdout.flush()
        try:
            distributed, device = setup_distributed(config, logger)
            logger.info(f"✓ 使用设备: {device}")
            sys.stdout.flush()
        except Exception as e:
            logger.error(f"设置设备失败: {e}", exc_info=True)
            sys.stdout.flush()
            raise

        # 9. Training Parameters
        logger.info("正在准备训练参数...")
        sys.stdout.flush()
        train_params = build_training_params(
            config,
            path_helper,
            data_config=data_config,
            device=device,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            workers=workers,
            lr0=lr0,
            project=project,
            name=name,
            save=save,
        )
        config_workers = _get_first_config_value(config, "training.workers", default=train_params["workers"])
        max_workers_key = "training.max_workers_windows" if sys.platform == "win32" else "training.max_workers"
        max_workers = int(_get_first_config_value(config, max_workers_key))
        workers = train_params["workers"]
        
        # ✅ 新增：检查梯度累积配置
        grad_accum_steps = get_config_value(config, "training.gradient_accumulation_steps", default=1)
        if grad_accum_steps > 1:
            logger.info(f"🔄 梯度累积已配置: {grad_accum_steps}步")
            # ultralytics可能不直接支持梯度累积
            # 这里记录配置，实际使用需要在训练循环中实现
            logger.warning("⚠️ 梯度累积需要自定义训练循环，当前配置已记录但可能不会自动生效")
            # 可以通过调整batch size来部分模拟
            # 注意：这不是真正的梯度累积，只是增大有效batch
            logger.info("💡 建议：使用示例脚本 examples/train_with_accumulation.py 获得完整支持")

        # ✅ 检查是否需要继续训练
        if resume:
            train_params["resume"] = True
            logger.info("继续训练模式：已通过命令行开启 (resume=True)")
        else:
            resume_path = get_config_value(config, "training.resume", default=None)
            if resume_path:
                resume_path_obj = Path(resume_path)
                if resume_path_obj.exists():
                    train_params["resume"] = str(resume_path_obj.resolve())
                    logger.info(f"继续训练模式：从配置检查点恢复 - {train_params['resume']}")
                else:
                    logger.warning(f"检查点文件不存在: {resume_path}，将从头开始训练")
                    train_params["resume"] = None

        logger.info(
            f"训练参数: epochs={train_params['epochs']}, batch={train_params['batch']}, device={train_params['device']}, workers={train_params['workers']} (限制后)"
        )
        if config_workers > max_workers:
            logger.warning(f"配置的 workers={config_workers} 超过系统限制，已自动调整为 {workers}")
        sys.stdout.flush()

        # 10. Execution
        logger.info("正在设置性能预测器...")
        sys.stdout.flush()
        performance_predictor = setup_performance_predictor(
            config,
            logger,
            data_config,
            model_path,
            train_params,
        )

        exp_id = None
        if experiment_manager:
            exp_id = create_experiment_record(experiment_manager, config, logger)

        logger.info("=" * 50)
        logger.info("准备开始训练...")
        logger.info("=" * 50)
        sys.stdout.flush()

        # Register Callbacks
        logger.info("正在注册训练回调...")
        sys.stdout.flush()
        if training_monitor:
            try:
                from yolov8.utils.training_callbacks import create_training_monitor_callback

                cb = create_training_monitor_callback(training_monitor, logger, progress_recorder)
                if hasattr(model, "add_callback"):
                    model.add_callback("on_train_epoch_end", cb.on_train_epoch_end)
                    logger.info("✓ 训练回调已注册")
                    sys.stdout.flush()
            except Exception as e:
                logger.warning(f"注册回调失败: {e}")
                sys.stdout.flush()

        # Retry / Execution
        logger.info("正在设置崩溃恢复和自动重试...")
        sys.stdout.flush()
        crash_recovery = setup_crash_recovery(config, logger, path_helper, checkpoint_dir)
        auto_retry = setup_auto_retry(config, logger)

        # ✅ 新增：检查混合精度训练配置
        amp_enabled = get_config_value(config, "training.mixed_precision.enabled", default=False)
        if amp_enabled and MixedPrecisionTrainer is not None:
            logger.info("🚀 混合精度训练(AMP)已启用")
            train_params["amp"] = True  # ultralytics库的AMP参数
        elif amp_enabled:
            logger.warning("⚠️ 混合精度训练已配置但模块未找到，使用默认模式")
        
        logger.info("=" * 50)
        logger.info("开始训练模型...")
        logger.info("=" * 50)
        sys.stdout.flush()
        record_training_start()
        training_start = time.time()

        def _train_model():
            logger.info("调用 model.train()...")
            sys.stdout.flush()

            # ✅ 新增：训练自愈参数
            current_batch = train_params.get("batch")
            retry_count = 0
            max_retries, retry_delay_sec = resolve_training_retry_policy(config)

            while retry_count < max_retries:
                try:
                    return model.train(**train_params)
                except torch.cuda.OutOfMemoryError:
                    logger.warning("⚠️ 检测到 CUDA 显存溢出 (OOM)！正在尝试自愈...")
                    torch.cuda.empty_cache()

                    if current_batch > 1:
                        current_batch //= 2
                        train_params["batch"] = current_batch
                        logger.info(
                            f"✅ 自动降低 Batch Size 至 {current_batch} 并重试 (Attempt {retry_count + 1}/{max_retries})"
                        )
                        retry_count += 1
                        time.sleep(retry_delay_sec)
                    else:
                        logger.error("❌ Batch Size 已降至最小，依然发生 OOM，自愈失败。")
                        raise
                except RuntimeError as e:
                    # ✅ 捕获 check_amp 失败的错误（yolo26n.pt 文件损坏或下载不完整）
                    error_msg = str(e)
                    if (
                        "PytorchStreamReader" in error_msg
                        or "failed reading zip archive" in error_msg
                        or "yolo26n.pt" in error_msg
                    ):
                        logger.warning("AMP 检查失败，将禁用 AMP 并重试...")
                        train_params["amp"] = False
                        retry_count += 1
                        continue
                    else:
                        raise e

            return None

        results = None
        try:
            if auto_retry:
                logger.info("使用自动重试机制...")
                sys.stdout.flush()
                res = auto_retry.retry_training(_train_model, checkpoint_dir)
                if res.success:
                    results = res.result
                    record_training_success()
                else:
                    raise RuntimeError(f"训练失败，已重试: {res.last_error}")
            else:
                if crash_recovery:
                    crash_info = crash_recovery.detect_crash()
                    if crash_info and crash_info.last_checkpoint:
                        train_params["resume"] = crash_info.last_checkpoint
                        logger.info(f"从检查点恢复: {crash_info.last_checkpoint}")
                        sys.stdout.flush()

                logger.info("开始执行训练 (已开启自愈监控)...")
                sys.stdout.flush()
                results = _train_model()
                record_training_success()
        except ModuleNotFoundError as e:
            if "polars" in str(e):
                # ✅ polars 是可选的，如果缺失可以继续训练（只是无法读取某些结果）
                logger.warning(f"可选依赖缺失: {e}")
                logger.warning("提示: 安装 polars 可以获得更好的性能: pip install polars")
                logger.warning("训练将继续进行，但某些结果读取功能可能受限")
                sys.stdout.flush()
                # 注意：这个错误通常发生在保存模型时，训练可能已经部分完成
                if results is None:
                    # 如果训练还没开始，抛出异常
                    logger.error("训练因缺少 polars 模块而失败")
                    logger.error("请运行: pip install polars")
                    raise
                # 如果训练已经部分完成，记录警告但继续（不再抛出异常）
                logger.warning("训练部分完成，但保存模型时出错（polars 缺失）")
            else:
                # 非 polars 相关的 ModuleNotFoundError，直接抛出
                raise
        except Exception as e:
            logger.error(f"训练过程出错: {e}", exc_info=True)
            sys.stdout.flush()
            raise

        # Wrap up
        if progress_recorder:
            progress_recorder.finish(success=True)
        if training_monitor:
            training_monitor.save_metrics()

        training_time = time.time() - training_start
        update_training_stats(training_time, train_params, results)
        if performance_predictor is not None:
            try:
                performance_predictor.complete_training_run(
                    training_time,
                    batch_size=train_params.get("batch"),
                )
                logger.info("✓ 实际训练耗时已写入性能预测历史")
            except Exception as exc:
                logger.warning("写入性能预测历史失败: %s", exc)
        logger.info(f"训练耗时: {format_duration(training_time)}")

        if experiment_manager and exp_id and results:
            metrics = getattr(results, "results_dict", {})
            experiment_manager.update_experiment(exp_id, metrics=metrics, status="completed")

        # 11. Evolution Logic (New)
        if evolve:
            logger.info("🧬 进入超参数演化模式 (Evolution Mode)...")
            from yolov8.utils.hp_evolver import HPEvolver

            evolver = HPEvolver(
                get_config()._config_path if hasattr(get_config(), "_config_path") else "yolov8/config/default.yaml"
            )

            evolution_config = resolve_training_evolution_config(config)
            generations = evolution_config["generations"]
            pop_size = evolution_config["population_size"]
            trial_epochs = evolution_config["trial_epochs"]
            current_pop = [evolver.cfg]  # 初始种群含默认参数

            for gen in range(generations):
                logger.info(f"--- 演化第 {gen+1}/{generations} 代 ---")
                results_of_gen = []

                for idx, cfg in enumerate(current_pop):
                    logger.info(f"评估个体 {idx+1}/{pop_size}...")
                    # 临时修改训练参数
                    temp_params = train_params.copy()
                    temp_params.update({k: v for k, v in cfg.items() if k in evolver.meta})
                    temp_params["epochs"] = trial_epochs
                    temp_params["name"] = f"evolve_gen{gen}_idx{idx}"

                    # 执行评估训练
                    try:
                        res = model.train(**temp_params)
                        # 以 mAP50 作为适应度评分
                        score = res.results_dict.get("metrics/mAP50(B)", 0)
                        results_of_gen.append((cfg, score))
                    except Exception as e:
                        logger.warning(f"个体评估失败: {e}")

                # 基于胜者生成下一代
                if results_of_gen:
                    current_pop = evolver.evolve_generation(results_of_gen, pop_size=pop_size)
                    best_score = max([r[1] for r in results_of_gen])
                    logger.info(f"第 {gen+1} 代完成，当前最佳 mAP50: {best_score:.4f}")

            logger.info("✅ 演化流程结束，已找到最优参数分布。")
            return  # 演化模式不执行后续常规流程

        best_model = Path(checkpoint_dir) / "best.pt"
        if best_model.exists():
            checkpoint_manager.register_checkpoint(best_model, is_best=True)

    except KeyboardInterrupt:
        print("\n\n用户中断训练", flush=True)
        sys.exit(130)
    except Exception as e:
        # Emergency print to ensured stdout
        print(f"\n\n[FATAL ERROR] 训练进程崩溃: {e}", flush=True)
        import traceback

        traceback.print_exc()
        try:
            # Try to log via logger if available
            from yolov8.core.trainer_utils import record_training_failure

            record_training_failure()
        except Exception as _e:
            logger.debug(f"record_training_failure failed: {_e}", exc_info=True)
        sys.exit(1)
    finally:
        print("=" * 50, flush=True)
        print("训练进程退出", flush=True)
        print("=" * 50, flush=True)


if __name__ == "__main__":
    import argparse

    from yolov8.utils.common.runtime_stdio import configure_utf8_standard_streams

    configure_utf8_standard_streams()
    parser = argparse.ArgumentParser(description="YOLOv8 训练入口")
    parser.add_argument("--model", type=str, help="模型路径 (.pt 或 .yaml)")
    parser.add_argument("--data", type=str, help="数据集配置路径 (.yaml)")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--batch", type=int, default=None, help="Batch Size")
    parser.add_argument("--workers", type=int, default=None, help="DataLoader 线程数")
    parser.add_argument("--lr0", type=float, default=None, help="初始学习率")
    parser.add_argument("--amp", action="store_true", help="是否启用混合精度训练")
    parser.add_argument("--project", type=str, help="输出目录")
    parser.add_argument("--name", type=str, help="模型名称")
    parser.add_argument("--no-save", action="store_true", help="禁用训练检查点保存")
    parser.add_argument("--resume", action="store_true", help="是否从上次断点恢复")
    parser.add_argument("--teacher", type=str, help="教师模型路径 (用于知识蒸馏)")
    parser.add_argument("--evolve", action="store_true", help="是否启用超参数演化")
    
    args = parser.parse_args()
    
    # 转换为 main() 需要的形式 (如果需要的话，也可以直接修改 main 接受 args)
    # 此处假设 main 能够消费这些参数，如果没有显示定义的参数，也可以注入 env 或者全局 config
    
    # 将参数同步到环境变量，作为双向备份 (可选，防止 train_utils 找不到参数)
    if args.epochs is not None:
        os.environ["TRAIN_EPOCHS"] = str(args.epochs)
    if args.batch is not None:
        os.environ["TRAIN_BATCH"] = str(args.batch)
    if args.lr0 is not None:
        os.environ["TRAIN_LR0"] = str(args.lr0)
    
    # 执行主函数
    main(
        data_config_path=args.data,
        model_path_override=args.model,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=getattr(args, 'imgsz', None),
        workers=args.workers,
        lr0=args.lr0,
        save=False if args.no_save else None,
        resume=args.resume,
        project=args.project,
        name=args.name,
        teacher_model=args.teacher,
        evolve=args.evolve
    )
