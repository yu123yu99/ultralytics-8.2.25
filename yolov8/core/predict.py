#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 图像预测脚本
功能：
- 使用训练好的模型对图像进行目标检测
- 支持单张图片或图片目录的批量处理
- 支持自定义置信度和IoU阈值
- 保存检测结果到指定目录

所有路径和参数都在 config.yaml 文件中配置
只需修改 config.yaml，无需修改此代码文件
"""

# ✅ 统一导入顺序：标准库 → 第三方库 → 本地模块
import sys
import threading
from pathlib import Path
from typing import Any, List, Optional

# 新的质量系统导入
from yolov8.utils.common.error_management import handle_model_errors
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.config_validator import load_config
from yolov8.utils.resource_manager import get_resource_manager

# 基础模块导入（轻量级）
from yolov8.utils.common_init import init_common_modules
from yolov8.utils.common.file import validate_model_path, ensure_file_exists
from yolov8.utils.data.image_extensions import iter_image_files
from yolov8.utils.prediction_cache import create_prediction_cache
from yolov8.utils.input_validator import create_input_validator
from yolov8.utils.inference_config import (
    build_inference_params,
    get_inference_model_path,
)
from yolov8.utils.performance_optimizer import lru_cache_with_ttl
from yolov8.utils.yolo_family_adapter import (
    infer_model_family,
    is_external_yolo_family,
    load_yolo_family_model,
)
from yolov8.core.batch_optimizer_helper import init_batch_optimizer

# 拆分子模块
from yolov8.core.predict_export import export_results
from yolov8.core.predict_stats import (
    update_prediction_stat,
    get_prediction_stats_snapshot,
)

# ✅ 使用新的日志系统
logger = get_logger(__name__)

# ✅ 延迟初始化：避免导入期副作用
config = None
resource_manager = None
path_helper = None
_init_lock = threading.Lock()


def _config_value_with_legacy(config_obj, key: str, legacy_key: str, default: Any):
    value = config_obj.get(key, default=None)
    if value is not None:
        return value
    return config_obj.get(legacy_key, default=default)


def _create_prediction_cache_from_config(config_obj, cache_logger):
    enabled = _config_value_with_legacy(
        config_obj,
        "prediction.cache.enabled",
        "prediction.enable_cache",
        False,
    )
    if not bool(enabled):
        return None
    return create_prediction_cache(
        max_size=config_obj.get("prediction.cache.max_size", default=1000),
        ttl=_config_value_with_legacy(
            config_obj,
            "prediction.cache.ttl",
            "prediction.cache_ttl",
            3600,
        ),
        cache_dir=config_obj.get(
            "prediction.cache.dir", default="cache/predictions"
        ),
        hash_method=config_obj.get(
            "prediction.cache.hash_method", default="sha256"
        ),
        logger=cache_logger,
    )


# ✅ 性能优化：添加缓存装饰器


@lru_cache_with_ttl(maxsize=1, ttl=3600)  # 缓存1小时
def _get_config():
    """延迟获取配置（带缓存，线程安全）"""
    global config
    if config is None:
        with _init_lock:
            if config is None:
                config = load_config()
                logger.info("Prediction configuration loaded successfully")
    return config


# ✅ 性能优化：添加缓存装饰器
@lru_cache_with_ttl(maxsize=1, ttl=3600)  # 缓存1小时
def _get_resource_manager():
    """延迟获取资源管理器（带缓存，线程安全）"""
    global resource_manager
    if resource_manager is None:
        with _init_lock:
            if resource_manager is None:
                resource_manager = get_resource_manager()
    return resource_manager


def _get_path_helper():
    """延迟获取路径管理器（线程安全）"""
    global path_helper
    if path_helper is None:
        with _init_lock:
            if path_helper is None:
                try:
                    _config, _logger, path_helper = init_common_modules()
                    # 复用统一 logger（若可用）
                    if _logger is not None:
                        global logger
                        logger = _logger
                except Exception as e:
                    logger.warning(f"路径管理器初始化失败，使用默认行为: {e}")
                    path_helper = None  # type: ignore
    return path_helper


# 公开别名：供测试 patch('yolov8.core.predict.get_path_helper') 使用
get_path_helper = _get_path_helper
get_config = _get_config

# 暴露 YOLO 为顶层符号，使 patch('yolov8.core.predict.YOLO') 可以工作
try:
    from ultralytics import YOLO  # type: ignore[assignment]
except ImportError:
    YOLO = None  # type: ignore[assignment]

# 暴露 torch 为顶层符号，使 patch('yolov8.core.predict.torch') 可以工作
try:
    import torch  # type: ignore[assignment]
except ImportError:
    torch = None  # type: ignore[assignment]


@handle_model_errors
def main(
    source: Optional[str] = None,
    model: Optional[str] = None,
    conf: Optional[float] = None,
    iou: Optional[float] = None,
    export_format: Optional[str] = None,
) -> None:
    """
    YOLOv8模型预测/推理主函数

    该函数提供完整的预测流程，支持：
    - 单图像、目录批量、视频、摄像头推理
    - 结果缓存和去重
    - TTS语音播报
    - 检测结果记录和导出
    - 批处理优化和并行推理
    - 断点续传支持

    Args:
        source: 输入源，可以是：
               - 单个图像文件路径（.jpg, .png等）
               - 图像目录路径（批量处理）
               - 视频文件路径（.mp4, .avi等）
               - 摄像头ID（0, 1等）
               - None时使用配置文件中的默认路径
        model: 模型文件路径，支持：
              - YOLOv8模型（yolov8n.pt, yolov8s.pt等）
              - ONNX模型（.onnx）
              - TensorRT模型（.engine）
              - None时使用默认模型
        conf: 置信度阈值（0.0-1.0），过滤低置信度检测结果。
             默认从配置文件读取（0.25）。
        iou: NMS IoU阈值（0.0-1.0），用于去除重叠边界框。
            默认从配置文件读取（0.7）。
        export_format: 结果导出格式，支持：
                      - 'json': JSON格式
                      - 'csv': CSV表格
                      - 'xml': XML格式
                      - 'coco': COCO格式
                      - None: 不导出

    Returns:
        None: 预测结果保存到文件和数据库中

    Raises:
        ImportError: 如果无法导入ultralytics模块
        FileNotFoundError: 如果模型文件或图像路径不存在
        RuntimeError: 如果预测过程失败

    Example:
        从命令行调用：
        ```bash
        python -m yolov8.core.predict
        ```

        或从代码调用：
        ```python
        from yolov8.core.predict import main
        main()
        ```
    """
    # 使用已初始化的模块（从 common_init 获取）

    # 确保配置已加载（避免在多线程/多入口场景下 config 仍为 None）
    _get_config()
    logger.info("=" * 50)
    logger.info("开始YOLOv8图像预测")
    logger.info("=" * 50)

    # ✅ 统一可选依赖处理：使用公共YOLO加载函数（带重试机制）
    from yolov8.utils.model_loader import load_yolo_module_with_retry

    # ✅ 优化: 延迟导入YOLO（避免模块加载延迟）
    yolo_module, YOLO = load_yolo_module_with_retry(logger=logger)

    if yolo_module is None or YOLO is None:
        logger.error("无法导入ultralytics模块，请安装: pip install ultralytics")
        sys.exit(1)

    # 加载训练好的模型
    path_helper = _get_path_helper()
    if path_helper is None:
        logger.error("路径管理器未初始化")
        sys.exit(1)

    # 如果调用方提供了模型路径，则优先生效，否则回退到配置/路径助手
    model_path = (
        str(model)
        if model is not None
        else str(
            get_inference_model_path(config, str(path_helper.get_model_path("predict")))
        )
    )
    logger.info(f"正在加载模型: {model_path}")

    # ✅ 呆瓜式操作：模型不存在时自动下载（见model_loader.py）
    # validate_model_path会检查模型是否存在，如果不存在model_loader会自动下载
    try:
        validate_model_path(model_path)
    except FileNotFoundError:
        # 模型不存在，尝试自动下载
        logger.info("模型文件不存在，尝试自动下载...")
        try:
            from yolov8.utils.model_loader import ModelLoader

            loader = ModelLoader(config)
            # 这会触发自动下载
            loader.load_for_inference(model_path)
            logger.info("✓ 模型已自动下载")
        except Exception as e:
            logger.error(f"自动下载模型失败: {e}")
            raise

    # ✅ 新增：检查TensorRT后端配置
    backend = config.get("prediction.backend", default="auto")

    # ✅ AutoML 硬件自适应性能优化推荐 (RTX 4060 设备适配)
    # 通过延迟加载的 AutoTuner 寻找最优加速后端，杜绝硬编码
    try:
        prediction_params = build_inference_params(config, conf=conf, iou=iou)
        device = prediction_params["device"]
    except Exception:
        device = "cpu"

    if config.get("prediction.auto_batch", False) and "cuda" in str(device):
        try:
            from yolov8.utils.auto_tuner import AutoTuner

            tuner = AutoTuner()
            recommended = tuner.profiler.recommend_config(
                model_size=config.get("model.name", "n"), task="predict"
            )
            recommended_backend = recommended["prediction"]["backend"]
            recommended_precision = recommended["prediction"]["tensorrt"]["precision"]
            logger.info(
                f"[AutoML Profiler] 硬件自适应推荐后端: {recommended_backend}, 精度: {recommended_precision}"
            )
            if backend == "auto":
                backend = recommended_backend
        except Exception as e:
            logger.warning(f"AutoML 硬件性能分析失败: {e}")

    model_family = infer_model_family(model_path)
    use_external_predict_bridge = is_external_yolo_family(model_family)
    if use_external_predict_bridge:
        backend = "auto"
        loaded_model, external_profile = load_yolo_family_model(model_path)
        logger.info(
            f"外部生态推理桥已接管: {external_profile.version}（{external_profile.task_label}）"
        )
    else:
        use_tensorrt = backend == "tensorrt" or (
            backend == "auto" and model_path.endswith(".engine")
        )

        if use_tensorrt:
            try:
                from yolov8.core.tensorrt_support import TensorRTPredictor

                logger.info("🚀 使用TensorRT加速推理")

                # TensorRT使用不同的加载方式
                # 这里创建一个包装器来统一接口
                class TensorRTWrapper:
                    def __init__(self, engine_path):
                        self.predictor = TensorRTPredictor(engine_path)

                    def predict(self, *args, **kwargs):
                        return self.predictor.predict(*args, **kwargs)

                loaded_model = TensorRTWrapper(model_path)
                logger.info("TensorRT模型加载完成")
            except ImportError:
                logger.warning("⚠️ TensorRT模块未找到，降级到PyTorch")
                loaded_model: YOLO = YOLO(model_path)
                logger.info("模型加载完成（PyTorch）")
        else:
            loaded_model: YOLO = YOLO(model_path)
            logger.info("模型加载完成（PyTorch）")

    # 设置图像路径
    path_helper = _get_path_helper()
    if path_helper is None:
        logger.error("路径管理器未初始化")
        sys.exit(1)

    # 如果提供了 source，则优先生效；否则使用配置中的默认图像目录
    if source is None:
        source = str(path_helper.get_images_dir())
    logger.info(f"图像路径: {source}")

    # ✅ 优化: 使用统一的文件验证工具
    ensure_file_exists(source, f"图像路径不存在: {source}")

    # 获取预测参数（支持外部覆盖）
    save = config.get("prediction.save", default=True)
    prediction_params = build_inference_params(config, conf=conf, iou=iou)
    conf = float(prediction_params["conf"])
    iou = float(prediction_params["iou"])
    device = prediction_params["device"]
    imgsz = int(prediction_params["imgsz"])  # ✅ 修复：定义 imgsz 用于缓存键

    logger.info(f"预测参数: conf={conf}, iou={iou}, save={save}, device={device}")

    # ✅ 初始化预测缓存（如果启用）
    prediction_cache = None
    try:
        prediction_cache = _create_prediction_cache_from_config(config, logger)
        if prediction_cache is not None:
            logger.info("✓ 预测缓存已启用")
    except Exception as e:
        logger.warning(f"预测缓存初始化失败: {e}")

    # ✅ 初始化输入验证器
    input_validator = create_input_validator(logger=logger)

    # ✅ 初始化TTS播报器（如果启用）
    tts_announcer = None
    if config.get("tts.enabled", default=False):
        try:
            from yolov8.utils.tts import create_tts_announcer

            tts_announcer = create_tts_announcer(config, logger)
            if tts_announcer:
                logger.info("✓ 语音播报功能已启用")
        except Exception as e:
            logger.warning(f"TTS播报器初始化失败: {e}")

    # 运行推理，并附加参数
    logger.info("开始预测...")

    # ✅ 新增：记录预测开始时间和统计
    import time

    prediction_start = time.time()
    update_prediction_stat("total_predictions", 1)

    # ✅ 初始化进度跟踪器（如果是批量处理）
    source_path = Path(source)
    progress_tracker = None

    if source_path.is_dir():
        # 批量处理图像
        image_files = iter_image_files(source_path, recursive=False, config=config)
        total_images = len(image_files)

        if total_images > 1 and config.get("progress.enabled", default=True):
            from yolov8.utils.progress_tracker import create_progress_tracker

            persist_file = (
                config.get("progress.persist_file", default=None)
                if config.get("progress.persist", default=False)
                else None
            )
            progress_tracker = create_progress_tracker(
                total=total_images,
                description="图像预测",
                persist=config.get("progress.persist", default=False),
                persist_file=persist_file,
                logger=logger,
                show_bar=config.get("progress.show_bar", default=True),
                show_eta=config.get("progress.show_eta", default=True),
                show_speed=config.get("progress.show_speed", default=True),
            )

    # ✅ 增强：批量处理断点续传支持
    resume_enabled = config.get("progress.resume", default=False)
    processed_files = set()

    if resume_enabled and source_path.is_dir() and progress_tracker:
        # 检查已处理的文件（从输出目录）
        path_helper = _get_path_helper()
        if path_helper is None:
            logger.warning("路径管理器未初始化，跳过断点续传功能")
        else:
            output_dir = path_helper.get_predict_output_dir()
            if output_dir.exists():
                for result_file in output_dir.glob("*.jpg"):
                    # 假设输出文件名包含原文件名
                    processed_files.add(result_file.stem)
                logger.info(f"发现 {len(processed_files)} 个已处理文件，将跳过")

    # ✅ 如果源是单个图像文件，尝试使用缓存
    source_path = Path(source)
    if prediction_cache and source_path.is_file():
        # 验证输入文件
        is_valid, error = input_validator.validate_image_file(source_path)
        if not is_valid:
            logger.warning(f"输入文件验证失败: {error}")
        else:
            # 尝试从缓存获取
            cached_result = prediction_cache.get(
                str(source_path),
                conf=conf,
                iou=iou,
                model_path=str(model_path) if model_path is not None else None,
                device=str(device),
                imgsz=int(imgsz) if imgsz is not None else None,
            )
            if cached_result is not None:
                logger.info("✓ 使用缓存结果")
                results = cached_result
                update_prediction_stat("cache_hits", 1)
            else:
                # 缓存未命中，执行预测
                results = loaded_model.predict(
                    source, save=save, conf=conf, iou=iou, device=device, imgsz=imgsz
                )

                # ✅ 新增：推理结果去重（如果启用）
                deduplication_enabled = config.get(
                    "prediction.deduplication.enabled", default=False
                )
                if deduplication_enabled and results:
                    try:
                        from yolov8.utils.detection_deduplicator import (
                            create_detection_deduplicator,
                        )

                        dedup_config = config.get(
                            "prediction.deduplication", default={}
                        )
                        deduplicator = create_detection_deduplicator(
                            iou_threshold=dedup_config.get("iou_threshold", 0.5),
                            conf_threshold=dedup_config.get("conf_threshold", 0.25),
                            class_aware=dedup_config.get("class_aware", True),
                            keep_highest_conf=dedup_config.get(
                                "keep_highest_conf", True
                            ),
                            logger=logger,
                        )
                        # 对每个结果去重
                        for i, result in enumerate(results):
                            results[i] = deduplicator.deduplicate_yolo_results(result)
                        logger.debug("预测结果已去重")
                    except Exception as e:
                        logger.warning(f"推理结果去重失败: {e}")

                # 保存到缓存
                prediction_cache.set(
                    str(source_path),
                    results,
                    conf=conf,
                    iou=iou,
                    model_path=str(model_path) if model_path is not None else None,
                    device=str(device),
                    imgsz=int(imgsz) if imgsz is not None else None,
                )
                logger.debug("预测结果已缓存")
                update_prediction_stat("cache_misses", 1)
    elif source_path.is_dir() and resume_enabled:
        # ✅ 增强：批量处理时跳过已处理的文件
        remaining_files = [f for f in image_files if f.stem not in processed_files]

        if len(remaining_files) < len(image_files):
            logger.info(
                f"跳过 {len(image_files) - len(remaining_files)} 个已处理文件，剩余 {len(remaining_files)} 个文件"
            )

        if remaining_files:
            # ✅ 新增：批量优化器（如果启用）
            batch_optimizer = init_batch_optimizer(config, device, logger)

            # 批量预测剩余文件
            results = []
            # ✅ 新增：推理结果去重（如果启用）
            deduplication_enabled = config.get(
                "prediction.deduplication.enabled", default=False
            )
            deduplicator = None
            if deduplication_enabled:
                try:
                    from yolov8.utils.detection_deduplicator import (
                        create_detection_deduplicator,
                    )

                    dedup_config = config.get("prediction.deduplication", default={})
                    deduplicator = create_detection_deduplicator(
                        iou_threshold=dedup_config.get("iou_threshold", 0.5),
                        conf_threshold=dedup_config.get("conf_threshold", 0.25),
                        class_aware=dedup_config.get("class_aware", True),
                        keep_highest_conf=dedup_config.get("keep_highest_conf", True),
                        logger=logger,
                    )
                except Exception as e:
                    logger.warning(f"推理结果去重初始化失败: {e}")

            # 使用批量优化器处理（如果启用）
            if batch_optimizer:
                import time

                def predict_batch(image_paths):
                    """批量预测函数"""
                    batch_results = []
                    for img_path in image_paths:
                        try:
                            result = loaded_model.predict(
                                str(img_path),
                                save=save,
                                conf=conf,
                                iou=iou,
                                device=device,
                                imgsz=imgsz,
                            )
                            # 应用去重
                            if deduplicator and result:
                                result = [
                                    deduplicator.deduplicate_yolo_results(r)
                                    for r in result
                                ]
                            batch_results.extend(
                                result if isinstance(result, list) else [result]
                            )
                        except Exception as e:
                            logger.error(f"处理文件 {img_path} 失败: {e}")
                    return batch_results

                # 使用批量优化器优化批量大小
                logger.info(
                    f"使用优化的批量大小: {batch_optimizer.current_batch_size}"
                )

                # 游标循环会在动态批量变化后从正确位置继续，不跳过文件。
                batch_index = 0
                while batch_index < len(remaining_files):
                    active_batch_size = batch_optimizer.current_batch_size
                    batch_files = remaining_files[
                        batch_index : batch_index + active_batch_size
                    ]
                    batch_start_time = time.time()
                    batch_results = predict_batch(batch_files)
                    batch_elapsed = max(time.time() - batch_start_time, 1e-6)
                    results.extend(batch_results)
                    batch_index += len(batch_files)

                    # 更新进度
                    if progress_tracker:
                        progress_tracker.update(len(batch_files))

                    # 动态调整批量大小
                    if batch_optimizer.config.auto_adjust:
                        # 计算吞吐（images/sec）与显存占用（0~1）
                        current_throughput = len(batch_files) / batch_elapsed
                        current_memory_usage = 0.0
                        try:
                            if torch.cuda.is_available():
                                device_index = (
                                    device.index
                                    if getattr(device, "index", None) is not None
                                    else 0
                                )
                                allocated = torch.cuda.memory_allocated(device_index)
                                total = torch.cuda.get_device_properties(
                                    device_index
                                ).total_memory
                                if total > 0:
                                    current_memory_usage = allocated / total
                        except Exception:
                            logger.debug(
                                "计算GPU显存占用失败（将使用0.0）", exc_info=True
                            )

                        batch_optimizer.adjust_batch_size_dynamically(
                            current_memory_usage=current_memory_usage,
                            current_throughput=current_throughput,
                        )
            else:
                # 不使用批量优化器，逐个处理
                for img_file in remaining_files:
                    try:
                        result = loaded_model.predict(
                            str(img_file),
                            save=save,
                            conf=conf,
                            iou=iou,
                            device=device,
                            imgsz=imgsz,
                        )

                        # 应用去重
                        if deduplicator and result:
                            result = [
                                deduplicator.deduplicate_yolo_results(r) for r in result
                            ]
                        results.extend(result if isinstance(result, list) else [result])

                        # 更新进度
                        if progress_tracker:
                            progress_tracker.update(1)
                    except Exception as e:
                        logger.error(f"处理文件 {img_file} 失败: {e}")
                        if progress_tracker:
                            progress_tracker.update(0, failed=1)
        else:
            logger.info("所有文件已处理完成")
            results = []
    else:
        # 批量处理或缓存未启用，直接预测
        import time

        start_time = time.time()

        # ✅ 新增：如果是目录且启用批量优化，使用批量优化器
        batch_optimizer = (
            init_batch_optimizer(config, device, logger)
            if source_path.is_dir()
            else None
        )

        try:
            if batch_optimizer and source_path.is_dir():
                # 使用批量优化器处理目录
                def predict_optimized_batch(batch_files):
                    return loaded_model.predict(
                        [str(f) for f in batch_files],
                        save=save,
                        conf=conf,
                        iou=iou,
                        device=device,
                        imgsz=imgsz,
                    )

                results = batch_optimizer.optimize_batch_processing(
                    image_files,
                    predict_optimized_batch,
                )
            else:
                # 单个文件或未启用批量优化
                results = loaded_model.predict(
                    source, save=save, conf=conf, iou=iou, device=device, imgsz=imgsz
                )
            update_prediction_stat("successful_predictions", 1)
        except Exception:
            update_prediction_stat("failed_predictions", 1)
            raise

    # ✅ 播报检测结果（如果启用TTS）
    if tts_announcer and results:
        try:
            import time

            # 对于批量图片，播报每张图片的检测结果
            if isinstance(results, list):
                for _index, result in enumerate(results):
                    if result is not None:
                        tts_announcer.announce_detections([result], time.time())
                        # 避免播报过快，添加短暂延迟
                        time.sleep(0.5)
            else:
                # 单张图片
                tts_announcer.announce_detections([results], time.time())
        except Exception as e:
            logger.warning(f"TTS播报失败: {e}")

    # ✅ 新增：记录检测结果到数据库（如果启用）
    recorder = None
    if config.get("detection_recorder.enabled", default=False):
        try:
            from yolov8.utils.detection_recorder import create_recorder

            recorder = create_recorder(config_manager=config)
            logger.info("✓ 检测结果记录功能已启用")
        except Exception as e:
            logger.warning(f"检测结果记录器初始化失败: {e}")

    # ✅ 新增：记录检测结果
    if recorder and results:
        try:
            record_start_time = time.time()

            # 处理单个或多个结果
            results_list = results if isinstance(results, list) else [results]

            for result in results_list:
                if result is None:
                    continue

                processing_time = time.time() - record_start_time
                fps = 1.0 / processing_time if processing_time > 0 else None

                recorder.record_detection(
                    results=result,
                    source_type="image",
                    source_path=source,
                    model_path=model_path,
                    model_name=Path(model_path).name,
                    conf_threshold=conf,
                    iou_threshold=iou,
                    processing_time=processing_time,
                    fps=fps,
                    device=device,
                )
        except Exception as e:
            logger.warning(f"记录检测结果失败: {e}")

    # ✅ 新增：导出检测结果（如果启用）
    # 允许通过外部参数覆盖导出格式
    effective_export_format = export_format or config.get(
        "prediction.export_format", default=None
    )
    if effective_export_format and results:
        try:
            export_results(
                results,
                model_path,
                source,
                effective_export_format,
                config,
                logger,
                path_helper,
            )
        except Exception as e:
            logger.warning(f"导出检测结果失败: {e}")

    # ✅ 新增：更新预测统计
    prediction_time = time.time() - prediction_start
    update_prediction_stat("total_prediction_time", prediction_time)

    # 统计检测结果和处理的图像数
    total_detections = 0
    images_processed = 0
    if results:
        results_list = results if isinstance(results, list) else [results]
        images_processed = len(results_list)
        update_prediction_stat("total_images_processed", images_processed)
        for result in results_list:
            if (
                result is not None
                and hasattr(result, "boxes")
                and result.boxes is not None
            ):
                detections_count = len(result.boxes)
                total_detections += detections_count
                update_prediction_stat("total_detections", detections_count)

    # ✅ 增强：输出预测统计信息
    import time

    total_time = (
        time.time() - start_time if "start_time" in locals() else prediction_time
    )

    logger.info("=" * 50)
    logger.info("预测完成")
    path_helper = _get_path_helper()
    if path_helper is None:
        logger.warning("路径管理器未初始化，无法获取输出目录")
        output_dir = "runs/detect"
    else:
        output_dir = str(path_helper.get_predict_output_dir())
    logger.info(f"检测结果保存在 {output_dir} 目录下")

    # ✅ 增强：显示统计信息（使用格式化工具）
    if total_time > 0:
        from yolov8.utils.format_utils import format_duration, format_fps, format_number

        stats_snapshot = get_prediction_stats_snapshot()
        total_predictions = stats_snapshot["total_predictions"]
        total_images_processed = stats_snapshot["total_images_processed"]
        total_detections = stats_snapshot["total_detections"]
        cache_hits = stats_snapshot["cache_hits"]
        cache_misses = stats_snapshot["cache_misses"]

        logger.info(f"总耗时: {format_duration(total_time)}")

        if source_path.is_dir():
            total_files = len(image_files)
            if total_files > 0:
                avg_time = total_time / total_files
                fps = total_files / total_time if total_time > 0 else 0
                logger.info(
                    f"处理文件数: {format_number(total_files)}, 平均耗时: {format_duration(avg_time)}, 处理速度: {format_fps(fps)}"
                )
        else:
            fps = 1.0 / total_time if total_time > 0 else 0
            logger.info(f"处理速度: {format_fps(fps)}")

        if total_predictions > 0:
            logger.info(
                f"预测统计: 总预测次数={total_predictions}, 成功={stats_snapshot['successful_predictions']}, 失败={stats_snapshot['failed_predictions']}"
            )
            logger.info(
                f"平均单次预测耗时: {format_duration(stats_snapshot['total_prediction_time'] / total_predictions)}"
            )

        if total_images_processed > 0:
            logger.info(
                f"图像统计: 总图像数={total_images_processed}, 总检测数={total_detections}, 平均每图检测数={total_detections / total_images_processed:.2f}"
            )

        if (cache_hits + cache_misses) > 0:
            hit_rate = cache_hits / (cache_hits + cache_misses)
            logger.info(
                f"缓存统计: 命中={cache_hits}, 未命中={cache_misses}, 命中率={hit_rate:.1%}"
            )

    logger.info("=" * 50)


def async_predict(
    image_paths: List[str],
    model_path: Optional[str] = None,
    max_workers: Optional[int] = None,
    **predict_kwargs,
) -> List[Any]:
    """
    异步批量预测（增强版：新增功能）

    注意:
        - 依赖可选模块 `yolov8.utils.parallel_inference`
        - 如果该模块不可用，将抛出 RuntimeError 并在日志中给出提示
    """
    logger.info(f"开始异步预测 {len(image_paths)} 张图像")

    try:
        from yolov8.utils.parallel_inference import ParallelInference
    except ImportError as exc:
        logger.error(
            "异步预测所需模块 yolov8.utils.parallel_inference 不可用，请检查是否已安装相关依赖"
        )
        raise RuntimeError("并行推理模块不可用，无法执行 async_predict") from exc

    if model_path is None:
        path_helper = _get_path_helper()
        if path_helper is None:
            logger.error("路径管理器未初始化")
            raise RuntimeError("路径管理器未初始化")
        model_path = str(
            get_inference_model_path(
                _get_config(), str(path_helper.get_model_path("predict"))
            )
        )

    if max_workers is None:
        import os

        max_workers = min(len(image_paths), os.cpu_count() or 1)

    # 使用并行推理器
    parallel_inference = ParallelInference(
        model_path=model_path,
        num_workers=max_workers,
        use_multiprocessing=False,  # 使用多线程而不是多进程
        logger=logger,
    )

    try:
        results = parallel_inference.predict_batch(image_paths, **predict_kwargs)
        logger.info(f"异步预测完成: {len(results)} 个结果")
        return results
    finally:
        parallel_inference.cleanup()


# 退出代码常量
EXIT_CODE_USER_INTERRUPT = 130  # 用户中断（Ctrl+C）
EXIT_CODE_ERROR = 1  # 一般错误

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # ✅ 使用已初始化的logger（从common_init获取），避免重复导入
        logger.warning("预测被用户中断")
        sys.exit(EXIT_CODE_USER_INTERRUPT)
    except Exception as e:
        logger.error(f"预测过程中发生错误: {e}", exc_info=True)
        sys.exit(EXIT_CODE_ERROR)

# 检测结果将保存在 runs/detect/predict 目录下，包含带有边界框的图像

# 预测脚本功能说明：
# 1. 对单张图片或图片目录进行目标检测
# 2. 支持批量处理多张图片
# 3. 保存检测结果到指定目录
#
# - 所有路径和参数都在 config.yaml / yolov8/config.yaml 中配置
# - 一般情况下只需修改配置文件，无需修改此代码文件
# - 模型与权重路径：查看配置中的 model.* 段（如 type / device / imgsz 等）
# - 图像与输出路径：查看配置中的 paths.* 段（如 images / output / temp / videos 等）
# - 预测相关参数：查看配置中的 prediction.* 段（如 conf / iou / cache / export_format 等）
