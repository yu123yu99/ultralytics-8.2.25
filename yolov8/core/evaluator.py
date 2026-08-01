#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型评估工具
提供模型性能评估、多模型对比和评估报告生成功能
"""

import sys
from pathlib import Path
from typing import Any, Dict, Optional

# 暴露 YOLO 为顶层符号，使 patch('yolov8.core.evaluator.YOLO') 可以工作
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[misc,assignment]

# ✅ 统一初始化通用模块
from yolov8.utils.common_init import init_common_modules
from yolov8.utils.common.error_management import handle_model_errors
from yolov8.utils.common.file import validate_model_path
from yolov8.utils.yolo_family_adapter import (
    build_validation_metric_cards,
    extract_validation_metrics,
    format_validation_summary,
    infer_model_family,
    infer_model_task_type,
    load_yolo_family_model,
    primary_metric_value_from_metrics,
    task_type_to_label,
)
from yolov8.adapters.yolo_ecosystem_bridge import run_ecosystem_validation
from yolov8.utils.yolo_ecosystem_runtime import (
    EXTERNAL_YOLO_FAMILIES,
    discover_ecosystem_runtime,
)
from yolov8.utils.dataset_registry import resolve_active_dataset_config
from yolov8.utils.device_resolution import resolve_validation_device
from yolov8.core.evaluator_batch import install_model_evaluator_batch
from yolov8.core.evaluator_metrics import (
    _build_metric_payload,
    _build_speed_payload,
    _resolve_metric_rows,
)
from yolov8.core.evaluator_report import install_model_evaluator_report
from yolov8.core.evaluator_statistics import install_model_evaluator_statistics

# ✅ 统一初始化通用模块
config, logger, path_helper = init_common_modules()










class ModelEvaluator:
    """
    模型评估器
    评估模型性能并生成报告
    """

    def __init__(self, config_manager=None, model_path: Optional[str] = None, data_yaml: Optional[str] = None):
        """
        初始化评估器

        Args:
            config_manager: 配置管理器实例
            model_path: 可选的默认模型路径（供快捷构造使用）
            data_yaml: 可选的默认数据集配置路径（供快捷构造使用）
        """
        self.config = config_manager or config
        self.logger = logger
        # 可选预设路径（不影响 evaluate_model 中的参数传入）
        self._default_model_path = model_path
        self._default_data_yaml = data_yaml

        # ✅ 新增：评估统计
        self._total_evaluations = 0
        self._total_model_comparisons = 0
        self._total_evaluation_time = 0.0
        self._successful_evaluations = 0
        self._failed_evaluations = 0

    def evaluate_model(
        self,
        model_path: str,
        data_config: Optional[str] = None,
        imgsz: int = 640,
        batch: int = 16,
        workers: Optional[int] = None,
        device: str = "auto",
        conf_threshold: float = 0.001,
        iou_threshold: float = 0.6,
        save_json: bool = False,
        save_hybrid: bool = False,
        plots: bool = True,
        split: str = "val",
    ) -> Dict[str, Any]:
        """
        评估模型性能

        Args:
            model_path: 模型文件路径
            data_config: 数据集配置文件路径（None则从配置读取）
            imgsz: 图像尺寸
            batch: 批次大小
            workers: 数据加载线程数（None 时读取 validation.workers）
            device: 推理设备
            conf_threshold: 置信度阈值
            iou_threshold: IoU阈值
            save_json: 是否保存JSON格式结果
            save_hybrid: 是否保存混合格式结果
            plots: 是否生成图表
            split: 评估数据划分（train、val 或 test）

        Returns:
            评估结果字典
        """
        self.logger.info("=" * 60)
        self.logger.info("开始模型评估")
        self.logger.info("=" * 60)

        # ✅ 统一可选依赖处理：使用公共YOLO加载函数（带重试机制）
        from yolov8.utils.model_loader import load_yolo_module_with_retry

        # ✅ 延迟导入YOLO
        yolo_module, YOLO = load_yolo_module_with_retry(logger=self.logger)

        if yolo_module is None or YOLO is None:
            logger.error("无法导入ultralytics模块，请安装: pip install ultralytics")
            sys.exit(1)

        # 验证模型路径
        try:
            validate_model_path(model_path)
        except FileNotFoundError:
            self.logger.error(f"模型文件不存在: {model_path}")
            return {}

        # 获取数据集配置
        if data_config is None:
            data_config = resolve_active_dataset_config(config=self.config)

        if not data_config:
            self.logger.error("未配置评估数据集，请先在通用数据集页注册并设为默认，或传入 data.yaml。")
            return {}

        if not Path(data_config).exists():
            self.logger.error(f"数据集配置文件不存在: {data_config}")
            return {}

        device = resolve_validation_device(device)
        split = str(split or "").strip().lower()
        if split not in {"train", "val", "test"}:
            raise ValueError("评估数据划分必须是 train、val 或 test")
        if workers is None:
            workers = int(self.config.get("validation.workers", default=0))
        if workers < 0:
            raise ValueError("验证数据加载线程数不能小于 0")
        self.logger.info(f"模型路径: {model_path}")
        self.logger.info(f"数据集配置: {data_config}")
        self.logger.info(
            f"评估参数: imgsz={imgsz}, batch={batch}, workers={workers}, "
            f"device={device}, conf={conf_threshold}, iou={iou_threshold}, split={split}"
        )

        import time

        evaluation_start = time.time()
        self._total_evaluations += 1
        family = infer_model_family(model_path)
        task_type = infer_model_task_type(model_path)
        if family in EXTERNAL_YOLO_FAMILIES:
            if split != "val":
                self.logger.error("外部生态验证桥接当前仅支持 val 数据划分")
                return {}
            runtime = discover_ecosystem_runtime(family, config=self.config)
            if not runtime.can_val:
                self.logger.error(f"外部生态运行时暂不支持验证：{runtime.describe()}")
                return {}
            if task_type != "detect":
                self.logger.error(f"{runtime.display_name} 当前只接入了 detect 验证桥接")
                return {}

            try:
                external_result = run_ecosystem_validation(
                    runtime,
                    weights=model_path,
                    data=data_config,
                    imgsz=imgsz,
                    batch=batch,
                    device=device,
                    on_line=lambda line: self.logger.info(f"[ecosystem-val] {line}"),
                )
                self._successful_evaluations += 1
            except Exception as e:
                self.logger.error(f"评估失败: {e}")
                self._failed_evaluations += 1
                self._total_evaluation_time += time.time() - evaluation_start
                return {}

            self._total_evaluation_time += time.time() - evaluation_start
            extracted_metrics = {
                **external_result.metrics,
                "task_type": "detect",
                "task_label": task_type_to_label("detect"),
                "family": family,
                "version": runtime.display_name,
                "primary_metric_label": "mAP50",
                "display_metrics": build_validation_metric_cards(external_result.metrics, "detect"),
            }
            return {
                "model_path": model_path,
                "data_config": data_config,
                "task_type": "detect",
                "task_label": task_type_to_label("detect"),
                "family": family,
                "version": runtime.display_name,
                "display_metrics": extracted_metrics.get("display_metrics", []),
                "primary_metric_label": "mAP50",
                "primary_metric_value": primary_metric_value_from_metrics(extracted_metrics),
                "split": split,
                "metrics": _build_metric_payload(extracted_metrics),
                "speed": {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0},
            }

        # 加载模型
        model, profile = load_yolo_family_model(model_path)
        if not profile.supports_val:
            self.logger.error(f"当前模型不支持统一验证入口: {profile.capability_reason('validate')}")
            return {}

        # 执行评估
        self.logger.info("开始评估...")
        try:
            validation_kwargs = {
                "data": data_config,
                "imgsz": imgsz,
                "batch": batch,
                "workers": workers,
                "device": device,
                "conf": conf_threshold,
                "iou": iou_threshold,
                "save_json": save_json,
                "plots": plots,
                "verbose": True,
                "split": split,
            }
            if save_hybrid:
                validation_kwargs["save_hybrid"] = True
            metrics = model.val(**validation_kwargs)
            self._successful_evaluations += 1
        except Exception as e:
            self.logger.error(f"评估失败: {e}")
            self._failed_evaluations += 1
            self._total_evaluation_time += time.time() - evaluation_start
            return {}

        # ✅ 新增：更新统计
        self._total_evaluation_time += time.time() - evaluation_start

        # 提取评估指标
        results = {
            "model_path": model_path,
            "data_config": data_config,
            "split": split,
            "metrics": {
                "mAP50": float(metrics.box.map50) if hasattr(metrics, "box") and hasattr(metrics.box, "map50") else 0.0,
                "mAP50-95": float(metrics.box.map) if hasattr(metrics, "box") and hasattr(metrics.box, "map") else 0.0,
                "precision": float(metrics.box.mp) if hasattr(metrics, "box") and hasattr(metrics.box, "mp") else 0.0,
                "recall": float(metrics.box.mr) if hasattr(metrics, "box") and hasattr(metrics.box, "mr") else 0.0,
            },
            "speed": {
                "preprocess": (
                    float(metrics.speed["preprocess"])
                    if hasattr(metrics, "speed") and "preprocess" in metrics.speed
                    else 0.0
                ),
                "inference": (
                    float(metrics.speed["inference"])
                    if hasattr(metrics, "speed") and "inference" in metrics.speed
                    else 0.0
                ),
                "postprocess": (
                    float(metrics.speed["postprocess"])
                    if hasattr(metrics, "speed") and "postprocess" in metrics.speed
                    else 0.0
                ),
            },
        }
        extracted_metrics = extract_validation_metrics(
            metrics,
            task_type=profile.task_type,
            family=profile.family,
            version=profile.version,
        )
        results.update(
            {
                "task_type": profile.task_type,
                "task_label": profile.task_label,
                "family": profile.family,
                "version": profile.version,
                "display_metrics": extracted_metrics.get("display_metrics", []),
                "primary_metric_label": str(extracted_metrics.get("primary_metric_label", "mAP50") or "mAP50"),
                "primary_metric_value": primary_metric_value_from_metrics(extracted_metrics),
                "metrics": _build_metric_payload(extracted_metrics),
                "speed": _build_speed_payload(metrics),
            }
        )

        # ✅ 改进：自动记录到性能跟踪器（如果启用）
        try:
            performance_tracking_enabled = self.config.get("performance_tracking.enabled", default=False)
            if performance_tracking_enabled:
                from yolov8.utils.model_performance_tracker import ModelPerformanceTracker

                history_file = self.config.get("performance_tracking.history_file", default=None)
                alert_threshold = self.config.get("performance_tracking.alert_threshold", default=0.05)

                tracker = ModelPerformanceTracker(
                    model_path=model_path,
                    history_file=history_file,
                    alert_threshold=alert_threshold,
                    logger=self.logger,
                )

                # 计算FPS
                inference_time_ms = results["speed"]["inference"]
                fps = 1000.0 / inference_time_ms if inference_time_ms > 0 else 0.0

                # 记录性能指标
                tracker.record_metrics(
                    map50=results["metrics"]["mAP50"],
                    map50_95=results["metrics"]["mAP50-95"],
                    precision=results["metrics"]["precision"],
                    recall=results["metrics"]["recall"],
                    fps=fps,
                    inference_time=inference_time_ms / 1000.0,  # 转换为秒
                )
                self.logger.info("✓ 评估结果已记录到性能跟踪器")
        except Exception as e:
            self.logger.debug(f"记录性能跟踪失败: {e}")

        # ✅ 集成：保存评估结果到汇总报告
        try:
            from yolov8.utils.eval_report import EvalReportGenerator

            eval_config = {
                "imgsz": imgsz,
                "batch": batch,
                "conf_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
            }
            generator = EvalReportGenerator()
            generator.save_eval_result(model_path, results["metrics"], eval_config)
            self.logger.debug("评估结果已保存到汇总报告")
        except Exception as e:
            self.logger.debug(f"保存评估结果失败: {e}")

        # ✅ 集成：保存评估配置快照
        try:
            from yolov8.utils.config_snapshot import ConfigSnapshotManager

            snapshot_manager = ConfigSnapshotManager()
            snapshot_manager.save_snapshot(
                operation_type="eval",
                config=self.config._config if hasattr(self.config, "_config") else {},
                cli_args={
                    "model_path": model_path,
                    "imgsz": imgsz,
                    "batch": batch,
                    "split": split,
                },
                additional_info={"data_config": data_config, "metrics": results["metrics"]},
            )
            self.logger.debug("评估配置快照已保存")
        except Exception as e:
            self.logger.debug(f"保存配置快照失败: {e}")

        # 打印评估结果
        self.logger.info("=" * 60)
        self.logger.info("评估结果")
        self.logger.info("=" * 60)
        self.logger.info(format_validation_summary(results["metrics"]))
        for label, value in _resolve_metric_rows(results):
            if value is None:
                continue
            self.logger.info(f"{label}: {float(value):.4f}")
        self.logger.info(f"预处理时间: {results['speed']['preprocess']:.2f}ms")
        self.logger.info(f"推理时间: {results['speed']['inference']:.2f}ms")
        self.logger.info(f"后处理时间: {results['speed']['postprocess']:.2f}ms")
        self.logger.info("=" * 60)

        return results










install_model_evaluator_statistics(ModelEvaluator)
install_model_evaluator_batch(ModelEvaluator)
install_model_evaluator_report(ModelEvaluator)


@handle_model_errors
def main():
    """主函数（命令行接口）"""
    import argparse

    parser = argparse.ArgumentParser(description="YOLOv8 模型评估工具")
    parser.add_argument("--model", type=str, required=True, help="模型文件路径")
    parser.add_argument("--data", type=str, help="数据集配置文件路径")
    parser.add_argument("--compare", type=str, nargs="+", help="对比多个模型（提供多个模型路径）")
    parser.add_argument("--imgsz", type=int, default=640, help="图像尺寸")
    parser.add_argument("--batch", type=int, default=16, help="批次大小")
    parser.add_argument("--conf", type=float, default=0.001, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.6, help="IoU阈值")
    parser.add_argument("--device", type=str, default="auto", help="推理设备")
    parser.add_argument("--export", type=str, choices=["json", "txt", "markdown"], help="导出报告格式")
    parser.add_argument("--output", type=str, help="输出文件路径")

    args = parser.parse_args()

    evaluator = ModelEvaluator(config)

    if args.compare:
        # 对比模式
        model_paths = [args.model] + args.compare
        results = evaluator.compare_models(
            model_paths=model_paths,
            data_config=args.data,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
        )

        if args.export and args.output:
            evaluator.export_evaluation_report(results, args.output, args.export)
    else:
        # 单模型评估
        results = evaluator.evaluate_model(
            model_path=args.model,
            data_config=args.data,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
        )

        if args.export and args.output:
            evaluator.export_evaluation_report(results, args.output, args.export)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("评估被用户中断")
        sys.exit(130)
    except Exception as e:
        logger.error(f"评估过程中发生错误: {e}")
        sys.exit(1)
