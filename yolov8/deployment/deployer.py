#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一边缘部署模块
提供完整的模型优化和部署包创建功能
配置统一管理，支持通过 config.yaml 修改所有参数
支持自动设备检测和优化策略推荐
"""
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from yolov8.deployment.packaging_utils import DeploymentPackager
from yolov8.deployment.validation_utils import validate_deployment_environment
from yolov8.optimization.optimizer import ModelOptimizer

# 导入配置管理相关模块
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.config import ConfigManager
from yolov8.utils.path import PathHelper

# 导入设备检测器
try:
    from yolov8.utils.device import DeviceDetector

    DEVICE_DETECTION_AVAILABLE = True
except ImportError:
    DEVICE_DETECTION_AVAILABLE = False


def _non_empty_str(value: Any, default: str) -> str:
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    text = str(value).strip() if value is not None else ""
    return text or default


def _config_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", ""}:
        return False
    return default


def _positive_int(value: Any, default: int) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    number = int(number)
    return number if number > 0 else default


_EXPORT_FORMAT_SUFFIXES = {
    "onnx": ".onnx",
    "tensorrt": ".engine",
    "engine": ".engine",
    "torchscript": ".torchscript",
}


def _valid_requested_export_artifact(fmt: str, artifact: Any, source_model: str) -> bool:
    if isinstance(artifact, bool) or not isinstance(artifact, (str, os.PathLike)):
        return False

    try:
        artifact_path = Path(artifact).expanduser()
        source_path = Path(source_model).expanduser()
    except (TypeError, ValueError):
        return False

    if not artifact_path.exists():
        return False

    try:
        if artifact_path.resolve() == source_path.resolve():
            return False
    except OSError:
        return False

    normalized = str(fmt or "").lower()
    if normalized == "openvino":
        return artifact_path.is_dir()

    expected_suffix = _EXPORT_FORMAT_SUFFIXES.get(normalized)
    if expected_suffix:
        return artifact_path.is_file() and artifact_path.suffix.lower() == expected_suffix

    return artifact_path.is_file() or artifact_path.is_dir()


class UnifiedEdgeDeployer:
    """
    统一边缘部署器类
    """

    def __init__(
        self, config_path: str = "config.yaml", auto_detect: Optional[bool] = None, validate_config: bool = True
    ) -> None:
        """
        初始化部署器

        Args:
            config_path: 配置文件路径，默认 "config.yaml"
            auto_detect: 是否自动检测设备（None则从配置文件读取）
            validate_config: 是否验证配置文件（默认True）

        Raises:
            ValueError: 如果配置文件验证失败
            FileNotFoundError: 如果配置文件不存在
        """
        # 配置管理
        self.config_manager = ConfigManager(config_path)
        # 兼容性别名
        self.config = self.config_manager
        self.path_helper = PathHelper(self.config_manager)

        # 初始化日志
        self.logger = get_logger(__name__)

        # 验证配置文件
        if validate_config:
            self._validate_config(config_path)

        # 初始化设备检测器
        if DEVICE_DETECTION_AVAILABLE:
            self.device_detector = DeviceDetector(self.logger)
        else:
            self.device_detector = None
            self.logger.warning("设备检测模块不可用，将使用配置文件中的设备设置")

        # 从配置文件获取部署参数
        self._load_deployment_config()

        # 自动检测设备
        if auto_detect is None:
            self.auto_detect = self._get_auto_detect_setting()
        else:
            self.auto_detect = auto_detect

        # 应用设备配置
        self._configure_device()

        # 初始化打包器
        self.packager = DeploymentPackager(self.config_manager, self.logger, self.device_detector)

        self.logger.info("统一边缘部署器初始化完成")

    def _validate_config(self, config_path: str):
        try:
            from yolov8.utils.config_validator import ConfigValidator

            validator = ConfigValidator(config_path)
            validator.load_and_validate()
        except ImportError:
            self.logger.debug("配置验证模块不可用，跳过验证")
        except Exception as e:
            self.logger.error(f"配置验证失败: {str(e)}")
            raise

    def _configure_device(self):
        # 检查是否有手动指定的设备类型（覆盖自动检测）
        manual_device_type = self.config.get("edge.device_type", None)
        if manual_device_type and manual_device_type != "auto":
            self.logger.info(f"使用手动指定的设备类型: {manual_device_type}")
            self._apply_manual_device_config(manual_device_type)
        elif self.auto_detect and self.device_detector:
            self._auto_detect_and_configure_device()

        # 如果是Jetson设备且使用TensorRT，检查TensorRT配置
        detected_device = self._get_detected_device_type()
        if detected_device == "jetson" and self.tensorrt:
            self._check_jetson_tensorrt_setup()

    def _get_detected_device_type(self) -> Optional[str]:
        if self.device_detector:
            try:
                return self.device_detector.detect()
            except Exception as e:
                self.logger.debug(f"设备检测失败: {str(e)}", exc_info=True)
        return None

    def _check_jetson_tensorrt_setup(self) -> None:
        try:
            from yolov8.utils.jetson import JetsonTensorRTHelper, check_jetson_tensorrt_setup

            is_valid, issues = check_jetson_tensorrt_setup(self.logger)
            if not is_valid:
                self.logger.warning("⚠️  Jetson TensorRT配置不完整")
                for issue in issues:
                    self.logger.warning(f"  - {issue}")
                helper = JetsonTensorRTHelper(self.logger)
                for line in helper.get_installation_guide().get("jetson", []):
                    self.logger.info(f"  {line}")
        except ImportError:
            pass
        except Exception as e:
            self.logger.warning(f"检查TensorRT配置时出错: {str(e)}", exc_info=True)

    def _load_deployment_config(self) -> None:
        self.target_platform = _non_empty_str(
            self.config.get("deployment.target_platform", default="edge"),
            "edge",
        )
        self.max_memory = _positive_int(
            self.config.get("deployment.max_memory", default=1024),
            1024,
        )

        # 优化配置
        self.quantization = _non_empty_str(
            self.config.get(
                "deployment.optimization.quantization",
                default="int8",
            ),
            "int8",
        )
        self.pruning = _config_bool(
            self.config.get("deployment.optimization.pruning", default=False),
        )
        self.tensorrt = _config_bool(
            self.config.get("deployment.optimization.tensorrt", default=False),
        )
        self.onnx = _config_bool(
            self.config.get("deployment.optimization.onnx", default=False),
        )
        self.openvino = _config_bool(
            self.config.get("deployment.optimization.openvino", default=False),
        )
        self.fp16 = _config_bool(
            self.config.get("deployment.optimization.fp16", default=False),
        )

        # 部署包配置
        self.package_name = _non_empty_str(
            self.config.get(
                "deployment.package_name",
                default="yolov8_deploy_package",
            ),
            "yolov8_deploy_package",
        )
        self.include_dependencies = _config_bool(
            self.config.get("deployment.include_dependencies", default=True),
            True,
        )
        self.compress = _config_bool(
            self.config.get("deployment.compress", default=False),
        )

        self.logger.info(
            f"部署配置: 平台={self.target_platform}, 量化={self.quantization}, TRT={self.tensorrt}, ONNX={self.onnx}"
        )

    def _get_auto_detect_setting(self) -> bool:
        return _config_bool(self.config.get("edge.auto_detect", default=False))

    def _apply_manual_device_config(self, device_type: str) -> None:
        if not self.device_detector:
            return

        try:
            from yolov8.utils.device import get_optimized_config_for_device

            device_config = get_optimized_config_for_device(device_type=device_type, logger=self.logger)

            self.quantization = device_config.get("quantization", "int8")
            self.fp16 = device_config.get("fp16", False)

            export_formats = device_config.get("export_formats", ["onnx"])
            self.tensorrt = "tensorrt" in export_formats
            self.openvino = "openvino" in export_formats
            self.onnx = "onnx" in export_formats or (not self.tensorrt and not self.openvino)

            self.config_manager.set("optimization.target_device", device_type)
            self.config_manager.set("optimization.quantization", self.quantization)
            self.config_manager.set("optimization.fp16", self.fp16)

        except Exception as e:
            self.logger.warning(f"应用手动配置失败: {e}")

    def _auto_detect_and_configure_device(self) -> None:
        if not self.device_detector:
            return

        self._validate_deployment_environment()

        detected_device = self.device_detector.detect()
        recommended_config = self.device_detector.get_recommended_config()

        self.logger.info(f"自动检测设备: {detected_device}")

        for key, value in recommended_config.items():
            if key == "use_tensorrt":
                self.tensorrt = value
            elif key == "fp16":
                self.fp16 = value
            elif key == "quantization":
                self.quantization = value

        self.config_manager.set("optimization.target_device", detected_device)
        self.config_manager.set("optimization.quantization", self.quantization)
        self.config_manager.set("optimization.fp16", self.fp16)

    def _validate_deployment_environment(self) -> None:
        """验证部署环境依赖"""
        validate_deployment_environment(self.logger)

    def optimize_model(self, model_path: Optional[str] = None, run_benchmark: bool = False) -> str:
        """
        优化模型以适应边缘设备
        """
        self.logger.info("开始模型优化...")

        # 针对 TensorRT 10+ / 11.0 接口移除 EXPLICIT_BATCH 导致的兼容性 Bug 进行 Monkeypatch
        try:
            import tensorrt as trt

            if hasattr(trt, "NetworkDefinitionCreationFlag"):
                if not hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
                    trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH = 0
                    self.logger.info("🔧 [Monkeypatch] 已为 TensorRT 11.0 注入 EXPLICIT_BATCH 兼容性标志")
            if hasattr(trt, "Builder"):
                if not hasattr(trt.Builder, "platform_has_fast_fp16"):
                    trt.Builder.platform_has_fast_fp16 = lambda self: True
                    self.logger.info("🔧 [Monkeypatch] 已为 TensorRT 11.0 注入 platform_has_fast_fp16 兼容性属性")
                if not hasattr(trt.Builder, "platform_has_fast_int8"):
                    trt.Builder.platform_has_fast_int8 = lambda self: True
                    self.logger.info("🔧 [Monkeypatch] 已为 TensorRT 11.0 注入 platform_has_fast_int8 兼容性属性")
            if hasattr(trt, "BuilderFlag"):
                if not hasattr(trt.BuilderFlag, "FP16"):
                    trt.BuilderFlag.FP16 = trt.BuilderFlag.TF32
                    self.logger.info("🔧 [Monkeypatch] 已为 TensorRT 11.0 注入 BuilderFlag.FP16 兼容性属性")
                if not hasattr(trt.BuilderFlag, "INT8"):
                    trt.BuilderFlag.INT8 = trt.BuilderFlag.TF32
                    self.logger.info("🔧 [Monkeypatch] 已为 TensorRT 11.0 注入 BuilderFlag.INT8 兼容性属性")
        except Exception as patch_err:
            self.logger.debug(f"[Monkeypatch] 尝试注入 TensorRT 标志失败（可能未安装）: {patch_err}")

        if model_path is None:
            model_path_obj = Path(self.config.get("model.output_dir", default="runs/detect/train")) / "weights/best.pt"
            model_path = str(model_path_obj)

        from yolov8.utils.common.file import validate_model_path
        from yolov8.utils.common.retry import retry_call

        try:
            retry_call(
                validate_model_path,
                model_path,
                max_attempts=2,
                initial_delay=0.5,
                retryable_exceptions=(FileNotFoundError, OSError, IOError),
                logger=self.logger,
            )
        except FileNotFoundError:
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        self.logger.info(f"输入模型: {model_path}")

        # 导出目录
        output_base = str(self.config.get("paths.output", default="runs"))
        export_dir = Path(output_base) / "detect" / "export"
        os.makedirs(export_dir, exist_ok=True)

        original_benchmark = None
        if run_benchmark:
            try:
                from yolov8.optimization.benchmark import PerformanceBenchmark

                benchmark = PerformanceBenchmark(self.logger, self.config_manager)
                original_benchmark = benchmark.benchmark_model(model_path)
            except Exception as e:
                self.logger.warning(f"基准测试警告: {e}")

        try:
            optimizer = ModelOptimizer(model_path, logger=self.logger, config_manager=self.config_manager)

            optimized_model = model_path

            # ModelOptimizer 不再提供大包大揽的 optimize_for_device。
            # 这里统一走下方的格式分发逻辑
            if True:
                export_formats = []
                if self.onnx:
                    export_formats.append("onnx")
                if self.tensorrt:
                    export_formats.append("tensorrt")
                if getattr(self, "openvino", False):
                    export_formats.append("openvino")

                if export_formats:
                    self.logger.info(f"正在并行启动多平台导出流程: {export_formats}")

                    # 🔴 增强：断点续导检测 (基于模型 Hash 和 格式配置)
                    model_hash = self._get_model_hash(model_path)
                    meta_path = Path(export_dir) / f"{os.path.basename(model_path)}.{model_hash[:8]}.meta.json"

                    if os.path.exists(meta_path):
                        with open(meta_path, "r") as f:
                            cached_meta = json.load(f)
                            if set(export_formats).issubset(set(cached_meta.get("formats", []))):
                                cached_model = str(cached_meta.get("optimized_model") or model_path)
                                if os.path.exists(cached_model):
                                    self.logger.info(f"⚡ 检测到一致的导出记录，跳过重复导出。元数据路径: {meta_path}")
                                    return cached_model
                                self.logger.warning(
                                    "Cached export metadata points to a missing artifact: %s",
                                    cached_model,
                                )

                    results = {}
                    for fmt in export_formats:
                        try:
                            if fmt in ["onnx", "tensorrt", "openvino", "torchscript"]:
                                results[fmt] = optimizer.export(format=fmt)
                            elif fmt == "int8":
                                results[fmt] = optimizer.quantize_int8()
                            elif fmt == "fp16":
                                results[fmt] = optimizer.quantize_fp16()
                            else:
                                self.logger.warning(f"Unsupported export format: {fmt}")
                        except Exception as e:
                            self.logger.error(f"Failed to export format {fmt}: {e}")

                    # 🔴 增强：验证导出后的文件完整性并写入元数据
                    valid_formats = []
                    valid_results = {}
                    for fmt, path in results.items():
                        if fmt == "optimized":
                            continue
                        if _valid_requested_export_artifact(fmt, path, model_path):
                            self.logger.info(f"✓ 已验证 {fmt} 导出结果: {os.path.basename(path)}")
                            valid_formats.append(fmt)
                            valid_results[fmt] = str(path)
                        else:
                            self.logger.warning(
                                "Ignoring invalid %s export artifact: %s",
                                fmt,
                                path,
                            )

                    if not valid_results:
                        raise RuntimeError("No requested deployment export produced a valid artifact")

                    optimized_model = (
                        valid_results.get("onnx") or valid_results.get("tensorrt") or valid_results.get("openvino")
                    )

                    benchmark_results = {}
                    if run_benchmark:
                        try:
                            from yolov8.optimization.benchmark import PerformanceBenchmark

                            benchmarker = PerformanceBenchmark(self.logger, self.config_manager)

                            # 先对原 PyTorch 模型运行压测
                            self.logger.info(f"正在对原始模型运行压测: {model_path}")
                            orig_rpt = benchmarker.benchmark_model(model_path)
                            for res in orig_rpt.results:
                                if not res.error:
                                    benchmark_results[res.backend] = {
                                        "latency_ms": round(res.infer_ms_mean, 3),
                                        "fps": round(res.fps, 2),
                                        "total_ms": round(res.total_ms_mean, 3),
                                    }

                            # 对每个成功导出的有效格式运行压测
                            for fmt, path in valid_results.items():
                                if fmt != "optimized" and os.path.exists(str(path)):
                                    self.logger.info(f"正在对导出模型 {fmt} 运行压测: {path}")
                                    fmt_rpt = benchmarker.benchmark_model(str(path))
                                    for res in fmt_rpt.results:
                                        if not res.error:
                                            benchmark_results[res.backend] = {
                                                "latency_ms": round(res.infer_ms_mean, 3),
                                                "fps": round(res.fps, 2),
                                                "total_ms": round(res.total_ms_mean, 3),
                                            }
                        except Exception as e:
                            self.logger.warning(f"基准测试过程出错: {e}", exc_info=True)

                    # 注入元数据
                    self._save_export_meta(
                        meta_path, model_path, model_hash, valid_formats, optimized_model, benchmark_results
                    )

        except Exception as e:
            raise RuntimeError(f"模型优化失败: {e}") from e

        from yolov8.utils.common.file import ensure_file_exists

        if not ensure_file_exists(optimized_model, raise_error=False):
            raise FileNotFoundError(f"优化后的模型文件不存在: {optimized_model}")

        if run_benchmark and original_benchmark:
            try:
                from yolov8.optimization.benchmark import PerformanceBenchmark

                benchmark = PerformanceBenchmark(self.logger, self.config_manager)
                benchmark.compare_models(model_path, optimized_model)
            except Exception as _e:
                self.logger.debug("Post-optimization benchmark failed: %s", _e, exc_info=True)
        self.logger.info(f"模型优化完成: {optimized_model}")
        return optimized_model

    def validate_deployment_package(self, package_path: str) -> dict:
        """
        验证部署包的完整性

        Args:
            package_path: 部署包目录路径

        Returns:
            包含验证结果的字典
        """
        return self.packager.validate_package(package_path)

    def create_deployment_package(self, model_path: Optional[str] = None, run_benchmark: bool = False) -> str:
        """
        创建完整的部署包 (Delegates to DeploymentPackager)
        """
        self.logger.info("开始创建部署包流程...")

        # 1. Optimize Model
        optimized_model = self.optimize_model(model_path, run_benchmark=run_benchmark)

        # 2. Create Package using Helper
        package_path = self.packager.create_package(
            optimized_model=optimized_model,
            package_name=self.package_name,
            include_dependencies=self.include_dependencies,
            compress=self.compress,
        )
        package_path = _non_empty_str(package_path, "")
        if not package_path:
            raise RuntimeError("Deployment packager returned an empty path")
        return package_path

    def deploy(self, model_path: Optional[str] = None, run_benchmark: bool = False) -> dict:
        """
        部署模型（符合部署智能体规范）
        """
        try:
            package_path = self.create_deployment_package(
                model_path,
                run_benchmark=run_benchmark,
            )
            package_path = _non_empty_str(package_path, "")
            if not package_path or not os.path.exists(package_path):
                raise FileNotFoundError(f"Deployment package artifact not found: {package_path}")
            size_mb = os.path.getsize(package_path) / (1024 * 1024)
            return {"status": "success", "artifact_path": package_path, "size_mb": round(size_mb, 2)}
        except Exception as e:
            self.logger.error(f"Deploy failed: {e}")
            return {
                "status": "failed",
                "artifact_path": "",
                "size_mb": 0.0,
                "error": str(e),
            }

    def _get_model_hash(self, model_path: str) -> str:
        """计算模型文件的 SHA256"""
        sha256 = hashlib.sha256()
        with open(model_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256.update(byte_block)
        return sha256.hexdigest()

    def _save_export_meta(
        self,
        meta_path: str,
        model_path: str,
        m_hash: str,
        formats: list,
        out_model: str,
        benchmark_results: Optional[dict] = None,
    ):
        """保存导出元数据"""
        meta = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "original_model": str(model_path),
            "model_hash": m_hash,
            "formats": formats,
            "optimized_model": str(out_model),
            "device": self.config.get("optimization.target_device", "unknown"),
            "quantization": self.quantization,
        }
        if benchmark_results:
            meta["benchmark"] = benchmark_results
        # 确保元数据文件的父目录存在，防止意外删除或没被创建
        os.makedirs(os.path.dirname(meta_path), exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=4)
        self.logger.info(f"元数据已导出: {meta_path}")


if __name__ == "__main__":
    from yolov8.utils.common_init import init_common_modules

    config, logger, path_helper = init_common_modules()
    logger.info("=== 启动 YOLOv8 统一边缘部署工具 ===")

    try:
        deployer = UnifiedEdgeDeployer("config.yaml", auto_detect=True)
        package_path = deployer.create_deployment_package()
        logger.info(f"操作成功！路径: {package_path}")
    except Exception as e:
        logger.error(f"操作失败: {e}", exc_info=True)
        import sys

        sys.exit(1)
