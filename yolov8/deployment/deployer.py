#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一边缘部署模块
提供完整的模型优化和部署包创建功能
配置统一管理，支持通过 config.yaml 修改所有参数
支持自动设备检测和优化策略推荐
"""
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Optional

from yolov8.deployment.export_cache import (
    EXPORT_CACHE_SCHEMA_VERSION,
    build_artifact_integrity,
    build_export_request_snapshot,
    export_request_digest,
    sha256_file,
    verify_artifact_integrity,
    write_json_atomic,
)
from yolov8.deployment.packaging_utils import DeploymentPackager
from yolov8.deployment.tensorrt_cache import (
    build_tensorrt_runtime_fingerprint,
    evaluate_cached_tensorrt_engine,
)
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
        number = float(value)
        if math.isfinite(number) and number in {0.0, 1.0}:
            return bool(number)
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", ""}:
        return False
    return default


def _positive_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    number = int(number)
    return number if number > 0 else default


_EXPORT_FORMAT_SUFFIXES = {
    "onnx": (".onnx",),
    "tensorrt": (".engine",),
    "engine": (".engine",),
    "torchscript": (".torchscript", ".torchscript.pt"),
}


def _valid_requested_export_artifact(fmt: str, artifact: Any, source_model: str) -> bool:
    if isinstance(artifact, bool) or not isinstance(artifact, (str, os.PathLike)):
        return False

    try:
        artifact_path = Path(artifact).expanduser()
        source_path = Path(source_model).expanduser()
    except (TypeError, ValueError):
        return False

    try:
        if not artifact_path.exists():
            return False
        if artifact_path.resolve() == source_path.resolve():
            return False
    except OSError:
        return False

    normalized = str(fmt or "").lower()
    if normalized == "openvino":
        try:
            return artifact_path.is_dir() and any(artifact_path.iterdir())
        except OSError:
            return False

    expected_suffixes = _EXPORT_FORMAT_SUFFIXES.get(normalized)
    if expected_suffixes:
        try:
            return (
                artifact_path.is_file()
                and artifact_path.stat().st_size > 0
                and artifact_path.name.lower().endswith(expected_suffixes)
            )
        except OSError:
            return False

    try:
        if artifact_path.is_file():
            return artifact_path.stat().st_size > 0
        return artifact_path.is_dir() and any(artifact_path.iterdir())
    except OSError:
        return False


def _artifact_size_bytes(artifact: str | os.PathLike[str]) -> int:
    path = Path(artifact).expanduser().resolve(strict=True)
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        raise OSError(f"Deployment artifact is neither a file nor a directory: {path}")
    return sum(child.stat().st_size for child in path.rglob("*") if child.is_file())


class UnifiedEdgeDeployer:
    """
    统一边缘部署器类
    """

    def __init__(
        self,
        config_path: str = "config.yaml",
        auto_detect: Optional[bool] = None,
        validate_config: bool = True,
        config_manager: Optional[Any] = None,
    ) -> None:
        """
        初始化部署器

        Args:
            config_path: 配置文件路径，默认 "config.yaml"
            auto_detect: 是否自动检测设备（None则从配置文件读取）
            validate_config: 是否验证配置文件（默认True）
            config_manager: 可选的已初始化配置管理器；用于共享运行时覆盖

        Raises:
            ValueError: 如果配置文件验证失败
            FileNotFoundError: 如果配置文件不存在
        """
        # 配置管理
        self.config_manager = (
            config_manager
            if config_manager is not None
            else ConfigManager(config_path)
        )
        # 兼容性别名
        self.config = self.config_manager
        self.last_export_artifacts: dict[str, str] = {}
        self.path_helper = PathHelper(self.config_manager)

        # 初始化日志
        self.logger = get_logger(__name__)

        # 验证配置文件
        if validate_config:
            effective_config_path = getattr(
                self.config_manager,
                "config_path",
                config_path,
            )
            self._validate_config(str(effective_config_path))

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
            if not isinstance(auto_detect, bool):
                raise TypeError("auto_detect must be a boolean or None")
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
        normalized_device_type = (
            manual_device_type.strip().lower()
            if isinstance(manual_device_type, str)
            else manual_device_type
        )
        if normalized_device_type and normalized_device_type != "auto":
            self.logger.info(f"使用手动指定的设备类型: {manual_device_type}")
            self._apply_manual_device_config(normalized_device_type)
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

            is_valid, issues = check_jetson_tensorrt_setup(
                self.logger,
                self.config_manager,
            )
            if not is_valid:
                self.logger.warning("[WARNING] Jetson TensorRT配置不完整")
                for issue in issues:
                    self.logger.warning(f"  - {issue}")
                helper = JetsonTensorRTHelper(
                    self.logger,
                    self.config_manager,
                )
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

    def _load_export_metadata(self, meta_path: Path) -> dict[str, Any] | None:
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            self.logger.warning("Ignoring unreadable export metadata %s: %s", meta_path, exc)
            return None
        if not isinstance(payload, dict):
            self.logger.warning("Ignoring non-object export metadata: %s", meta_path)
            return None
        return payload

    def _resolve_cached_export(
        self,
        cached_meta: dict[str, Any],
        export_formats: list[str],
        source_model: str,
    ) -> str | None:
        if cached_meta.get("schema_version") != EXPORT_CACHE_SCHEMA_VERSION:
            legacy_artifacts = cached_meta.get("artifacts")
            if not isinstance(legacy_artifacts, dict):
                legacy_artifacts = {
                    export_formats[0]: cached_meta.get("optimized_model")
                } if len(export_formats) == 1 else {}
            for artifact in legacy_artifacts.values():
                if not isinstance(artifact, (str, os.PathLike)):
                    continue
                try:
                    artifact_exists = Path(artifact).expanduser().exists()
                except (OSError, TypeError, ValueError):
                    artifact_exists = False
                if not artifact_exists:
                    self.logger.warning(
                        "Cached export metadata references a missing artifact: %s",
                        artifact,
                    )
            self.logger.warning(
                "Cached export metadata schema is unsupported or unverifiable"
            )
            return None

        try:
            current_model_hash = self._get_model_hash(source_model)
        except OSError as exc:
            self.logger.warning("Unable to hash source model for cache reuse: %s", exc)
            return None
        if cached_meta.get("model_hash") != current_model_hash:
            self.logger.warning("Cached export metadata source-model hash changed")
            return None

        recorded_formats = cached_meta.get("formats", [])
        if (
            not isinstance(recorded_formats, list)
            or any(not isinstance(item, str) for item in recorded_formats)
            or not set(export_formats).issubset(set(recorded_formats))
        ):
            return None

        config = getattr(
            self,
            "config_manager",
            getattr(self, "config", None),
        )
        current_request = build_export_request_snapshot(config, export_formats)
        cached_request = cached_meta.get("export_request")
        cached_request_digest = cached_meta.get("export_request_sha256")
        if (
            not isinstance(cached_request, dict)
            or cached_request != current_request
            or cached_request_digest != export_request_digest(current_request)
        ):
            self.logger.warning(
                "Cached export metadata does not match current export settings"
            )
            return None

        artifacts = cached_meta.get("artifacts")
        if not isinstance(artifacts, dict):
            self.logger.warning(
                "Cached export metadata has no per-format artifact mapping"
            )
            return None

        artifact_integrity = cached_meta.get("artifact_integrity")
        if not isinstance(artifact_integrity, dict):
            self.logger.warning(
                "Cached export metadata has no artifact integrity records"
            )
            return None

        runtime_fingerprints = cached_meta.get("runtime_fingerprints", {})
        if not isinstance(runtime_fingerprints, dict):
            runtime_fingerprints = {}

        resolved: dict[str, str] = {}
        for fmt in export_formats:
            artifact = artifacts.get(fmt)
            if not _valid_requested_export_artifact(fmt, artifact, source_model):
                self.logger.warning(
                    "Cached export metadata points to a missing artifact or invalid %s export: %s",
                    fmt,
                    artifact,
                )
                return None
            integrity_valid, integrity_reason = verify_artifact_integrity(
                artifact,
                artifact_integrity.get(fmt),
            )
            if not integrity_valid:
                self.logger.warning(
                    "Invalidating cached %s export %s: %s",
                    fmt,
                    artifact,
                    integrity_reason,
                )
                return None
            if fmt == "tensorrt":
                try:
                    decision = evaluate_cached_tensorrt_engine(
                        artifact,
                        runtime_fingerprints.get("tensorrt"),
                        self.config_manager,
                    )
                except Exception as exc:
                    self.logger.warning(
                        "TensorRT cache compatibility check failed: %s", exc
                    )
                    return None
                if not decision.reusable:
                    self.logger.warning(
                        "Invalidating cached TensorRT engine %s: %s",
                        artifact,
                        decision.reason,
                    )
                    return None
                self.logger.info(
                    "TensorRT cache compatibility accepted: %s", decision.reason
                )
            resolved[fmt] = str(artifact)

        self.last_export_artifacts = resolved.copy()
        return (
            resolved.get("tensorrt")
            or resolved.get("openvino")
            or resolved.get("onnx")
            or next(iter(resolved.values()), None)
        )

    def _benchmark_export_artifacts(
        self,
        source_model: str,
        artifacts: dict[str, str],
    ) -> dict[str, dict[str, float]]:
        """Benchmark the source and each exported artifact exactly once."""
        try:
            from yolov8.optimization.benchmark import PerformanceBenchmark

            benchmarker = PerformanceBenchmark(
                self.logger,
                self.config_manager,
            )
        except Exception as exc:
            self.logger.warning(f"基准测试初始化失败: {exc}")
            return {}

        benchmark_results: dict[str, dict[str, float]] = {}

        def collect(label: str, artifact: str) -> None:
            try:
                report = benchmarker.benchmark_model(artifact)
            except Exception as exc:
                self.logger.warning(
                    "Benchmark failed for %s artifact %s: %s",
                    label,
                    artifact,
                    exc,
                )
                return
            for result in getattr(report, "results", ()):
                if getattr(result, "error", None):
                    continue
                try:
                    metrics = {
                        "latency_ms": round(float(result.infer_ms_mean), 3),
                        "fps": round(float(result.fps), 2),
                        "total_ms": round(float(result.total_ms_mean), 3),
                    }
                    backend = str(result.backend)
                    benchmark_results.setdefault(backend, metrics)
                    benchmark_results[f"{label}:{backend}"] = metrics
                except (AttributeError, TypeError, ValueError, OverflowError):
                    self.logger.warning(
                        "Ignoring malformed benchmark result for %s",
                        label,
                    )

        collect("source", source_model)
        for export_format, artifact in artifacts.items():
            collect(export_format, str(artifact))

        preferred_artifact = (
            artifacts.get("tensorrt")
            or artifacts.get("openvino")
            or artifacts.get("onnx")
            or next(iter(artifacts.values()), None)
        )
        if preferred_artifact is not None:
            try:
                benchmarker.compare_models(source_model, str(preferred_artifact))
            except Exception as exc:
                self.logger.debug(
                    "Post-optimization benchmark comparison failed: %s",
                    exc,
                    exc_info=True,
                )
        return benchmark_results

    def optimize_model(self, model_path: Optional[str] = None, run_benchmark: bool = False) -> str:
        """
        优化模型以适应边缘设备
        """
        self.last_export_artifacts = {}
        self.logger.info("开始模型优化...")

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
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"模型文件不存在: {model_path}") from exc

        self.logger.info(f"输入模型: {model_path}")

        # 导出目录
        output_base = str(self.config.get("paths.output", default="runs"))
        export_dir = Path(output_base) / "detect" / "export"
        os.makedirs(export_dir, exist_ok=True)

        try:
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

                    if meta_path.exists():
                        cached_meta = self._load_export_metadata(meta_path)
                        cached_model = (
                            self._resolve_cached_export(
                                cached_meta,
                                export_formats,
                                model_path,
                            )
                            if cached_meta is not None
                            else None
                        )
                        if cached_model is not None:
                            self.logger.info(
                                "检测到兼容且可加载的导出记录，跳过重复导出。元数据路径: %s",
                                meta_path,
                            )
                            if run_benchmark:
                                benchmark_results = (
                                    self._benchmark_export_artifacts(
                                        model_path,
                                        self.last_export_artifacts,
                                    )
                                )
                                self._save_export_meta(
                                    meta_path,
                                    model_path,
                                    model_hash,
                                    list(self.last_export_artifacts),
                                    cached_model,
                                    self.last_export_artifacts,
                                    benchmark_results,
                                )
                            return cached_model

                    optimizer = ModelOptimizer(
                        model_path,
                        logger=self.logger,
                        config_manager=self.config_manager,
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
                            self.logger.info(f"[OK] 已验证 {fmt} 导出结果: {os.path.basename(path)}")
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

                    self.last_export_artifacts = valid_results.copy()
                    optimized_model = (
                        valid_results.get("tensorrt")
                        or valid_results.get("openvino")
                        or valid_results.get("onnx")
                    )

                    benchmark_results = (
                        self._benchmark_export_artifacts(
                            model_path,
                            valid_results,
                        )
                        if run_benchmark
                        else {}
                    )

                    # 注入元数据
                    self._save_export_meta(
                        meta_path,
                        model_path,
                        model_hash,
                        valid_formats,
                        optimized_model,
                        valid_results,
                        benchmark_results,
                    )

        except Exception as e:
            raise RuntimeError(f"模型优化失败: {e}") from e

        from yolov8.utils.common.file import ensure_file_exists

        if not ensure_file_exists(optimized_model, raise_error=False):
            raise FileNotFoundError(f"优化后的模型文件不存在: {optimized_model}")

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
            size_mb = _artifact_size_bytes(package_path) / (1024 * 1024)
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
        return sha256_file(model_path)

    def _save_export_meta(
        self,
        meta_path: str,
        model_path: str,
        m_hash: str,
        formats: list,
        out_model: str,
        artifacts: dict[str, str],
        benchmark_results: Optional[dict] = None,
    ):
        """保存导出元数据"""
        export_request = build_export_request_snapshot(
            self.config_manager,
            formats,
        )
        meta = {
            "schema_version": EXPORT_CACHE_SCHEMA_VERSION,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "original_model": str(model_path),
            "model_hash": m_hash,
            "formats": formats,
            "optimized_model": str(out_model),
            "artifacts": {name: str(path) for name, path in artifacts.items()},
            "artifact_integrity": {
                name: build_artifact_integrity(path)
                for name, path in artifacts.items()
            },
            "export_request": export_request,
            "export_request_sha256": export_request_digest(export_request),
            "device": self.config.get("optimization.target_device", "unknown"),
            "quantization": self.quantization,
        }
        if "tensorrt" in artifacts:
            try:
                fingerprint = build_tensorrt_runtime_fingerprint(self.config_manager)
                meta["runtime_fingerprints"] = {
                    "tensorrt": fingerprint.to_dict()
                }
            except Exception as exc:
                self.logger.warning(
                    "TensorRT runtime fingerprint could not be persisted; cache reuse will be disabled: %s",
                    exc,
                )
        if benchmark_results:
            meta["benchmark"] = benchmark_results
        write_json_atomic(meta_path, meta)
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
