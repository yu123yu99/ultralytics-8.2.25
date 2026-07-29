"""
模型导出模块
负责将模型导出为各种格式(ONNX, TensorRT, OpenVINO, TorchScript等)
"""

import logging
import os
import tempfile
import warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Any, Optional

import torch

from yolov8.deployment.tensorrt_cache import (
    build_tensorrt_runtime_fingerprint,
    load_tensorrt_cache_settings,
)
from yolov8.deployment.tensorrt_validation import (
    load_tensorrt_validation_settings,
    validate_tensorrt_engine,
)
from yolov8.utils.openvino_availability import (
    build_openvino_unavailable_hint,
    is_openvino_available,
)
from yolov8.utils.common.filesystem_retry import (
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)

from .base import BaseOptimizer, get_config_value, load_yolo_model
from .optimizer_config import FP16ExportConfig, load_fp16_export_config
from .precision_artifact import (
    ensure_cuda_export_device,
    validate_fp16_torchscript_artifact,
)

MIN_TENSORRT_EXPORT_MAJOR = 8
MAX_TENSORRT_EXPORT_MAJOR_EXCLUSIVE = 11
_EXPORT_ENVIRONMENT_LOCK = RLock()
_SECURE_DELIVERY_LOCK = RLock()


@contextmanager
def _preserve_cuda_visibility():
    """Restore CUDA visibility after third-party export backends mutate it."""
    with _EXPORT_ENVIRONMENT_LOCK:
        original = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            yield
        finally:
            if original is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = original


class ModelExporter(BaseOptimizer):
    """
    模型导出器
    支持导出为ONNX, TensorRT, OpenVINO, TorchScript等格式
    """

    def __init__(
        self,
        model_path: str,
        logger: Optional[logging.Logger] = None,
        config_manager: Optional[Any] = None,
        yolo_class: Optional[Any] = None,
        model_instance: Optional[Any] = None,
    ):
        """初始化模型导出器"""
        super().__init__(model_path, logger, config_manager)
        self.model = (
            model_instance
            if model_instance is not None
            else load_yolo_model(model_path, logger, yolo_class)
        )
        self._filesystem_retry_settings = load_filesystem_retry_settings(
            self.config
        )
        self._total_exports = 0

    def _persistence_retry_settings(self):
        settings = getattr(self, "_filesystem_retry_settings", None)
        if settings is None:
            settings = load_filesystem_retry_settings(getattr(self, "config", None))
            self._filesystem_retry_settings = settings
        return settings

    def optimize(self, format: str = "onnx", **kwargs) -> str:
        """
        执行导出操作

        Args:
            format: 导出格式
            **kwargs: 其他参数

        Returns:
            导出后的模型路径
        """
        format_map = {
            "onnx": self.export_onnx,
            "tensorrt": self.export_tensorrt,
            "engine": self.export_tensorrt,
            "openvino": self.export_openvino,
            "torchscript": self.export_torchscript,
        }

        export_func = format_map.get(format.lower())
        if export_func is None:
            self.logger.error(f"不支持的导出格式: {format}")
            raise ValueError(f"不支持的导出格式: {format}")

        return export_func(**kwargs)

    def _run_backend_export(self, **kwargs):
        with _preserve_cuda_visibility():
            return self.model.export(**kwargs)

    @staticmethod
    def _resolve_export_artifact(
        export_result: Any,
        fallback_path: Path,
        format_name: str,
        *,
        expect_directory: bool = False,
    ) -> Path:
        """Resolve and validate the artifact produced by an export backend."""
        artifact_path = (
            Path(export_result)
            if isinstance(export_result, (str, os.PathLike))
            else fallback_path
        )
        is_valid = (
            artifact_path.is_dir() if expect_directory else artifact_path.is_file()
        )
        if not is_valid:
            raise RuntimeError(f"{format_name} 导出未生成有效产物: {artifact_path}")
        return artifact_path

    @staticmethod
    def _validate_tensorrt_version(version: Any) -> None:
        """Reject TensorRT releases unsupported by the pinned exporter."""
        try:
            major = int(str(version).split(".", maxsplit=1)[0])
        except (TypeError, ValueError):
            return

        if not (
            MIN_TENSORRT_EXPORT_MAJOR <= major < MAX_TENSORRT_EXPORT_MAJOR_EXCLUSIVE
        ):
            raise RuntimeError(
                f"TensorRT {version} 与当前 Ultralytics 导出器不兼容；"
                "请安装与 CUDA 匹配的 TensorRT 8-10 版本"
            )

    def export_onnx(
        self,
        imgsz: Optional[int] = None,
        dynamic: Optional[bool] = None,
        half: Optional[bool] = None,
    ) -> str:
        """
        导出为ONNX格式

        Args:
            imgsz: 输入图像尺寸
            dynamic: 动态输入尺寸
            half: FP16精度

        Returns:
            ONNX模型路径
        """
        # 从配置获取默认值
        if imgsz is None:
            imgsz = get_config_value(self.config, "optimization.imgsz", 640)
        if dynamic is None:
            dynamic = get_config_value(self.config, "optimization.onnx_dynamic", False)
        if half is None:
            half = get_config_value(self.config, "optimization.onnx_half", False)

        self.logger.info(
            f"导出为ONNX格式 (图像尺寸: {imgsz}, 动态: {dynamic}, FP16: {half})..."
        )

        with warnings.catch_warnings():
            if not dynamic:
                warnings.filterwarnings(
                    "ignore",
                    message=r"Converting a tensor to a Python boolean might cause the trace to be incorrect\..*",
                    category=torch.jit.TracerWarning,
                )
            export_result = self._run_backend_export(
                format="onnx", imgsz=imgsz, dynamic=dynamic, half=half
            )
        onnx_path = self._resolve_export_artifact(
            export_result,
            Path(self.model_path).with_suffix(".onnx"),
            "ONNX",
        )

        self.logger.info(f"ONNX导出成功: {onnx_path}")
        self._total_exports += 1
        return str(onnx_path)

    def export_tensorrt(
        self,
        imgsz: Optional[int] = None,
        fp16: Optional[bool] = None,
        workspace: Optional[int] = None,
        int8: Optional[bool] = None,
    ) -> str:
        """
        导出为TensorRT引擎

        Args:
            imgsz: 输入图像尺寸
            fp16: 是否使用FP16
            workspace: 工作空间大小(GB)

        Returns:
            TensorRT引擎路径
        """
        # 从配置获取默认值
        if imgsz is None:
            imgsz = get_config_value(self.config, "optimization.imgsz", 640)
        if fp16 is None:
            fp16 = get_config_value(self.config, "optimization.fp16", False)
        if workspace is None:
            workspace = get_config_value(
                self.config, "optimization.tensorrt_workspace", 4
            )
        if int8 is None:
            int8 = get_config_value(self.config, "optimization.tensorrt_int8", False)
        cache_settings = load_tensorrt_cache_settings(self.config)

        self.logger.info(
            f"导出为TensorRT引擎 (图像尺寸: {imgsz}, FP16: {fp16}, 工作空间: {workspace}GB)..."
        )

        # 检查TensorRT是否可用
        try:
            import tensorrt as trt

            self._validate_tensorrt_version(trt.__version__)
            self.logger.info(f"✓ TensorRT可用,版本: {trt.__version__}")
        except ImportError:
            raise RuntimeError("TensorRT 导出不可用：当前环境未安装 tensorrt") from None

        try:
            export_kwargs = {
                "format": "engine",
                "imgsz": imgsz,
                "half": fp16,
                "workspace": workspace,
                "device": cache_settings.device_index,
            }
            if int8:
                export_kwargs["int8"] = True

            export_result = self._run_backend_export(
                **export_kwargs,
            )
            engine_path = self._resolve_export_artifact(
                export_result,
                Path(self.model_path).with_suffix(".engine"),
                "TensorRT",
            )
            validation = validate_tensorrt_engine(
                engine_path,
                load_tensorrt_validation_settings(self.config),
            )
            self.logger.info(
                "TensorRT engine validation succeeded: %s input(s), %s output(s), runtime %s",
                validation.input_count,
                validation.output_count,
                validation.runtime_version,
            )
            runtime_fingerprint = build_tensorrt_runtime_fingerprint(self.config)
            precision = "int8" if int8 else ("fp16" if fp16 else "fp32")
            final_path = self._secure_delivery(
                str(engine_path),
                "tensorrt",
                precision,
                artifact_metadata={
                    "runtime_fingerprint": runtime_fingerprint.to_dict(),
                    "runtime_fingerprint_key": runtime_fingerprint.cache_key,
                    "engine_contract": {
                        "inputs": validation.input_count,
                        "outputs": validation.output_count,
                        "dynamic_inputs": validation.dynamic_input_count,
                        "serialized_size_bytes": validation.serialized_size_bytes,
                    },
                },
            )
        except Exception as exc:
            raise RuntimeError(f"TensorRT 导出失败: {exc}") from exc

        self.logger.info(f"TensorRT导出成功并已锁定: {final_path}")
        self._total_exports += 1
        return final_path

    def export_openvino(
        self,
        imgsz: Optional[int] = None,
        dynamic: Optional[bool] = None,
        half: Optional[bool] = None,
    ) -> str:
        """
        导出为OpenVINO格式

        Args:
            imgsz: 输入图像尺寸
            dynamic: 动态输入尺寸
            half: FP16精度

        Returns:
            OpenVINO模型目录路径
        """
        # 从配置获取默认值
        if imgsz is None:
            imgsz = get_config_value(self.config, "optimization.imgsz", 640)
        if dynamic is None:
            dynamic = get_config_value(
                self.config, "optimization.openvino_dynamic", True
            )
        if half is None:
            half = get_config_value(self.config, "optimization.openvino_half", False)

        self.logger.info(
            f"导出为OpenVINO格式 (图像尺寸: {imgsz}, 动态: {dynamic}, FP16: {half})..."
        )
        if not is_openvino_available():
            raise RuntimeError(build_openvino_unavailable_hint())

        try:
            export_result = self._run_backend_export(
                format="openvino",
                imgsz=imgsz,
                dynamic=dynamic,
                half=half,
            )
            fallback_path = Path(self.model_path).with_name(
                f"{Path(self.model_path).stem}_openvino_model"
            )
            openvino_dir = self._resolve_export_artifact(
                export_result,
                fallback_path,
                "OpenVINO",
                expect_directory=True,
            )
        except Exception as exc:
            raise RuntimeError(f"OpenVINO 导出失败: {exc}") from exc

        self.logger.info(f"OpenVINO导出成功: {openvino_dir}")
        self._total_exports += 1
        return str(openvino_dir)

    def export_torchscript(
        self,
        imgsz: Optional[int] = None,
        half: Optional[bool] = None,
        device: Optional[int | str] = None,
    ) -> str:
        """
        导出为TorchScript格式

        Args:
            imgsz: 输入图像尺寸
            half: FP16精度

        Returns:
            TorchScript模型路径
        """
        # 从配置获取默认值
        if imgsz is None:
            imgsz = get_config_value(self.config, "optimization.imgsz", 640)
        if half is None:
            half = get_config_value(self.config, "optimization.torchscript_half", False)
        if half:
            if device is None:
                device = load_fp16_export_config(self.config).device_index
            else:
                device = FP16ExportConfig(device).device_index
            device = ensure_cuda_export_device(device)

        self.logger.info(f"导出为TorchScript格式 (图像尺寸: {imgsz}, FP16: {half})...")

        try:
            export_kwargs = {
                "format": "torchscript",
                "imgsz": imgsz,
                "half": half,
            }
            if device is not None:
                export_kwargs["device"] = device
            export_result = self._run_backend_export(**export_kwargs)
            torchscript_path = self._resolve_export_artifact(
                export_result,
                Path(self.model_path).with_suffix(".torchscript"),
                "TorchScript",
            )
            if half:
                artifact = validate_fp16_torchscript_artifact(torchscript_path)
                self.logger.info(
                    "已验证 TorchScript FP16 参数: %d",
                    artifact.fp16_parameter_count,
                )
        except Exception as exc:
            raise RuntimeError(f"TorchScript 导出失败: {exc}") from exc

        self.logger.info(f"TorchScript导出成功: {torchscript_path}")
        self._total_exports += 1
        return str(torchscript_path)

    def _secure_delivery(
        self,
        file_path: str,
        format_name: str,
        precision: str,
        *,
        artifact_metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        with _SECURE_DELIVERY_LOCK:
            return self._secure_delivery_locked(
                file_path,
                format_name,
                precision,
                artifact_metadata=artifact_metadata,
            )

    def _secure_delivery_locked(
        self,
        file_path: str,
        format_name: str,
        precision: str,
        *,
        artifact_metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Hash-lock an artifact and update its inventory transactionally."""
        import hashlib
        import json

        source_path = Path(file_path)
        if not source_path.is_file():
            raise FileNotFoundError(f"待锁定的导出产物不存在: {source_path}")

        sha256_hash = hashlib.sha256()
        with source_path.open("rb") as f:
            for byte_block in iter(lambda: f.read(1024 * 1024), b""):
                sha256_hash.update(byte_block)
        file_hash = sha256_hash.hexdigest()

        precision_tag = str(precision).strip().lower()
        if precision_tag not in {"fp32", "fp16", "int8"}:
            raise ValueError(f"不支持的交付精度标记: {precision}")
        new_name = (
            f"{source_path.stem}_{precision_tag}_{file_hash[:8]}{source_path.suffix}"
        )
        new_path = source_path.parent / new_name
        inventory_path = source_path.parent / "inventory.json"
        temp_inventory_path: Path | None = None
        renamed = False
        retry_settings = self._persistence_retry_settings()
        try:
            inventory = {}
            if inventory_path.exists():
                with inventory_path.open("r", encoding="utf-8") as f:
                    inventory = json.load(f)
                if not isinstance(inventory, dict):
                    raise ValueError(f"交付清单格式无效: {inventory_path}")

            inventory_entry = {
                "format": format_name,
                "precision": precision_tag,
                "sha256": file_hash,
                "timestamp": datetime.now().astimezone().isoformat(),
            }
            if artifact_metadata:
                inventory_entry["artifact_metadata"] = artifact_metadata
            inventory[new_name] = inventory_entry

            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=inventory_path.parent,
                prefix=f".{inventory_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                json.dump(inventory, temp_file, ensure_ascii=False, indent=2)
                temp_file.write("\n")
                temp_file.flush()
                os.fsync(temp_file.fileno())
                temp_inventory_path = Path(temp_file.name)

            if source_path != new_path:
                retry_filesystem_access_error(
                    lambda: os.replace(source_path, new_path),
                    retry_settings,
                )
                renamed = True
            retry_filesystem_access_error(
                lambda: os.replace(temp_inventory_path, inventory_path),
                retry_settings,
            )
            temp_inventory_path = None

            return str(new_path)
        except Exception as exc:
            if renamed and new_path.exists() and not source_path.exists():
                try:
                    retry_filesystem_access_error(
                        lambda: os.replace(new_path, source_path),
                        retry_settings,
                    )
                except OSError:
                    self.logger.exception("交付清单失败后无法回滚模型文件")
            self.logger.warning(f"原子化锁定失败: {exc}")
            existing_path = source_path if source_path.exists() else new_path
            return str(existing_path)
        finally:
            if temp_inventory_path is not None:
                try:
                    retry_filesystem_access_error(
                        lambda: temp_inventory_path.unlink(missing_ok=True),
                        retry_settings,
                    )
                except OSError:
                    self.logger.warning(
                        "Failed to remove secure-delivery inventory temporary file %s",
                        temp_inventory_path,
                        exc_info=True,
                    )

    def get_statistics(self) -> dict:
        """获取导出器统计信息"""
        stats = super().get_statistics()
        stats["total_exports"] = self._total_exports
        return stats
