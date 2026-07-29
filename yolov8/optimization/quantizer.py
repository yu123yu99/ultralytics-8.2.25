"""
模型量化模块
负责模型量化(INT8, FP16, 动态量化等)
"""

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Optional, Union

from yolov8.utils.common.filesystem_retry import (
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)

from .base import BaseOptimizer, load_yolo_model, get_config_value
from .quantization_artifact import validate_quantized_onnx_artifact


class ModelQuantizer(BaseOptimizer):
    """
    模型量化器
    支持INT8量化、FP16量化、动态量化等
    """

    def __init__(
        self,
        model_path: str,
        logger: Optional[logging.Logger] = None,
        config_manager: Optional[Any] = None,
        yolo_class: Optional[Any] = None,
        model_instance: Optional[Any] = None,
    ):
        """初始化模型量化器"""
        super().__init__(model_path, logger, config_manager)
        self.model = (
            model_instance
            if model_instance is not None
            else load_yolo_model(model_path, logger, yolo_class)
        )
        self._filesystem_retry_settings = load_filesystem_retry_settings(
            self.config
        )
        self._total_quantizations = 0

    def _persistence_retry_settings(self):
        settings = getattr(self, "_filesystem_retry_settings", None)
        if settings is None:
            settings = load_filesystem_retry_settings(getattr(self, "config", None))
            self._filesystem_retry_settings = settings
        return settings

    def optimize(self, quant_type: str = "dynamic", **kwargs) -> str:
        """
        执行量化操作

        Args:
            quant_type: 量化类型 ('int8', 'fp16', 'dynamic')
            **kwargs: 其他参数

        Returns:
            量化后的模型路径
        """
        quant_map = {
            "int8": self.quantize_int8,
            "fp16": self.quantize_fp16,
            "dynamic": self.dynamic_quantization,
            "static": self.static_quantization,
        }

        quant_func = quant_map.get(quant_type.lower())
        if quant_func is None:
            self.logger.error(f"不支持的量化类型: {quant_type}")
            raise ValueError(f"不支持的量化类型: {quant_type}")

        return quant_func(**kwargs)

    def quantize_int8(
        self,
        imgsz: Optional[int] = None,
        calibration_data: Optional[Union[str, os.PathLike]] = None,
    ) -> str:
        """
        INT8量化(通过ONNX实现)

        Args:
            imgsz: 输入图像尺寸
            calibration_data: 用于静态量化校准的数据集配置或图像目录

        Returns:
            量化后的模型路径
        """
        # 从配置获取默认值
        if imgsz is None:
            imgsz = get_config_value(self.config, "optimization.imgsz", 640)

        self.logger.info("开始 ONNX INT8 量化...")

        # 导出为ONNX格式
        from .exporter import ModelExporter

        exporter = ModelExporter(
            self.model_path, self.logger, self.config, model_instance=self.model
        )
        onnx_path = exporter.export_onnx(imgsz=imgsz)

        onnx_path = Path(onnx_path)
        if onnx_path.suffix.lower() != ".onnx" or not onnx_path.is_file():
            raise RuntimeError("INT8量化失败：ONNX 导出器未生成有效文件")

        quantized_path = onnx_path.with_name(f"{onnx_path.stem}_int8.onnx")
        with tempfile.NamedTemporaryFile(
            suffix=".onnx",
            prefix=f".{onnx_path.stem}_int8_",
            dir=onnx_path.parent,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)

        mode = "static" if calibration_data is not None else "dynamic"
        try:
            retry_filesystem_access_error(
                lambda: temp_path.unlink(missing_ok=True),
                self._persistence_retry_settings(),
            )
            from onnxruntime.quantization import (
                QuantFormat,
                QuantType,
                quantize_dynamic,
                quantize_static,
            )

            if calibration_data is not None:
                from .quantization_calibration import (
                    build_onnx_calibration_reader,
                )

                max_images = get_config_value(
                    self.config,
                    "compression_pipeline.quantization.calibration_samples",
                    32,
                )
                reader = build_onnx_calibration_reader(
                    str(onnx_path),
                    calibration_data,
                    image_size=imgsz,
                    max_images=int(max_images),
                    config=self.config,
                )
                self.logger.info(
                    "使用 ONNX Runtime QDQ 静态量化，校准源: %s",
                    calibration_data,
                )
                quantize_static(
                    str(onnx_path),
                    str(temp_path),
                    reader,
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                    op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                )
            else:
                self.logger.warning(
                    "未提供校准数据，仅动态量化 MatMul/Gemm 权重"
                )
                quantize_dynamic(
                    str(onnx_path),
                    str(temp_path),
                    weight_type=QuantType.QInt8,
                    op_types_to_quantize=["MatMul", "Gemm"],
                )

            artifact = validate_quantized_onnx_artifact(temp_path, mode=mode)
            retry_filesystem_access_error(
                lambda: os.replace(temp_path, quantized_path),
                self._persistence_retry_settings(),
            )
            self.logger.info(
                "INT8量化完成: %s (%d 个量化节点)",
                quantized_path,
                artifact.quantized_node_count,
            )
            self.logger.info(f"原始模型: {self.get_model_size(str(onnx_path)):.2f} MB")
            self.logger.info(
                f"量化后模型: {self.get_model_size(str(quantized_path)):.2f} MB"
            )
            self._total_quantizations += 1
            return str(quantized_path)

        except ImportError as exc:
            raise RuntimeError(
                "INT8量化需要安装 onnx 和 onnxruntime"
            ) from exc
        except Exception as e:
            self.logger.error(f"INT8量化失败: {e}", exc_info=True)
            raise
        finally:
            if temp_path.exists():
                try:
                    retry_filesystem_access_error(
                        lambda: temp_path.unlink(missing_ok=True),
                        self._persistence_retry_settings(),
                    )
                except OSError:
                    self.logger.warning(
                        "Failed to remove quantization temporary file %s",
                        temp_path,
                        exc_info=True,
                    )

    def quantize_fp16(self, imgsz: Optional[int] = None) -> str:
        """
        FP16半精度量化

        Args:
            imgsz: 输入图像尺寸

        Returns:
            量化后的模型路径
        """
        # 从配置获取默认值
        if imgsz is None:
            imgsz = get_config_value(self.config, "optimization.imgsz", 640)

        self.logger.info("开始FP16量化...")

        # 导出为TorchScript FP16
        from .exporter import ModelExporter

        exporter = ModelExporter(
            self.model_path, self.logger, self.config, model_instance=self.model
        )
        fp16_path = exporter.export_torchscript(imgsz=imgsz, half=True)

        if fp16_path.endswith(".torchscript"):
            self.logger.info(f"FP16量化完成: {fp16_path}")
            self._total_quantizations += 1
            return fp16_path
        else:
            raise RuntimeError("FP16量化失败：导出器未生成 TorchScript 文件")

    def dynamic_quantization(self, imgsz: Optional[int] = None) -> str:
        """
        通过 ONNX Runtime 执行动态权重量化。

        Returns:
            经过算子验证的 ONNX 模型路径
        """
        self.logger.info("开始动态量化...")
        return self.quantize_int8(imgsz=imgsz, calibration_data=None)

    def static_quantization(
        self,
        calibration_data: Optional[Union[str, os.PathLike]] = None,
        imgsz: Optional[int] = None,
    ) -> str:
        """
        通过 ONNX Runtime QDQ 执行静态 INT8 量化。

        Args:
            calibration_data: 校准数据集 YAML、图像目录或图像列表
            imgsz: 输入图像尺寸

        Returns:
            经过 QDQ 节点验证的 ONNX 模型路径
        """
        self.logger.info("开始静态量化...")
        if calibration_data is None:
            raise ValueError("静态 INT8 量化必须提供校准数据")
        if not isinstance(calibration_data, (str, os.PathLike)):
            raise TypeError("静态 INT8 校准数据必须是 YAML、目录或列表路径")
        return self.quantize_int8(
            imgsz=imgsz,
            calibration_data=calibration_data,
        )

    def get_statistics(self) -> dict:
        """获取量化器统计信息"""
        stats = super().get_statistics()
        stats["total_quantizations"] = self._total_quantizations
        return stats


Quantizer = ModelQuantizer

__all__ = ["ModelQuantizer", "Quantizer"]
