"""
模型量化模块
负责模型量化(INT8, FP16, 动态量化等)
"""
import os
import logging
import torch
from pathlib import Path
from typing import Optional, Any
from torch.utils.data import DataLoader

from .base import BaseOptimizer, load_yolo_model, get_config_value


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
        yolo_class: Optional[Any] = None
    ):
        """初始化模型量化器"""
        super().__init__(model_path, logger, config_manager)
        self.model = load_yolo_model(model_path, logger, yolo_class)
        self._total_quantizations = 0
    
    def optimize(self, quant_type: str = 'dynamic', **kwargs) -> str:
        """
        执行量化操作
        
        Args:
            quant_type: 量化类型 ('int8', 'fp16', 'dynamic')
            **kwargs: 其他参数
            
        Returns:
            量化后的模型路径
        """
        quant_map = {
            'int8': self.quantize_int8,
            'fp16': self.quantize_fp16,
            'dynamic': self.dynamic_quantization,
            'static': self.static_quantization,
        }
        
        quant_func = quant_map.get(quant_type.lower())
        if quant_func is None:
            self.logger.error(f"不支持的量化类型: {quant_type}")
            return self.model_path
        
        return quant_func(**kwargs)
    
    def quantize_int8(
        self,
        imgsz: Optional[int] = None,
        calibration_data: Optional[DataLoader] = None
    ) -> str:
        """
        INT8量化(通过ONNX实现)
        
        Args:
            imgsz: 输入图像尺寸
            calibration_data: 用于校准的数据集加载器
            
        Returns:
            量化后的模型路径
        """
        # 从配置获取默认值
        if imgsz is None:
            imgsz = get_config_value(self.config, 'optimization.imgsz', 640)
        
        # 如果没有提供校准数据,使用动态量化作为替代
        if calibration_data is None:
            self.logger.warning("未提供校准数据集,INT8量化需要校准数据进行参数校准")
            self.logger.warning("改用动态量化方案,这可以获得接近INT8的加速效果")
            return self.dynamic_quantization()
        
        self.logger.info("开始INT8量化...")
        
        # 导出为ONNX格式
        from .exporter import ModelExporter
        exporter = ModelExporter(self.model_path, self.logger, self.config)
        onnx_path = exporter.export_onnx(imgsz=imgsz)
        
        if not onnx_path.endswith('.onnx'):
            self.logger.warning("INT8量化失败,返回原模型")
            return self.model_path
        
        # 尝试使用ONNX Runtime进行INT8量化
        try:
            import onnx
            from onnxruntime.quantization import quantize_dynamic, QuantType
            
            self.logger.info("使用ONNX Runtime进行INT8量化")
            
            # 执行动态量化
            quantized_path = onnx_path.replace('.onnx', '_int8.onnx')
            quantize_dynamic(
                onnx_path,
                quantized_path,
                weight_type=QuantType.QUInt8
            )
            
            if os.path.exists(quantized_path):
                self.logger.info(f"INT8量化完成: {quantized_path}")
                self.logger.info(f"原始模型: {self.get_model_size(onnx_path):.2f} MB")
                self.logger.info(f"量化后模型: {self.get_model_size(quantized_path):.2f} MB")
                self._total_quantizations += 1
                return quantized_path
            else:
                self.logger.warning("INT8量化失败,返回ONNX模型")
                return onnx_path
        
        except ImportError:
            self.logger.warning("未安装onnxruntime包,无法进行真正的INT8量化")
            self.logger.warning("请安装: pip install onnx onnxruntime")
            return onnx_path
        except Exception as e:
            self.logger.warning(f"INT8量化失败: {e}")
            self.logger.warning("返回ONNX格式模型")
            return onnx_path
    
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
            imgsz = get_config_value(self.config, 'optimization.imgsz', 640)
        
        self.logger.info("开始FP16量化...")
        
        # 导出为TorchScript FP16
        from .exporter import ModelExporter
        exporter = ModelExporter(self.model_path, self.logger, self.config)
        fp16_path = exporter.export_torchscript(imgsz=imgsz, half=True)
        
        if fp16_path.endswith('.torchscript'):
            self.logger.info(f"FP16量化完成: {fp16_path}")
            self._total_quantizations += 1
            return fp16_path
        else:
            self.logger.warning("FP16量化失败,返回原模型")
            return self.model_path
    
    def dynamic_quantization(self) -> str:
        """
        动态量化
        在推理时动态地将权重和激活量化为INT8
        
        Returns:
            量化后的模型路径
        """
        self.logger.info("开始动态量化...")
        
        try:
            # 加载模型
            model = self.model.model
            model.eval()
            
            # 执行动态量化
            quantized_model = torch.quantization.quantize_dynamic(
                model,
                {torch.nn.Linear, torch.nn.Conv2d},
                dtype=torch.qint8
            )
            
            # 保存量化后的模型
            save_path = self.model_path.replace('.pt', '_dynamic_quant.pt')
            torch.save(quantized_model.state_dict(), save_path)
            
            self.logger.info(f"动态量化完成,保存到: {save_path}")
            self._total_quantizations += 1
            return save_path
        
        except Exception as e:
            self.logger.error(f"动态量化失败: {e}", exc_info=True)
            return self.model_path
    
    def static_quantization(
        self,
        calibration_data: Optional[DataLoader] = None
    ) -> str:
        """
        静态量化
        在推理前预先将权重和激活量化为INT8
        
        Args:
            calibration_data: 用于校准的数据集加载器
            
        Returns:
            量化后的模型路径
        """
        self.logger.info("开始静态量化...")
        
        try:
            # 加载模型
            model = self.model.model
            model.eval()
            
            # 设置量化配置
            model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
            
            # 准备量化
            prepared_model = torch.quantization.prepare(model)
            
            # 校准
            if calibration_data:
                self.logger.info("使用校准数据进行量化")
                with torch.no_grad():
                    for inputs, _ in calibration_data:
                        prepared_model(inputs)
            else:
                self.logger.warning("未提供校准数据,使用随机数据进行校准")
                dummy_input = torch.randn(1, 3, 640, 640)
                prepared_model(dummy_input)
            
            # 转换为量化模型
            quantized_model = torch.quantization.convert(prepared_model)
            
            # 保存量化后的模型
            save_path = self.model_path.replace('.pt', '_static_quant.pt')
            torch.save(quantized_model.state_dict(), save_path)
            
            self.logger.info(f"静态量化完成,保存到: {save_path}")
            self._total_quantizations += 1
            return save_path
        
        except Exception as e:
            self.logger.error(f"静态量化失败: {e}", exc_info=True)
            return self.model_path
    
    def get_statistics(self) -> dict:
        """获取量化器统计信息"""
        stats = super().get_statistics()
        stats['total_quantizations'] = self._total_quantizations
        return stats


Quantizer = ModelQuantizer

__all__ = ["ModelQuantizer", "Quantizer"]
