"""
模型导出模块
负责将模型导出为各种格式(ONNX, TensorRT, OpenVINO, TorchScript等)
"""
import os
import logging
from pathlib import Path
from typing import Optional, Any

from .base import BaseOptimizer, load_yolo_model, get_config_value
from yolov8.utils.openvino_availability import (
    build_openvino_unavailable_hint,
    is_openvino_available,
)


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
        yolo_class: Optional[Any] = None
    ):
        """初始化模型导出器"""
        super().__init__(model_path, logger, config_manager)
        self.model = load_yolo_model(model_path, logger, yolo_class)
        self._total_exports = 0
    
    def optimize(self, format: str = 'onnx', **kwargs) -> str:
        """
        执行导出操作
        
        Args:
            format: 导出格式
            **kwargs: 其他参数
            
        Returns:
            导出后的模型路径
        """
        format_map = {
            'onnx': self.export_onnx,
            'tensorrt': self.export_tensorrt,
            'engine': self.export_tensorrt,
            'openvino': self.export_openvino,
            'torchscript': self.export_torchscript,
        }
        
        export_func = format_map.get(format.lower())
        if export_func is None:
            self.logger.error(f"不支持的导出格式: {format}")
            return self.model_path
        
        return export_func(**kwargs)
    
    def export_onnx(
        self,
        imgsz: Optional[int] = None,
        dynamic: Optional[bool] = None,
        half: Optional[bool] = None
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
            imgsz = get_config_value(self.config, 'optimization.imgsz', 640)
        if dynamic is None:
            dynamic = get_config_value(self.config, 'optimization.onnx_dynamic', False)
        if half is None:
            half = get_config_value(self.config, 'optimization.onnx_half', False)
        
        self.logger.info(f"导出为ONNX格式 (图像尺寸: {imgsz}, 动态: {dynamic}, FP16: {half})...")
        
        onnx_path = self.model_path.replace('.pt', '.onnx')
        self.model.export(format='onnx', imgsz=imgsz, dynamic=dynamic, half=half)
        
        if os.path.exists(onnx_path):
            self.logger.info(f"ONNX导出成功: {onnx_path}")
            self._total_exports += 1
            return onnx_path
        else:
            self.logger.warning("ONNX导出失败,返回原模型")
            return self.model_path
    
    def export_tensorrt(
        self,
        imgsz: Optional[int] = None,
        fp16: Optional[bool] = None,
        workspace: Optional[int] = None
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
            imgsz = get_config_value(self.config, 'optimization.imgsz', 640)
        if fp16 is None:
            fp16 = get_config_value(self.config, 'optimization.fp16', False)
        if workspace is None:
            workspace = get_config_value(self.config, 'optimization.tensorrt_workspace', 4)
        
        self.logger.info(f"导出为TensorRT引擎 (图像尺寸: {imgsz}, FP16: {fp16}, 工作空间: {workspace}GB)...")
        
        # 检查TensorRT是否可用
        try:
            import tensorrt as trt
            self.logger.info(f"✓ TensorRT可用,版本: {trt.__version__}")
        except ImportError:
            self.logger.error("❌ TensorRT未安装")
            self.logger.error("=" * 60)
            self.logger.error("TensorRT安装指导:")
            self.logger.error("  Jetson设备: TensorRT通常随JetPack安装")
            self.logger.error("  GPU设备: 从NVIDIA官网下载TensorRT")
            self.logger.error("=" * 60)
            self.logger.warning("将使用ONNX作为备选方案")
            return self.export_onnx(imgsz=imgsz, half=fp16 if fp16 else False)
        
        try:
            engine_path = self.model_path.replace('.pt', '.engine')
            self.model.export(format='engine', imgsz=imgsz, half=fp16, workspace=workspace)
            
            if os.path.exists(engine_path):
                # 🔴 增强：哈希锁定与元数据标记
                final_path = self._secure_delivery(engine_path, "tensorrt", fp16)
                self.logger.info(f"TensorRT导出成功并已锁定: {final_path}")
                self._total_exports += 1
                return final_path
            else:
                self.logger.warning("TensorRT导出失败,返回原模型")
                return self.model_path
        
        except Exception as e:
            self.logger.warning(f"TensorRT导出失败: {e}")
            self.logger.warning("提示: TensorRT需要CUDA环境")
            return self.model_path
    
    def export_openvino(
        self,
        imgsz: Optional[int] = None,
        dynamic: Optional[bool] = None,
        half: Optional[bool] = None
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
            imgsz = get_config_value(self.config, 'optimization.imgsz', 640)
        if dynamic is None:
            dynamic = get_config_value(self.config, 'optimization.openvino_dynamic', True)
        if half is None:
            half = get_config_value(self.config, 'optimization.openvino_half', False)
        
        self.logger.info(f"导出为OpenVINO格式 (图像尺寸: {imgsz}, 动态: {dynamic}, FP16: {half})...")
        if not is_openvino_available():
            self.logger.warning(build_openvino_unavailable_hint())
            return self.model_path
        
        try:
            openvino_dir = Path(self.model_path).parent / 'openvino'
            self.model.export(format='openvino', imgsz=imgsz, dynamic=dynamic, half=half)
            
            if openvino_dir.exists():
                self.logger.info(f"OpenVINO导出成功: {openvino_dir}")
                self._total_exports += 1
                return str(openvino_dir)
            else:
                self.logger.warning("OpenVINO导出失败,返回原模型")
                return self.model_path
        
        except Exception as e:
            self.logger.warning(f"OpenVINO导出失败: {e}")
            self.logger.warning("提示: 需要安装openvino>=2024.0.0")
            return self.model_path
    
    def export_torchscript(
        self,
        imgsz: Optional[int] = None,
        half: Optional[bool] = None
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
            imgsz = get_config_value(self.config, 'optimization.imgsz', 640)
        if half is None:
            half = get_config_value(self.config, 'optimization.torchscript_half', False)
        
        self.logger.info(f"导出为TorchScript格式 (图像尺寸: {imgsz}, FP16: {half})...")
        
        try:
            torchscript_path = Path(self.model_path).parent / (Path(self.model_path).stem + '.torchscript')
            self.model.export(format='torchscript', imgsz=imgsz, half=half)
            
            if torchscript_path.exists():
                self.logger.info(f"TorchScript导出成功: {torchscript_path}")
                self._total_exports += 1
                return str(torchscript_path)
            else:
                self.logger.warning("TorchScript导出失败,返回原模型")
                return self.model_path
        
        except Exception as e:
            self.logger.warning(f"TorchScript导出失败: {e}")
            return self.model_path
    
    def _secure_delivery(self, file_path: str, format_name: str, is_half: bool) -> str:
        """🔴 核心：哈希锁定与原子化交付存档"""
        import hashlib
        import json
        
        # 计算 SHA256
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        file_hash = sha256_hash.hexdigest()
        
        # 准备元数据
        tag = "fp16" if is_half else "fp32"
        ext = Path(file_path).suffix
        new_name = f"{Path(file_path).stem}_{tag}_{file_hash[:8]}{ext}"
        new_path = Path(file_path).parent / new_name
        
        # 重命名并存盘
        try:
            os.rename(file_path, new_path)
            
            # 更新清单 (inventory.json)
            inventory_path = Path(file_path).parent / "inventory.json"
            inventory = {}
            if inventory_path.exists():
                try:
                    with open(inventory_path, "r") as f:
                        inventory = json.load(f)
                except Exception: pass
            
            inventory[new_name] = {
                "format": format_name,
                "precision": tag,
                "sha256": file_hash,
                "timestamp": __import__("datetime").datetime.now().isoformat()
            }
            
            with open(inventory_path, "w") as f:
                json.dump(inventory, f, indent=4)
            
            return str(new_path)
        except Exception as e:
            self.logger.warning(f"原子化锁定失败: {e}")
            return file_path

    def get_statistics(self) -> dict:
        """获取导出器统计信息"""
        stats = super().get_statistics()
        stats['total_exports'] = self._total_exports
        return stats
