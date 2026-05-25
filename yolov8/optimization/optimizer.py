"""
统一的模型优化模块
整合模型剪枝、量化、格式转换功能的统一接口层

此模块作为优化功能的统一入口点,将具体实现委托给专门的模块:
- ModelPruner: 模型剪枝
- ModelQuantizer: 模型量化
- ModelExporter: 模型导出

使用示例:
    optimizer = ModelOptimizer('yolov8/weights/yolov8n.pt')
    
    # 剪枝
    optimizer.prune(pruning_ratio=0.3)
    
    # 量化
    optimizer.quantize(quant_type='int8')
    
    # 导出
    optimizer.export(format='onnx')
"""
import os
import logging
from pathlib import Path
from typing import Optional, Any, Dict
from torch.utils.data import DataLoader

# 导入专门的优化器
from .pruner import ModelPruner
from .quantizer import ModelQuantizer
from .exporter import ModelExporter
from .base import BaseOptimizer, load_yolo_model, get_config_value
from ultralytics import YOLO
from yolov8.utils.inference_config import build_inference_params

# 导入配置管理器
try:
    from yolov8.utils.config import ConfigManager, config
except ImportError:
    class ConfigManager:
        def get(self, key_path: str, default=None):
            return default
    config = ConfigManager()

# 导入设备检测器
try:
    from yolov8.utils.device import DeviceDetector, get_optimized_config_for_device
except ImportError:
    DeviceDetector = None
    get_optimized_config_for_device = None


class ModelOptimizer:
    """
    统一的模型优化器接口
    
    此类作为优化功能的统一入口点,将具体实现委托给专门的模块。
    不再包含具体实现,只负责:
    1. 参数验证和配置管理
    2. 调度和协调各个专门的优化器
    3. 提供统一的API接口
    
    Attributes:
        model_path: 模型文件路径
        logger: 日志记录器
        config: 配置管理器
        pruner: 剪枝器实例
        quantizer: 量化器实例
        exporter: 导出器实例
    """
    
    def __init__(
        self, 
        model_path: str, 
        logger: Optional[logging.Logger] = None, 
        config_manager: Optional[Any] = None,
        yolo_class: Optional[Any] = None
    ):
        """
        初始化优化器
        
        Args:
            model_path: 模型文件路径
            logger: 日志记录器(可选)
            config_manager: 配置管理器实例(可选)
            yolo_class: YOLO类(用于依赖注入,主要用于测试)
        """
        self.model_path = model_path
        self.logger = logger or logging.getLogger(__name__)
        self.config = config_manager or config
        self.yolo_class = yolo_class
        
        # 初始化专门的优化器(延迟初始化,按需创建)
        self._pruner = None
        self._quantizer = None
        self._exporter = None
        self._device_optimizer = None
        
        # 直接使用 YOLO 类以兼容测试中的 patch
        # 优先使用注入的 yolo_class
        try:
            cls = self.yolo_class or YOLO
            self.model = cls(model_path)
            self.logger.info(f"已加载模型: {model_path}")
        except Exception as e:
            # 如果是测试环境可能文件不存在，回退到 load_yolo_model 的模拟逻辑
            from .base import load_yolo_model
            self.model = load_yolo_model(model_path, logger=self.logger, yolo_class=self.yolo_class)
        
        # 设备检测
        auto_detect = get_config_value(self.config, 'optimization.auto_detect_device', True)
        if DeviceDetector and auto_detect:
            self.device = DeviceDetector().detect()
            self.logger.info(f"检测到设备: {self.device}")
        else:
            self.device = build_inference_params(self.config)["device"]
        
        # 获取推荐模型
        self.recommended_model = self.get_recommended_model(auto_detect=auto_detect)
        
        self.logger.info(f"ModelOptimizer 初始化完成: {model_path}")
        self.logger.info(f"推荐模型: {self.recommended_model}")
    
    @property
    def pruner(self) -> ModelPruner:
        """延迟初始化剪枝器"""
        if self._pruner is None:
            self._pruner = ModelPruner(
                self.model_path,
                logger=self.logger,
                config_manager=self.config,
                yolo_class=self.yolo_class
            )
        return self._pruner
    
    @property
    def quantizer(self) -> ModelQuantizer:
        """延迟初始化量化器"""
        if self._quantizer is None:
            self._quantizer = ModelQuantizer(
                self.model_path,
                logger=self.logger,
                config_manager=self.config,
                yolo_class=self.yolo_class
            )
        return self._quantizer
    
    @property
    def exporter(self) -> ModelExporter:
        """延迟初始化导出器"""
        if self._exporter is None:
            self._exporter = ModelExporter(
                self.model_path,
                logger=self.logger,
                config_manager=self.config,
                yolo_class=self.yolo_class
            )
        return self._exporter

    @property
    def device_optimizer(self):
        """Lazy device optimizer bridge for legacy callers."""
        if self._device_optimizer is None:
            from .device_optimizer import DeviceOptimizer

            self._device_optimizer = DeviceOptimizer(
                self.model_path,
                logger=self.logger,
                config_manager=self.config,
            )
        return self._device_optimizer
    
    def get_recommended_model(self, auto_detect: bool = True) -> str:
        """
        根据检测到的设备类型自动推荐最佳模型
        
        Args:
            auto_detect: 是否自动检测设备
        
        Returns:
            推荐的模型路径(如 'yolov8/weights/yolov8n.pt', 'yolov8/weights/yolov8s.pt' 等)
        """
        if not auto_detect or not get_optimized_config_for_device:
            return "yolov8/weights/yolov8n.pt"
        
        try:
            device_config = get_optimized_config_for_device(self.device)
            recommended = device_config.get("recommended_model", "yolov8/weights/yolov8n.pt")
            if "/" not in str(recommended) and "\\" not in str(recommended):
                recommended = f"yolov8/weights/{recommended}"
            self.logger.info(f"为设备 {self.device} 推荐模型: {recommended}")
            return recommended
        except Exception as e:
            self.logger.warning(f"获取推荐模型失败: {e}, 使用默认模型")
            return "yolov8/weights/yolov8n.pt"
    
    # ==================== 剪枝相关方法 ====================
    
    def optimize_for_device(self, target_device: Optional[str] = None, auto_detect: bool = True) -> str:
        """Delegate device-specific optimization through the dedicated optimizer."""
        return self.device_optimizer.optimize_for_device(
            target_device=target_device,
            auto_detect=auto_detect,
        )

    def get_device_recommendations(self) -> Dict[str, Any]:
        """Expose device recommendations through the unified optimizer entrypoint."""
        return self.device_optimizer.get_device_recommendations()

    def prune(
        self,
        pruning_ratio: float = 0.3,
        prune_type: str = 'structured',
        **kwargs
    ) -> str:
        """
        执行模型剪枝
        
        委托给 ModelPruner 执行具体剪枝操作
        
        Args:
            pruning_ratio: 剪枝比例 (0-1)
            prune_type: 剪枝类型 ('structured' 或 'unstructured')
            **kwargs: 其他参数传递给 pruner
        
        Returns:
            剪枝后的模型路径
        """
        self.logger.info(f"开始剪枝: ratio={pruning_ratio}, type={prune_type}")
        return self.pruner.optimize(
            pruning_ratio=pruning_ratio,
            prune_type=prune_type,
            **kwargs
        )
    
    def pruning_pipeline(
        self,
        pruning_ratio: float = 0.3,
        pruning_type: str = 'unstructured',
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        完整的剪枝流水线
        
        委托给 ModelPruner 执行
        
        Args:
            pruning_ratio: 剪枝比例
            pruning_type: 剪枝类型
            output_path: 输出路径
        
        Returns:
            剪枝结果字典
        """
        return self.pruner.pruning_pipeline(
            pruning_ratio=pruning_ratio,
            pruning_type=pruning_type,
            output_path=output_path
        )
    
    # ==================== 量化相关方法 ====================
    
    def quantize(
        self,
        quant_type: str = 'dynamic',
        **kwargs
    ) -> str:
        """
        执行模型量化
        
        委托给 ModelQuantizer 执行具体量化操作
        
        Args:
            quant_type: 量化类型 ('int8', 'fp16', 'dynamic')
            **kwargs: 其他参数传递给 quantizer
        
        Returns:
            量化后的模型路径
        """
        self.logger.info(f"开始量化: type={quant_type}")
        return self.quantizer.optimize(
            quant_type=quant_type,
            **kwargs
        )
    
    def quantize_int8(
        self,
        imgsz: Optional[int] = None,
        calibration_data: Optional[Any] = None
    ) -> str:
        """
        INT8量化 (🔴 增强：支持自动化校准)
        
        Args:
            imgsz: 输入图像尺寸
            calibration_data: 校准数据集，为 None 则触发自动化校准
        
        Returns:
            量化后的模型路径
        """
        if calibration_data is None:
            self.logger.info("未提供校准集，启动自动化样本挖掘校准 (Auto-Calibration)...")
            calibration_data = self._build_auto_calibration_set()
            
        return self.quantizer.quantize_int8(
            imgsz=imgsz,
            calibration_data=calibration_data
        )
    
    def _build_auto_calibration_set(self) -> str:
        """从 mined_samples 构建自动化校准集路径"""
        from yolov8.utils.config import ConfigManager
        cfg = ConfigManager()
        sample_dir = cfg.get("storage.mined_samples", default="mined_samples")
        
        if not os.path.exists(sample_dir) or not os.listdir(sample_dir):
            self.logger.warning(f"校准集目录 {sample_dir} 为空，量化精度可能受损")
            return "" # 返回空，由后端处理默认逻辑
            
        self.logger.info(f"已锁定校准源: {sample_dir}")
        return sample_dir
    
    def quantize_fp16(self, imgsz: Optional[int] = None) -> str:
        """
        FP16半精度量化
        
        委托给 ModelQuantizer 执行
        
        Args:
            imgsz: 输入图像尺寸
        
        Returns:
            量化后的模型路径
        """
        return self.quantizer.quantize_fp16(imgsz=imgsz)
    
    def dynamic_quantization(self) -> str:
        """
        动态量化
        
        委托给 ModelQuantizer 执行
        
        Returns:
            量化后的模型路径
        """
        return self.quantizer.dynamic_quantization()
    
    # ==================== 导出相关方法 ====================
    
    def export(
        self,
        format: str = 'onnx',
        **kwargs
    ) -> str:
        """
        导出模型到指定格式
        
        委托给 ModelExporter 执行具体导出操作
        
        Args:
            format: 导出格式 ('onnx', 'tensorrt', 'openvino', 'torchscript')
            **kwargs: 其他参数传递给 exporter
        
        Returns:
            导出后的模型路径
        """
        self.logger.info(f"开始导出: format={format}")
        return self.exporter.optimize(
            format=format,
            **kwargs
        )
    
    def export_onnx(
        self,
        imgsz: Optional[int] = None,
        dynamic: Optional[bool] = None,
        half: Optional[bool] = None
    ) -> str:
        """
        导出为ONNX格式
        
        委托给 ModelExporter 执行
        
        Args:
            imgsz: 输入图像尺寸
            dynamic: 动态输入尺寸
            half: FP16精度
        
        Returns:
            ONNX模型路径
        """
        return self.exporter.export_onnx(
            imgsz=imgsz,
            dynamic=dynamic,
            half=half
        )
    
    def export_tensorrt(
        self,
        imgsz: Optional[int] = None,
        fp16: Optional[bool] = None,
        workspace: Optional[int] = None
    ) -> str:
        """
        导出为TensorRT引擎
        
        委托给 ModelExporter 执行
        
        Args:
            imgsz: 输入图像尺寸
            fp16: 是否使用FP16
            workspace: 工作空间大小(GB)
        
        Returns:
            TensorRT引擎路径
        """
        return self.exporter.export_tensorrt(
            imgsz=imgsz,
            fp16=fp16,
            workspace=workspace
        )
    
    def export_openvino(
        self,
        imgsz: Optional[int] = None,
        dynamic: Optional[bool] = None,
        half: Optional[bool] = None
    ) -> str:
        """
        导出为OpenVINO格式
        
        委托给 ModelExporter 执行
        
        Args:
            imgsz: 输入图像尺寸
            dynamic: 动态输入尺寸
            half: FP16精度
        
        Returns:
            OpenVINO模型目录路径
        """
        return self.exporter.export_openvino(
            imgsz=imgsz,
            dynamic=dynamic,
            half=half
        )
    
    def export_torchscript(
        self,
        imgsz: Optional[int] = None,
        half: Optional[bool] = None
    ) -> str:
        """
        导出为TorchScript格式
        
        委托给 ModelExporter 执行
        
        Args:
            imgsz: 输入图像尺寸
            half: FP16精度
        
        Returns:
            TorchScript模型路径
        """
        return self.exporter.export_torchscript(
            imgsz=imgsz,
            half=half
        )
    
    # ==================== 统计和工具方法 ====================
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取所有优化器的统计信息
        
        Returns:
            包含所有优化器统计信息的字典
        """
        stats = {
            'model_path': self.model_path,
            'device': self.device,
            'recommended_model': self.recommended_model,
        }
        
        # 只获取已初始化的优化器的统计信息
        if self._pruner is not None:
            stats['pruner'] = self._pruner.get_statistics()
        if self._quantizer is not None:
            stats['quantizer'] = self._quantizer.get_statistics()
        if self._exporter is not None:
            stats['exporter'] = self._exporter.get_statistics()
        
        return stats


    def get_model_size(self) -> float:
        """
        获取模型文件大小（MB）

        Returns:
            模型文件大小（MB），文件不存在时返回 0.0
        """
        import os
        try:
            if os.path.exists(self.model_path):
                return os.path.getsize(self.model_path) / (1024 * 1024)
        except Exception as e:
            self.logger.warning(f"获取模型大小失败: {e}")
        return 0.0


# 向后兼容:保留旧的类名
UnifiedModelOptimizer = ModelOptimizer
