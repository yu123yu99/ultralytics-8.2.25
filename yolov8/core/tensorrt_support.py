"""
TensorRT导出和推理支持
提供模型转换和加速推理功能
"""
from typing import Optional, Tuple, List
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class TensorRTExporter:
    """
    TensorRT模型导出器
    
    使用方法:
        >>> exporter = TensorRTExporter()
        >>> exporter.export(
>>>     model_path="yolov8/weights/yolov8n.pt",
        >>>     output_path="yolov8n.engine",
        >>>     precision="fp16",
        >>>     workspace_gb=4
        >>> )
    """
    
    def __init__(self):
        """初始化TensorRT导出器"""
        self.trt_available = self._check_tensorrt()
    
    def _check_tensorrt(self) -> bool:
        """检查TensorRT是否可用"""
        try:
            import tensorrt as trt
            logger.info(f"TensorRT版本: {trt.__version__}")
            return True
        except ImportError:
            logger.warning("TensorRT未安装，无法使用TensorRT加速")
            return False
    
    def export(
        self,
        model_path: str,
        output_path: str,
        precision: Optional[str] = None,
        workspace_gb: Optional[int] = None,
        batch_size: Optional[int] = None,
        img_size: Optional[Tuple[int, int]] = None
    ) -> bool:
        """
        导出模型为TensorRT格式
        
        Args:
            model_path: PyTorch模型路径
            output_path: 输出TensorRT引擎路径
            precision: 精度模式 ('fp32', 'fp16', 'int8')
            workspace_gb: 工作空间大小(GB)
            batch_size: 批大小
            img_size: 输入图像大小(height, width)
            
        Returns:
            bool: 是否成功
        """
        from yolov8.utils.config_manager import ConfigManager
        cfg = ConfigManager()
        if precision is None:
            precision = cfg.get("prediction.tensorrt.precision", "fp16")
        if workspace_gb is None:
            workspace_gb = cfg.get("prediction.tensorrt.workspace_gb", 4)
        if batch_size is None:
            batch_size = cfg.get("prediction.batch_size", 1)
        if img_size is None:
            imgsz = cfg.get("prediction.imgsz", 640)
            img_size = (imgsz, imgsz)

        if not self.trt_available:
            logger.error("TensorRT不可用，无法导出")
            return False
        
        try:
            import tensorrt as trt
            from ultralytics import YOLO
            
            logger.info(f"开始导出TensorRT模型: {model_path} → {output_path}")
            logger.info(f"配置: precision={precision}, workspace={workspace_gb}GB, batch={batch_size}")
            
            # 加载YOLO模型
            model = YOLO(model_path)
            
            # 导出为TensorRT
            # Ultralytics YOLO内置TensorRT导出支持
            success = model.export(
                format='engine',
                imgsz=img_size,
                half=(precision == 'fp16'),
                int8=(precision == 'int8'),
                batch=batch_size,
                workspace=workspace_gb,
                device=0  # 使用GPU 0
            )
            
            if success:
                logger.info(f"✅ TensorRT模型导出成功: {output_path}")
                return True
            else:
                logger.error("❌ TensorRT模型导出失败")
                return False
                
        except Exception as e:
            logger.error(f"导出TensorRT模型时出错: {e}", exc_info=True)
            return False


class TensorRTPredictor:
    """
    TensorRT推理引擎
    
    使用方法:
        >>> predictor = TensorRTPredictor("yolov8n.engine")
        >>> results = predictor.predict("image.jpg")
    """
    
    def __init__(self, engine_path: str):
        """
        初始化TensorRT预测器
        
        Args:
            engine_path: TensorRT引擎文件路径
        """
        self.engine_path = Path(engine_path)
        self.engine = None
        self.context = None
        self.model = None
        self._load_engine()
    
    def _load_engine(self):
        """加载TensorRT引擎"""
        try:
            # 优先使用Ultralytics YOLO加载模型，避免手动实例化带来的双倍显存占用
            from ultralytics import YOLO
            self.model = YOLO(str(self.engine_path))
            logger.info(f"✅ TensorRT引擎加载成功: {self.engine_path}")
        except Exception as e:
            logger.error(f"加载TensorRT引擎失败: {e}", exc_info=True)
            raise
    
    def predict(self, image_path: str, conf: Optional[float] = None, iou: Optional[float] = None):
        """
        使用TensorRT执行推理
        
        Args:
            image_path: 输入图像路径
            conf: 置信度阈值
            iou: IoU阈值
            
        Returns:
            推理结果
        """
        try:
            from yolov8.utils.config_manager import ConfigManager
            cfg = ConfigManager()
            
            if conf is None:
                conf = cfg.get("prediction.conf", 0.25)
            if iou is None:
                iou = cfg.get("prediction.iou", 0.7)
                
            if self.model is None:
                raise RuntimeError("TensorRT引擎未加载")
                
            results = self.model.predict(
                source=image_path,
                conf=conf,
                iou=iou,
                verbose=False
            )
            
            return results
            
        except Exception as e:
            logger.error(f"TensorRT推理失败: {e}", exc_info=True)
            return None


def auto_select_backend(model_path: str, config: dict) -> str:
    """
    自动选择最优推理后端
    
    Args:
        model_path: 模型路径
        config: 配置对象
        
    Returns:
        str: 'tensorrt', 'onnx', 或 'pytorch'
    """
    # 检查TensorRT配置
    tensorrt_enabled = config.get('prediction.tensorrt.enabled', default=False)
    
    if tensorrt_enabled:
        # 检查是否有TensorRT引擎
        engine_path = Path(model_path).with_suffix('.engine')
        if engine_path.exists():
            logger.info(f"使用TensorRT后端: {engine_path}")
            return 'tensorrt'
    
    # 检查ONNX
    onnx_path = Path(model_path).with_suffix('.onnx')
    if onnx_path.exists():
        logger.info(f"使用ONNX后端: {onnx_path}")
        return 'onnx'
    
    # 默认PyTorch
    logger.info(f"使用PyTorch后端: {model_path}")
    return 'pytorch'
