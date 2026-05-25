"""
设备检测主模块
协调各个专门的设备检测器,提供统一的检测接口
"""
import logging
from typing import Dict, Any, Optional

from .base import BaseDeviceDetector
from .jetson_detector import JetsonDetector
from .raspberry_detector import RaspberryDetector
from .gpu_detector import GPUDetector
from .cpu_detector import CPUDetector


class DeviceDetector:
    """
    设备检测器(主协调器)
    自动检测设备类型并返回详细信息
    """
    
    DEVICE_TYPES = {
        "jetson": "NVIDIA Jetson 设备 (推荐TensorRT)",
        "raspberry": "树莓派设备 (推荐ONNX)",
        "x86": "x86边缘设备 (推荐OpenVINO)",
        "gpu": "GPU设备 (推荐TensorRT)",
        "cpu": "CPU设备 (推荐ONNX)"
    }
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化设备检测器
        
        Args:
            logger: 日志记录器(可选,默认使用StandardizedLogger)
        """
        if logger is None:
            try:
                from yolov8.utils.common.standardized_logger import get_logger
                self.logger = get_logger(__name__)
            except ImportError:
                self.logger = logging.getLogger(__name__)
        else:
            self.logger = logger
        
        # 初始化各个专门检测器
        self.jetson_detector = JetsonDetector(self.logger)
        self.raspberry_detector = RaspberryDetector(self.logger)
        self.gpu_detector = GPUDetector(self.logger)
        self.cpu_detector = CPUDetector(self.logger)
        
        # 检测结果缓存
        self._detected_device = None
        self._device_info = None
        
        # 统计信息
        self._total_detections = 0
    
    def detect(self, force_redetect: bool = False) -> str:
        """
        自动检测设备类型
        
        Args:
            force_redetect: 是否强制重新检测
            
        Returns:
            设备类型: 'jetson', 'raspberry', 'x86', 'gpu', 'cpu'
        """
        if self._detected_device and not force_redetect:
            return self._detected_device
        
        self.logger.info("开始设备检测...")
        self._total_detections += 1
        
        # 按优先级检测
        # 1. Jetson设备
        if self.jetson_detector.is_this_device():
            self._detected_device = 'jetson'
            self.logger.info(f"[OK] 检测到Jetson设备: {self.jetson_detector.get_jetson_model()}")
        
        # 2. 树莓派设备
        elif self.raspberry_detector.is_this_device():
            self._detected_device = 'raspberry'
            self.logger.info(f"[OK] 检测到树莓派设备: {self.raspberry_detector.get_raspberry_model()}")
        
        # 3. x86边缘设备(低功耗CPU)
        elif self._is_x86_edge_device():
            self._detected_device = 'x86'
            self.logger.info("[OK] 检测到x86边缘设备")
        
        # 4. GPU设备
        elif self.gpu_detector.is_this_device():
            self._detected_device = 'gpu'
            gpu_info = self.gpu_detector.get_gpu_info()
            self.logger.info(f"[OK] 检测到GPU设备: {gpu_info.get('gpu_name', 'Unknown GPU')}")
        
        # 5. CPU设备(默认)
        else:
            self._detected_device = 'cpu'
            cpu_info = self.cpu_detector.get_cpu_info()
            self.logger.info(f"[OK] 检测到CPU设备: {cpu_info.get('cpu_count', 1)}核")
        
        return self._detected_device
    
    def _is_x86_edge_device(self) -> bool:
        """
        检测是否为x86边缘设备
        
        Returns:
            是否为x86边缘设备
        """
        import platform
        
        # 检查是否为x86架构
        machine = platform.machine().lower()
        if 'x86' not in machine and 'amd64' not in machine:
            return False
        
        # 检查CPU核心数和内存(边缘设备通常配置较低)
        cpu_info = self.cpu_detector.get_cpu_info()
        memory_info = self.cpu_detector.get_memory_info()
        
        cpu_count = cpu_info.get('cpu_count', 0)
        total_memory_mb = memory_info.get('total_memory_mb', 0)
        
        # 判断标准:4核以下或8GB内存以下
        is_edge = cpu_count <= 4 or total_memory_mb <= 8192
        
        return is_edge
    
    def get_device_info(self) -> Dict[str, Any]:
        """
        获取检测到的设备详细信息
        
        Returns:
            设备信息字典
        """
        if self._device_info:
            return self._device_info
        
        device_type = self.detect()
        
        # 根据设备类型获取详细信息
        if device_type == 'jetson':
            self._device_info = self.jetson_detector.get_device_info()
        elif device_type == 'raspberry':
            self._device_info = self.raspberry_detector.get_device_info()
        elif device_type == 'gpu':
            self._device_info = self.gpu_detector.get_device_info()
        else:  # cpu or x86
            self._device_info = self.cpu_detector.get_device_info()
            self._device_info['device_type'] = device_type
        
        return self._device_info
    
    def get_recommended_config(self) -> Dict[str, Any]:
        """
        获取针对当前设备的推荐配置
        
        Returns:
            推荐配置字典
        """
        device_type = self.detect()
        
        # 根据设备类型获取推荐配置
        if device_type == 'jetson':
            config = self.jetson_detector.get_recommended_config()
        elif device_type == 'raspberry':
            config = self.raspberry_detector.get_recommended_config()
        elif device_type == 'gpu':
            config = self.gpu_detector.get_recommended_config()
        else:  # cpu or x86
            config = self.cpu_detector.get_recommended_config()
        
        # 添加设备类型
        config['target_device'] = device_type
        
        return config
    
    def print_detection_report(self):
        """打印设备检测报告"""
        device_type = self.detect()
        device_info = self.get_device_info()
        config = self.get_recommended_config()
        
        self.logger.info("=" * 70)
        self.logger.info("设备检测报告")
        self.logger.info("=" * 70)
        self.logger.info(f"设备类型: {device_type} - {self.DEVICE_TYPES.get(device_type, 'Unknown')}")
        
        # 打印设备详细信息
        for key, value in device_info.items():
            if key != 'device_type':
                self.logger.info(f"  {key}: {value}")
        
        self.logger.info("-" * 70)
        self.logger.info("推荐配置:")
        for key, value in config.items():
            self.logger.info(f"  {key}: {value}")
        self.logger.info("=" * 70)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取设备检测统计信息
        
        Returns:
            统计字典
        """
        return {
            'total_detections': self._total_detections,
            'detected_device': self._detected_device,
        }
    
    def reset_statistics(self):
        """重置统计信息"""
        self._total_detections = 0
    
    def clear_cache(self):
        """清除检测缓存"""
        self._detected_device = None
        self._device_info = None
        self.jetson_detector.clear_cache()
        self.raspberry_detector.clear_cache()
        self.gpu_detector.clear_cache()
        self.cpu_detector.clear_cache()


# 便捷函数
def detect_device(logger: Optional[logging.Logger] = None) -> tuple:
    """
    便捷函数:检测设备并返回设备类型和推荐配置
    
    Args:
        logger: 日志记录器(可选)
        
    Returns:
        (设备类型, 推荐配置)
    """
    detector = DeviceDetector(logger)
    device_type = detector.detect()
    config = detector.get_recommended_config()
    return device_type, config


def get_optimized_config_for_device(
    device_type: Optional[str] = None,
    logger: Optional[logging.Logger] = None
) -> Dict[str, Any]:
    """
    获取针对指定设备的优化配置
    如果未指定设备类型,则自动检测

    Args:
        device_type: 设备类型(None则自动检测)
        logger: 日志记录器

    Returns:
        优化配置字典（包含 target_device 键）
    """
    detector = DeviceDetector(logger)

    if device_type is None:
        device_type = detector.detect()

    # 根据传入的 device_type 强制使用对应子检测器获取配置
    if device_type == 'jetson':
        config = detector.jetson_detector.get_recommended_config()
    elif device_type == 'raspberry':
        config = detector.raspberry_detector.get_recommended_config()
    elif device_type == 'gpu':
        config = detector.gpu_detector.get_recommended_config()
    else:  # cpu or x86
        config = detector.cpu_detector.get_recommended_config()

    config['target_device'] = device_type
    if 'export_formats' not in config:
        _fmt_map = {
            'gpu': ['tensorrt', 'onnx'],
            'jetson': ['tensorrt'],
            'raspberry': ['onnx'],
            'x86': ['openvino', 'onnx'],
            'cpu': ['onnx'],
        }
        config['export_formats'] = _fmt_map.get(device_type, ['onnx'])
    return config
