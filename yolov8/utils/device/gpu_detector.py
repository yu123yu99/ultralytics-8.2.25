"""
GPU设备检测模块
检测NVIDIA GPU和CUDA信息
"""
import logging
from typing import Dict, Any, Optional

from .base import BaseDeviceDetector


class GPUDetector(BaseDeviceDetector):
    """
    GPU设备检测器
    检测NVIDIA GPU和CUDA信息
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """初始化GPU检测器"""
        super().__init__(logger)
    
    def is_this_device(self) -> bool:
        """
        检测是否有可用的GPU
        
        Returns:
            是否有GPU可用
        """
        if 'has_gpu' in self._detection_cache:
            return self._detection_cache['has_gpu']
        
        has_gpu = False
        try:
            import torch
            has_gpu = torch.cuda.is_available()
        except Exception as exc:
            self.logger.debug("GPU可用性检测失败，按无GPU处理: %s", exc, exc_info=True)
        self._detection_cache['has_gpu'] = has_gpu
        return has_gpu
    
    def get_gpu_info(self) -> Dict[str, Any]:
        """
        获取GPU详细信息
        
        Returns:
            GPU信息字典
        """
        if 'gpu_info' in self._detection_cache:
            return self._detection_cache['gpu_info']
        
        info = {
            'gpu_count': 0,
            'gpu_name': None,
            'gpu_memory_mb': 0,
            'cuda_version': None,
        }
        
        try:
            import torch
            if torch.cuda.is_available():
                info['gpu_count'] = torch.cuda.device_count()
                info['gpu_name'] = torch.cuda.get_device_name(0)
                info['gpu_memory_mb'] = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
                info['cuda_version'] = torch.version.cuda
        except Exception as e:
            self.logger.debug(f"获取GPU信息失败: {e}")
        
        self._detection_cache['gpu_info'] = info
        return info
    
    def get_device_info(self) -> Dict[str, Any]:
        """
        获取GPU设备详细信息

        Returns:
            设备信息字典
        """
        if not self.is_this_device():
            return {}

        gpu_info = self.get_gpu_info()
        return {
            'device_type': 'gpu',
            'type': 'gpu',
            'description': f"GPU设备: {gpu_info.get('gpu_name', 'Unknown GPU')}",
            **gpu_info
        }
    
    def get_recommended_config(self) -> Dict[str, Any]:
        """
        获取GPU推荐配置

        Returns:
            推荐配置字典
        """
        gpu_info = self.get_gpu_info()
        gpu_memory_mb = gpu_info.get('gpu_memory_mb', 0)

        # 根据显存大小推荐配置
        if gpu_memory_mb >= 8192:  # 8GB+
            return {
                'recommended_model_size': 'l',
                'recommended_imgsz': 640,
                'recommended_batch_size': 16,
                'recommended_format': 'TensorRT',
                'fp16': True,
                'quantization': 'fp16',
                'export_formats': ['tensorrt', 'onnx'],
            }
        elif gpu_memory_mb >= 4096:  # 4GB+
            return {
                'recommended_model_size': 'm',
                'recommended_imgsz': 640,
                'recommended_batch_size': 8,
                'recommended_format': 'TensorRT',
                'fp16': True,
                'quantization': 'fp16',
                'export_formats': ['tensorrt', 'onnx'],
            }
        else:  # <4GB
            return {
                'recommended_model_size': 's',
                'recommended_imgsz': 640,
                'recommended_batch_size': 4,
                'recommended_format': 'ONNX',
                'fp16': True,
                'quantization': 'int8',
                'export_formats': ['onnx'],
            }
