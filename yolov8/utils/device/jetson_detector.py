"""
Jetson设备检测模块
检测NVIDIA Jetson设备(Nano, TX2, Xavier, Orin等)
"""
import os
import logging
from typing import Dict, Any, Optional

from .base import BaseDeviceDetector


class JetsonDetector(BaseDeviceDetector):
    """
    Jetson设备检测器
    支持检测Jetson Nano, TX2, Xavier, Orin等型号
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """初始化Jetson检测器"""
        super().__init__(logger)
        self._jetson_model = None
    
    def is_this_device(self) -> bool:
        """
        检测是否为Jetson设备
        
        Returns:
            是否为Jetson设备
        """
        if 'is_jetson' in self._detection_cache:
            return self._detection_cache['is_jetson']
        
        # 检查Jetson特征文件
        jetson_files = [
            '/etc/nv_tegra_release',
            '/sys/module/tegra_fuse',
            '/proc/device-tree/model'
        ]
        
        is_jetson = any(os.path.exists(f) for f in jetson_files)
        
        # 额外检查CUDA架构
        if not is_jetson:
            try:
                import torch
                if torch.cuda.is_available():
                    device_name = torch.cuda.get_device_name(0).lower()
                    is_jetson = 'tegra' in device_name or 'jetson' in device_name
            except Exception as exc:
                self.logger.debug("Jetson CUDA特征检测失败: %s", exc, exc_info=True)
        self._detection_cache['is_jetson'] = is_jetson
        return is_jetson
    
    def get_jetson_model(self) -> str:
        """
        获取Jetson设备型号
        
        Returns:
            Jetson型号字符串
        """
        if self._jetson_model:
            return self._jetson_model
        
        model = 'Unknown Jetson'
        
        try:
            # 从device-tree读取型号
            if os.path.exists('/proc/device-tree/model'):
                with open('/proc/device-tree/model', 'r') as f:
                    model_str = f.read().strip('\x00')
                    
                    # 识别具体型号
                    if 'Orin' in model_str:
                        if 'AGX' in model_str:
                            model = 'Jetson AGX Orin'
                        elif 'NX' in model_str:
                            model = 'Jetson Orin NX'
                        elif 'Nano' in model_str:
                            model = 'Jetson Orin Nano'
                        else:
                            model = 'Jetson Orin'
                    elif 'Xavier' in model_str:
                        if 'AGX' in model_str:
                            model = 'Jetson AGX Xavier'
                        elif 'NX' in model_str:
                            model = 'Jetson Xavier NX'
                        else:
                            model = 'Jetson Xavier'
                    elif 'TX2' in model_str:
                        model = 'Jetson TX2'
                    elif 'TX1' in model_str:
                        model = 'Jetson TX1'
                    elif 'Nano' in model_str:
                        model = 'Jetson Nano'
        except Exception as e:
            self.logger.debug(f"读取Jetson型号失败: {e}")
        
        self._jetson_model = model
        return model
    
    def get_device_info(self) -> Dict[str, Any]:
        """
        获取Jetson设备详细信息
        
        Returns:
            设备信息字典
        """
        if not self.is_this_device():
            return {}
        
        info = {
            'device_type': 'jetson',
            'model': self.get_jetson_model(),
            'cuda_available': False,
            'cuda_version': None,
            'tensorrt_available': False,
        }
        
        # 检查CUDA
        try:
            import torch
            if torch.cuda.is_available():
                info['cuda_available'] = True
                info['cuda_version'] = torch.version.cuda
        except Exception as exc:
            self.logger.debug("Jetson CUDA信息检测失败: %s", exc, exc_info=True)
        # 检查TensorRT
        try:
            import tensorrt as trt
            info['tensorrt_available'] = True
            info['tensorrt_version'] = trt.__version__
        except Exception as exc:
            self.logger.debug("Jetson TensorRT信息检测失败: %s", exc, exc_info=True)
        return info
    
    def get_recommended_config(self) -> Dict[str, Any]:
        """
        获取Jetson设备推荐配置
        
        Returns:
            推荐配置字典
        """
        model = self.get_jetson_model()
        
        # 根据不同Jetson型号推荐配置
        if 'Orin' in model:
            return {
                'recommended_model_size': 's',
                'recommended_imgsz': 640,
                'recommended_batch_size': 8,
                'recommended_format': 'TensorRT',
                'fp16': True,
            }
        elif 'Xavier' in model:
            return {
                'recommended_model_size': 's',
                'recommended_imgsz': 640,
                'recommended_batch_size': 4,
                'recommended_format': 'TensorRT',
                'fp16': True,
            }
        elif 'TX2' in model:
            return {
                'recommended_model_size': 'n',
                'recommended_imgsz': 416,
                'recommended_batch_size': 2,
                'recommended_format': 'TensorRT',
                'fp16': True,
            }
        else:  # Nano等
            return {
                'recommended_model_size': 'n',
                'recommended_imgsz': 320,
                'recommended_batch_size': 1,
                'recommended_format': 'TensorRT',
                'fp16': True,
            }
