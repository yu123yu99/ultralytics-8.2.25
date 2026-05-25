"""
树莓派设备检测模块
检测Raspberry Pi设备(3/4/5等)
"""
import os
import logging
from typing import Dict, Any, Optional

from .base import BaseDeviceDetector


class RaspberryDetector(BaseDeviceDetector):
    """
    树莓派设备检测器
    支持检测Raspberry Pi 3/4/5等型号
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """初始化树莓派检测器"""
        super().__init__(logger)
        self._raspberry_model = None
    
    def is_this_device(self) -> bool:
        """
        检测是否为树莓派设备
        
        Returns:
            是否为树莓派设备
        """
        if 'is_raspberry' in self._detection_cache:
            return self._detection_cache['is_raspberry']
        
        # 检查树莓派特征文件
        raspberry_files = [
            '/proc/device-tree/model',
            '/sys/firmware/devicetree/base/model'
        ]
        
        is_raspberry = False
        for file_path in raspberry_files:
            if os.path.exists(file_path):
                try:
                    with open(file_path, 'r') as f:
                        content = f.read().lower()
                        if 'raspberry' in content:
                            is_raspberry = True
                            break
                except Exception as exc:
                    self.logger.debug("读取树莓派特征文件失败: %s (%s)", file_path, exc, exc_info=True)
        self._detection_cache['is_raspberry'] = is_raspberry
        return is_raspberry
    
    def get_raspberry_model(self) -> str:
        """
        获取树莓派型号
        
        Returns:
            树莓派型号字符串
        """
        if self._raspberry_model:
            return self._raspberry_model
        
        model = 'Unknown Raspberry Pi'
        
        try:
            if os.path.exists('/proc/device-tree/model'):
                with open('/proc/device-tree/model', 'r') as f:
                    model_str = f.read().strip('\x00')
                    
                    # 识别具体型号
                    if 'Pi 5' in model_str:
                        model = 'Raspberry Pi 5'
                    elif 'Pi 4' in model_str:
                        model = 'Raspberry Pi 4'
                    elif 'Pi 3' in model_str:
                        if 'Model B Plus' in model_str:
                            model = 'Raspberry Pi 3 Model B+'
                        else:
                            model = 'Raspberry Pi 3'
                    elif 'Pi 2' in model_str:
                        model = 'Raspberry Pi 2'
                    elif 'Zero' in model_str:
                        if '2' in model_str:
                            model = 'Raspberry Pi Zero 2'
                        else:
                            model = 'Raspberry Pi Zero'
        except Exception as e:
            self.logger.debug(f"读取树莓派型号失败: {e}")
        
        self._raspberry_model = model
        return model
    
    def get_device_info(self) -> Dict[str, Any]:
        """
        获取树莓派设备详细信息
        
        Returns:
            设备信息字典
        """
        if not self.is_this_device():
            return {}
        
        info = {
            'device_type': 'raspberry',
            'model': self.get_raspberry_model(),
            'cpu_count': os.cpu_count() or 4,
        }
        
        # 获取内存信息
        try:
            with open('/proc/meminfo', 'r') as f:
                for line in f:
                    if line.startswith('MemTotal'):
                        mem_kb = int(line.split()[1])
                        info['memory_mb'] = mem_kb // 1024
                        break
        except Exception as exc:
            self.logger.debug("读取树莓派内存信息失败: %s", exc, exc_info=True)
        return info
    
    def get_recommended_config(self) -> Dict[str, Any]:
        """
        获取树莓派推荐配置
        
        Returns:
            推荐配置字典
        """
        model = self.get_raspberry_model()
        
        # 根据不同树莓派型号推荐配置
        if 'Pi 5' in model:
            return {
                'recommended_model_size': 'n',
                'recommended_imgsz': 416,
                'recommended_batch_size': 2,
                'recommended_format': 'ONNX',
                'fp16': False,
            }
        elif 'Pi 4' in model:
            return {
                'recommended_model_size': 'n',
                'recommended_imgsz': 320,
                'recommended_batch_size': 1,
                'recommended_format': 'ONNX',
                'fp16': False,
            }
        else:  # Pi 3及更早型号
            return {
                'recommended_model_size': 'n',
                'recommended_imgsz': 256,
                'recommended_batch_size': 1,
                'recommended_format': 'ONNX',
                'fp16': False,
            }
