"""
CPU设备检测模块
检测CPU和内存信息
"""
import os
import platform
import logging
from typing import Dict, Any, Optional

from .base import BaseDeviceDetector


class CPUDetector(BaseDeviceDetector):
    """
    CPU设备检测器
    检测CPU和内存信息
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """初始化CPU检测器"""
        super().__init__(logger)
    
    def is_this_device(self) -> bool:
        """
        CPU总是可用
        
        Returns:
            True
        """
        return True
    
    def get_cpu_info(self) -> Dict[str, Any]:
        """
        获取CPU详细信息
        
        Returns:
            CPU信息字典
        """
        if 'cpu_info' in self._detection_cache:
            return self._detection_cache['cpu_info']
        
        info = {
            'cpu_count': os.cpu_count() or 1,
            'cpu_architecture': platform.machine(),
            'system': platform.system(),
        }
        
        # 尝试获取CPU型号
        try:
            if platform.system() == 'Linux':
                with open('/proc/cpuinfo', 'r') as f:
                    for line in f:
                        if line.startswith('model name'):
                            info['cpu_model'] = line.split(':')[1].strip()
                            break
            elif platform.system() == 'Windows':
                import subprocess

                from yolov8.utils.common.process_utils import resolve_executable

                wmic = resolve_executable(
                    "wmic", windows_system_subdir="System32/wbem"
                )
                result = subprocess.run(  # noqa: S603 - trusted Windows utility
                    [wmic, 'cpu', 'get', 'name'],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if result.returncode == 0:
                    lines = result.stdout.strip().split('\n')
                    if len(lines) > 1:
                        info['cpu_model'] = lines[1].strip()
        except Exception as e:
            self.logger.debug(f"获取CPU型号失败: {e}")
        
        self._detection_cache['cpu_info'] = info
        return info
    
    def get_memory_info(self) -> Dict[str, Any]:
        """
        获取内存信息
        
        Returns:
            内存信息字典
        """
        if 'memory_info' in self._detection_cache:
            return self._detection_cache['memory_info']
        
        info = {
            'total_memory_mb': 0,
            'available_memory_mb': 0,
        }
        
        try:
            import psutil
            mem = psutil.virtual_memory()
            info['total_memory_mb'] = mem.total // (1024 * 1024)
            info['available_memory_mb'] = mem.available // (1024 * 1024)
        except ImportError:
            # 如果psutil不可用,尝试其他方法
            try:
                if platform.system() == 'Linux':
                    with open('/proc/meminfo', 'r') as f:
                        for line in f:
                            if line.startswith('MemTotal'):
                                mem_kb = int(line.split()[1])
                                info['total_memory_mb'] = mem_kb // 1024
                            elif line.startswith('MemAvailable'):
                                mem_kb = int(line.split()[1])
                                info['available_memory_mb'] = mem_kb // 1024
            except Exception as e:
                self.logger.debug(f"获取内存信息失败: {e}")
        
        self._detection_cache['memory_info'] = info
        return info
    
    def get_device_info(self) -> Dict[str, Any]:
        """
        获取CPU设备详细信息
        
        Returns:
            设备信息字典
        """
        cpu_info = self.get_cpu_info()
        memory_info = self.get_memory_info()
        
        return {
            'device_type': 'cpu',
            **cpu_info,
            **memory_info
        }
    
    def get_recommended_config(self) -> Dict[str, Any]:
        """
        获取CPU推荐配置
        
        Returns:
            推荐配置字典
        """
        cpu_info = self.get_cpu_info()
        memory_info = self.get_memory_info()
        
        cpu_count = cpu_info.get('cpu_count', 1)
        total_memory_mb = memory_info.get('total_memory_mb', 0)
        
        # 根据CPU核心数和内存推荐配置
        if cpu_count >= 8 and total_memory_mb >= 16384:  # 8核+, 16GB+
            return {
                'recommended_model_size': 's',
                'recommended_imgsz': 640,
                'recommended_batch_size': 4,
                'recommended_format': 'ONNX',
                'fp16': False,
            }
        elif cpu_count >= 4 and total_memory_mb >= 8192:  # 4核+, 8GB+
            return {
                'recommended_model_size': 'n',
                'recommended_imgsz': 640,
                'recommended_batch_size': 2,
                'recommended_format': 'ONNX',
                'fp16': False,
            }
        else:  # 低配置
            return {
                'recommended_model_size': 'n',
                'recommended_imgsz': 416,
                'recommended_batch_size': 1,
                'recommended_format': 'ONNX',
                'fp16': False,
            }
