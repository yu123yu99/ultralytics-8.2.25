"""
模型优化模块
包含模型导出、量化、剪枝、设备优化、基准测试、模型诊断等功能

重构说明:
- 原optimizer.py已拆分为多个专门模块
- 为保持向后兼容,仍可通过ModelOptimizer访问所有功能
- benchmark.py: PerformanceBenchmark 性能压测引擎
- model_diagnoser.py: ModelDiagnoser 模型黑盒诊断器
"""

# 导出新的模块化接口
from .base import BaseOptimizer, load_yolo_model, get_config_value
from .exporter import ModelExporter
from .quantizer import ModelQuantizer
from .pruner import ModelPruner, ChannelPruner
from .device_optimizer import DeviceOptimizer
from .quantum_hpo_engine import QuantumHPOEngine
from .quantum_optimizer import QuantumOptimizer

# 新增：基准测试与模型诊断
from .benchmark import PerformanceBenchmark, BenchmarkReport, BackendResult
from .model_diagnoser import ModelDiagnoser

# 导出旧的统一接口(向后兼容)
from .optimizer import ModelOptimizer

__all__ = [
    # 新接口(推荐使用)
    'BaseOptimizer',
    'ModelExporter',
    'ModelQuantizer',
    'ModelPruner',
    'DeviceOptimizer',
    'QuantumHPOEngine',
    'QuantumOptimizer',

    # 性能评测与诊断（新增）
    'PerformanceBenchmark',
    'BenchmarkReport',
    'BackendResult',
    'ModelDiagnoser',

    # 工具函数
    'load_yolo_model',
    'get_config_value',

    # 旧接口(向后兼容)
    'ModelOptimizer',
    'ChannelPruner',
]

