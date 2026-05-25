"""
向后兼容的模型优化器入口。

旧测试会使用 `import model_optimizer` 并对 `YOLO` 进行 patch:

    @patch('model_optimizer.YOLO')

这里将真实实现从 `optimization.optimizer` 透出，保持同名符号。
"""

from yolov8.optimization.optimizer import ModelOptimizer

def optimize_model(model_path, **kwargs):
    """便捷方法：优化并导出模型"""
    optimizer = ModelOptimizer(model_path)
    # 根据参数决定执行哪种优化，默认导出为 ONNX
    fmt = kwargs.get('format', 'onnx')
    return optimizer.export(format=fmt, **kwargs)

# 供测试 patch 使用的 YOLO 类（来自真实优化器依赖）
from ultralytics import YOLO

__all__ = ["ModelOptimizer", "optimize_model", "YOLO"]

