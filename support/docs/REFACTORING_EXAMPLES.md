# 重构模块使用示例

本文档提供重构后模块的使用示例和最佳实践。

## 目录
- [模型优化模块 (optimization)](#模型优化模块)
- [设备检测模块 (device)](#设备检测模块)
- [迁移指南](#迁移指南)

---

## 模型优化模块

### 基础用法

#### 1. 模型导出

```python
from yolov8.optimization import ModelExporter

# 创建导出器
exporter = ModelExporter('yolov8n.pt')

# 导出为ONNX
onnx_path = exporter.export_onnx(imgsz=640, dynamic=True)
print(f"ONNX模型: {onnx_path}")

# 导出为TensorRT (需要NVIDIA GPU)
engine_path = exporter.export_tensorrt(fp16=True, workspace=4)
print(f"TensorRT引擎: {engine_path}")

# 导出为OpenVINO (适合Intel设备)
openvino_path = exporter.export_openvino(imgsz=640)
print(f"OpenVINO模型: {openvino_path}")
```

#### 2. 模型量化

```python
from yolov8.optimization import ModelQuantizer

# 创建量化器
quantizer = ModelQuantizer('yolov8n.pt')

# FP16量化 (推荐用于GPU)
fp16_path = quantizer.quantize_fp16(imgsz=640)
print(f"FP16模型: {fp16_path}")

# INT8量化 (需要校准数据)
int8_path = quantizer.quantize_int8()
print(f"INT8模型: {int8_path}")

# 动态量化 (无需校准数据)
dynamic_path = quantizer.dynamic_quantization()
print(f"动态量化模型: {dynamic_path}")
```

#### 3. 模型剪枝

```python
from yolov8.optimization import ModelPruner

# 创建剪枝器
pruner = ModelPruner('yolov8n.pt')

# 结构化剪枝 (推荐)
pruned_path = pruner.prune_model(
    pruning_ratio=0.3,
    prune_type='structured',
    pruning_method='l1'
)
print(f"剪枝后模型: {pruned_path}")

# 完整剪枝流水线
result = pruner.pruning_pipeline(
    pruning_ratio=0.3,
    pruning_type='structured'
)
print(f"压缩率: {result['compression_ratio']:.2f}%")
```

#### 4. 设备优化

```python
from yolov8.optimization import DeviceOptimizer

# 创建设备优化器
optimizer = DeviceOptimizer('yolov8n.pt')

# 自动检测设备并优化
optimized_path = optimizer.optimize_for_device(auto_detect=True)
print(f"优化后模型: {optimized_path}")

# 获取推荐模型
recommended = optimizer.get_recommended_model()
print(f"推荐模型: {recommended}")

# 获取设备优化建议
recommendations = optimizer.get_device_recommendations()
print(f"优化建议: {recommendations}")
```

### 高级用法

#### 组合使用多个优化器

```python
from yolov8.optimization import ModelPruner, ModelQuantizer, ModelExporter

# 1. 先剪枝
pruner = ModelPruner('yolov8n.pt')
pruned_path = pruner.prune_model(pruning_ratio=0.3)

# 2. 再量化
quantizer = ModelQuantizer(pruned_path)
quantized_path = quantizer.quantize_fp16()

# 3. 最后导出
exporter = ModelExporter(quantized_path)
final_path = exporter.export_tensorrt(fp16=True)

print(f"最终优化模型: {final_path}")
```

---

## 设备检测模块

### 基础用法

#### 1. 自动设备检测

```python
from yolov8.utils.device import DeviceDetector

# 创建检测器
detector = DeviceDetector()

# 自动检测设备类型
device_type = detector.detect()
print(f"设备类型: {device_type}")

# 获取设备详细信息
device_info = detector.get_device_info()
print(f"设备信息: {device_info}")

# 获取推荐配置
config = detector.get_recommended_config()
print(f"推荐配置: {config}")

# 打印完整报告
detector.print_detection_report()
```

#### 2. 使用专门检测器

```python
from yolov8.utils.device import JetsonDetector, GPUDetector, CPUDetector

# Jetson设备检测
jetson = JetsonDetector()
if jetson.is_this_device():
    model = jetson.get_jetson_model()
    print(f"Jetson型号: {model}")
    config = jetson.get_recommended_config()
    print(f"推荐配置: {config}")

# GPU检测
gpu = GPUDetector()
if gpu.is_this_device():
    gpu_info = gpu.get_gpu_info()
    print(f"GPU: {gpu_info['gpu_name']}")
    print(f"显存: {gpu_info['gpu_memory_mb']} MB")

# CPU检测
cpu = CPUDetector()
cpu_info = cpu.get_cpu_info()
memory_info = cpu.get_memory_info()
print(f"CPU核心数: {cpu_info['cpu_count']}")
print(f"总内存: {memory_info['total_memory_mb']} MB")
```

#### 3. 便捷函数

```python
from yolov8.utils.device import detect_device, get_optimized_config_for_device

# 快速检测
device_type, config = detect_device()
print(f"设备: {device_type}, 推荐模型: {config['recommended_model_size']}")

# 获取优化配置
config = get_optimized_config_for_device()
print(f"推荐图像尺寸: {config['recommended_imgsz']}")
print(f"推荐批次大小: {config['recommended_batch_size']}")
print(f"推荐格式: {config['recommended_format']}")
```

### 高级用法

#### 根据设备自动选择优化策略

```python
from yolov8.utils.device import DeviceDetector
from yolov8.optimization import DeviceOptimizer

# 检测设备
detector = DeviceDetector()
device_type = detector.detect()
config = detector.get_recommended_config()

# 根据设备类型选择优化策略
optimizer = DeviceOptimizer('yolov8n.pt')

if device_type == 'jetson':
    # Jetson设备使用TensorRT
    optimized = optimizer.optimize_for_device(target_device='jetson')
elif device_type == 'raspberry':
    # 树莓派使用ONNX
    optimized = optimizer.optimize_for_device(target_device='raspberry')
elif device_type == 'gpu':
    # GPU使用TensorRT + FP16
    optimized = optimizer.optimize_for_device(target_device='gpu')
else:
    # CPU使用ONNX
    optimized = optimizer.optimize_for_device(target_device='cpu')

print(f"优化后模型: {optimized}")
```

---

## 迁移指南

### 从旧接口迁移到新接口

#### 旧代码 (仍然可用)
```python
from yolov8.optimization import ModelOptimizer

optimizer = ModelOptimizer('yolov8n.pt')
onnx_path = optimizer.export_onnx(imgsz=640)
```

#### 新代码 (推荐)
```python
from yolov8.optimization import ModelExporter

exporter = ModelExporter('yolov8n.pt')
onnx_path = exporter.export_onnx(imgsz=640)
```

### 优势对比

| 特性 | 旧接口 | 新接口 |
|------|--------|--------|
| 代码清晰度 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 模块化 | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| 易于测试 | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| 性能 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| 向后兼容 | ✅ | ✅ |

### 推荐迁移步骤

1. **立即**: 新代码使用新接口
2. **短期 (1-2周)**: 逐步更新现有代码
3. **长期 (1-2月)**: 完全迁移到新接口

---

## 最佳实践

### 1. 选择合适的优化器

```python
# 根据目标选择
if target == '模型导出':
    from yolov8.optimization import ModelExporter
    optimizer = ModelExporter(model_path)
elif target == '模型量化':
    from yolov8.optimization import ModelQuantizer
    optimizer = ModelQuantizer(model_path)
elif target == '模型剪枝':
    from yolov8.optimization import ModelPruner
    optimizer = ModelPruner(model_path)
```

### 2. 使用配置管理

```python
from yolov8.optimization import ModelExporter
from yolov8.utils.config import ConfigManager

# 使用配置管理器
config = ConfigManager()
exporter = ModelExporter('yolov8n.pt', config_manager=config)

# 配置会自动应用
onnx_path = exporter.export_onnx()  # 使用配置中的默认值
```

### 3. 错误处理

```python
from yolov8.optimization import ModelExporter
import logging

logger = logging.getLogger(__name__)
exporter = ModelExporter('yolov8n.pt', logger=logger)

try:
    onnx_path = exporter.export_onnx()
    logger.info(f"导出成功: {onnx_path}")
except Exception as e:
    logger.error(f"导出失败: {e}")
```

---

## 常见问题

### Q1: 如何选择合适的量化方法?

**A**: 
- **FP16**: GPU设备,精度损失小
- **INT8**: 边缘设备,需要校准数据
- **动态量化**: 无校准数据时的替代方案

### Q2: 剪枝会影响精度吗?

**A**: 会有一定影响,建议:
- 剪枝比例 < 30%: 精度损失 < 1%
- 剪枝比例 30-50%: 精度损失 1-3%
- 剪枝后进行微调可恢复部分精度

### Q3: 如何验证优化效果?

**A**:
```python
from yolov8.optimization import ModelExporter

exporter = ModelExporter('yolov8n.pt')

# 获取统计信息
stats = exporter.get_statistics()
print(f"总导出次数: {stats['total_exports']}")

# 对比模型大小
original_size = exporter.get_model_size('yolov8n.pt')
optimized_size = exporter.get_model_size('yolov8n.onnx')
print(f"压缩率: {(1 - optimized_size/original_size)*100:.2f}%")
```

---

**文档更新时间**: 2026-01-29  
**适用版本**: ultralytics-8.2.25+
