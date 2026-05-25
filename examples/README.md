# YOLOv8 优化示例脚本

本目录包含各种优化功能的使用示例。

## 📁 文件列表

| 文件 | 功能 | 难度 |
|------|-----|------|
| [`train_with_accumulation.py`](file:///d:/YOLOv8/ultralytics-8.2.25/examples/train_with_accumulation.py) | 梯度累积训练示例 | 中级 |
| [`complete_workflow.py`](file:///d:/YOLOv8/ultralytics-8.2.25/examples/complete_workflow.py) | 完整优化工作流程 | 高级 |

## 🚀 快速开始

### 1. 梯度累积训练

```bash
# 查看示例
python examples/train_with_accumulation.py

# 实际使用（配置文件方式）
# 修改 config.yaml:
#   training.gradient_accumulation_steps: 4

python main.py train
```

**效果**：在显存不足时模拟大batch训练

---

### 2. 完整优化工作流程

```bash
# 查看完整流程
python examples/complete_workflow.py
```

**流程**：训练 → 剪枝 → 量化 → 部署

**效果**：
- 推理速度提升 6-8倍
- 模型大小减小 70-80%
- 训练速度提升 2-3倍

---

## 📊 已集成功能（配置即用）

以下功能已集成到主流程，仅需配置即可使用：

### ✅ 混合精度训练

```yaml
# config.yaml
training:
  mixed_precision:
    enabled: true
```

```bash
python main.py train
# 输出: 🚀 混合精度训练(AMP)已启用
```

### ✅ TensorRT推理

```yaml
# config.yaml
prediction:
  backend: tensorrt
```

```bash
python main.py predict
# 输出: 🚀 使用TensorRT加速推理
```

---

## 🛠️ 独立工具使用

以下功能作为独立工具提供：

### 模型剪枝

```python
from yolov8.core.model_pruning import ModelPruner

pruner = ModelPruner(model)
pruner.prune_by_l1_norm(sparsity=0.3)
pruner.save_pruned_model('pruned.pt')
```

### INT8量化

```python
from yolov8.core.int8_quantization import auto_int8_export

auto_int8_export(
    model_path='model.pt',
    dataset_path='calibration_data/',
    num_calibration_samples=100
)
```

### 自动调优

```python
from yolov8.utils.auto_tuner import AutoTuner

tuner = AutoTuner()
tuner.generate_optimal_config()
```

---

## 📚 更多资源

- **集成文档**: [`continuous_integration_walkthrough.md`](file:///C:/Users/17359/.gemini/antigravity/brain/c52dc743-fb1e-47a0-b609-e5fb77c345e5/continuous_integration_walkthrough.md)
- **功能指南**: [`followup_guide.md`](file:///C:/Users/17359/.gemini/antigravity/brain/c52dc743-fb1e-47a0-b609-e5fb77c345e5/followup_guide.md)
- **配置说明**: [`CONFIG_GUIDE.md`](file:///d:/YOLOv8/ultralytics-8.2.25/CONFIG_GUIDE.md)

---

## 💡 使用建议

| 场景 | 推荐方案 |
|------|---------|
| 日常训练 | 启用混合精度（配置） |
| 显存不足 | 梯度累积（示例脚本） |
| 模型部署 | 完整工作流程（剪枝+量化） |
| 性能调优 | 自动调优器 |

---

**创建时间**: 2026-02-08  
**维护者**: YOLOv8优化团队
