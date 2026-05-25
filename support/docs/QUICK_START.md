# 快速开始指南

**最后更新**: 2026-01-26  
**版本**: 8.2.25

---

## 🚀 5分钟快速开始

### 1. 安装依赖

```bash
# 安装核心依赖
pip install -r yolov8/requirements.txt

# 安装GUI依赖（可选）
pip install PySide6 "PySide6-Fluent-Widgets[full]" colorlog
```

### 2. 运行第一个预测

```bash
# 使用默认模型预测图像
python main.py predict --source data/images/test

# 或启动GUI
python main.py --gui
```

### 3. 训练第一个模型

```bash
# 使用默认配置训练
python main.py train

# 或指定数据集配置
python main.py train --data-config config/datasets/coco_2017.yaml
```

---

## 📖 详细步骤

### 步骤1: 准备数据

```bash
# 数据目录结构
data/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### 步骤2: 配置项目

编辑 `yolov8/config.yaml`:

```yaml
paths:
  train: data/images/train
  val: data/images/val
  test: data/images/test

model:
  type: yolov8n.pt
  device: auto

training:
  epochs: 100
  batch: 16
```

### 步骤3: 开始训练

```bash
python main.py train --data-config config/datasets/coco_2017.yaml
```

### 步骤4: 使用模型预测

```bash
python main.py predict --source data/images/test --model runs/train/weights/best.pt
```

---

## 🎯 常用命令

### 训练相关

```bash
# 基础训练
python main.py train

# 知识蒸馏训练
python main.py train --teacher-model yolov8l.pt

# 遗传算法优化
python main.py train --evolve
```

### 预测相关

```bash
# 图像预测
python main.py predict --source image.jpg

# 视频检测
python main.py video --source video.mp4

# 摄像头检测
python main.py webcam
```

### 部署相关

```bash
# 自动部署
python main.py deploy --auto-detect

# 性能测试
python main.py deploy --benchmark
```

---

## 🔧 环境配置

### 设置环境变量

**Windows PowerShell**:
```powershell
$env:YOLO_TRAINING_EPOCHS = "100"
$env:YOLO_MODEL_DEVICE = "cuda:0"
```

**Linux/Mac**:
```bash
export YOLO_TRAINING_EPOCHS=100
export YOLO_MODEL_DEVICE=cuda:0
```

---

## 📚 下一步

- 查看[配置指南](CONFIG_GUIDE.md)了解详细配置
- 查看[使用示例](EXAMPLES.md)了解更多用法
- 查看[API参考](API_REFERENCE.md)了解编程接口
- 查看[最佳实践](BEST_PRACTICES.md)了解代码规范

---

**最后更新**: 2026-01-26
