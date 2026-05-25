# 配置管理指南

**版本**: 8.2.25  
**更新时间**: 2026-01-24

---

## 📋 配置文件说明

### 配置文件位置

**唯一配置文件**: `yolov8/config.yaml`

**模板文件**: `config.template.yaml` (仅供参考，不会被加载)

### 配置优先级

配置加载遵循以下优先级（从高到低）：

1. **环境变量** (最高优先级)
2. **命令行参数**
3. **yolov8/config.yaml**
4. **默认值** (最低优先级)

---

## 🔧 配置结构

### 完整配置示例

```yaml
# 路径配置
paths:
  dataset: data
  train: data/images/train
  val: data/images/val
  test: data/images/test
  data_config: config/datasets/coco_2017.yaml
  output: runs/detect
  images: data/images
  videos: data/videos
  temp: temp

# 模型配置
model:
  type: yolov8n.pt
  path: yolov8n.pt
  device: auto  # auto, cpu, cuda, cuda:0, mps
  imgsz: 640    # 32-1280

# 训练配置
training:
  epochs: 200              # 1-1000
  batch: 16                # 1-256
  workers: 8               # 0-32
  optimizer: SGD           # SGD, Adam, AdamW
  lr0: 0.001              # 0-1
  amp: true               # 混合精度训练
  resume: true            # 恢复训练
  name: train             # 实验名称
  pre_check_dataset: true # 训练前检查数据集
  auto_fix_dataset: false # 自动修复数据集
  continue_on_quality_issues: false

# 预测配置
prediction:
  conf: 0.25    # 0-1
  iou: 0.7      # 0-1
  max_det: 300  # 1-1000
  save: true

# 视频检测配置
video:
  default_source: "0"  # 摄像头ID或视频路径
  webcam_fps: 30.0     # 0-120
  conf: 0.25
  iou: 0.7

# 摄像头配置
webcam:
  device_id: 0
  show_result: true
  save_screenshot: true
  screenshot_dir: temp/webcam_screenshots

# TTS配置
tts:
  enabled: false
  engine: auto
  cooldown: 2.0
  min_confidence: 0.5

# 可视化配置
visualization:
  enabled: true
  show_panel: true
  show_count: true
  panel_alpha: 0.85
  font_scale: 1.0
```

---

## 🌍 环境变量覆盖

### 使用方法

环境变量格式: `YOLO_<SECTION>_<KEY>`

**示例**:

```bash
# Windows PowerShell
$env:YOLO_TRAINING_EPOCHS = "100"
$env:YOLO_TRAINING_BATCH = "32"
$env:YOLO_MODEL_DEVICE = "cuda:0"

# Linux/Mac
export YOLO_TRAINING_EPOCHS=100
export YOLO_TRAINING_BATCH=32
export YOLO_MODEL_DEVICE=cuda:0
```

### 支持的环境变量

| 环境变量 | 对应配置 | 类型 | 示例 |
|---------|---------|------|------|
| `YOLO_TRAINING_EPOCHS` | training.epochs | int | 100 |
| `YOLO_TRAINING_BATCH` | training.batch | int | 32 |
| `YOLO_MODEL_DEVICE` | model.device | str | cuda:0 |
| `YOLO_MODEL_IMGSZ` | model.imgsz | int | 640 |
| `YOLO_PREDICTION_CONF` | prediction.conf | float | 0.5 |
| `YOLO_TTS_ENABLED` | tts.enabled | bool | true |

---

## ✅ 配置验证

### 自动验证

配置加载时会自动验证：

- ✅ 类型检查
- ✅ 范围检查
- ✅ 必填字段检查
- ✅ 路径存在性检查

### 验证示例

```python
from yolov8.utils.config_schema import load_config_with_validation

# 加载并验证配置
try:
    config = load_config_with_validation("yolov8/config.yaml")
    print("✓ 配置验证通过")
except ValueError as e:
    print(f"✗ 配置验证失败: {e}")
```

### 常见验证错误

**1. 类型错误**:
```yaml
# 错误
training:
  epochs: "100"  # 应该是整数，不是字符串

# 正确
training:
  epochs: 100
```

**2. 范围错误**:
```yaml
# 错误
training:
  batch: 512  # 超出范围 (1-256)

# 正确
training:
  batch: 64
```

**3. 路径错误**:
```yaml
# 错误
model:
  path: nonexistent.pt  # 文件不存在

# 正确
model:
  path: yolov8n.pt  # 确保文件存在
```

---

## 🔍 配置访问

### Python 代码中访问配置

```python
from yolov8.utils.config_schema import load_config_with_validation

# 加载配置
config = load_config_with_validation()

# 访问配置（点号分隔）
epochs = config.get('training.epochs')  # 200
batch = config.get('training.batch')    # 16
device = config.get('model.device')     # auto

# 设置配置
config.set('training.epochs', 300)

# 直接访问
epochs = config.training.epochs
batch = config.training.batch
```

---

## 📝 配置最佳实践

### 1. 开发环境

```yaml
# 开发环境配置
training:
  epochs: 10          # 少量轮数快速验证
  batch: 8            # 小批次
  pre_check_dataset: true
  
model:
  device: cpu         # CPU 调试
```

### 2. 生产环境

```yaml
# 生产环境配置
training:
  epochs: 200
  batch: 32
  amp: true           # 启用混合精度
  
model:
  device: cuda        # GPU 训练
```

### 3. 边缘设备

```yaml
# 边缘设备配置
model:
  imgsz: 320          # 小尺寸
  device: cpu
  
prediction:
  conf: 0.5           # 高置信度
  max_det: 100        # 限制检测数
```

---

## 🔄 配置迁移

### 从旧版本迁移

**旧配置文件位置**:
- `config.yaml` (根目录) ❌ 已删除
- `config.example.yaml` ❌ 已重命名

**新配置文件位置**:
- `yolov8/config.yaml` ✅ 唯一配置文件
- `config.template.yaml` ✅ 模板文件

**迁移步骤**:

1. 备份旧配置
2. 复制 `config.template.yaml` 为 `yolov8/config.yaml`
3. 根据旧配置修改新配置
4. 运行验证

```bash
# 验证配置
python -c "from yolov8.utils.config_schema import load_config_with_validation; load_config_with_validation()"
```

---

## 🐛 故障排除

### 问题 1: 配置文件未找到

**错误**:
```
FileNotFoundError: 配置文件不存在: yolov8/config.yaml
```

**解决**:
```bash
# 复制模板文件
cp config.template.yaml yolov8/config.yaml
```

### 问题 2: 配置验证失败

**错误**:
```
ValueError: 配置验证失败:
model.path: 文件不存在 - yolov8n.pt
```

**解决**:
1. 检查模型文件是否存在
2. 下载缺失的模型文件
3. 更新配置文件中的路径

### 问题 3: 环境变量不生效

**检查**:
```bash
# Windows
echo $env:YOLO_TRAINING_EPOCHS

# Linux/Mac
echo $YOLO_TRAINING_EPOCHS
```

**解决**:
确保环境变量格式正确: `YOLO_<SECTION>_<KEY>`

---

## 📚 参考

- **配置 Schema**: `yolov8/utils/config_schema.py`
- **默认配置**: `yolov8/config.yaml`
- **模板配置**: `config.template.yaml`

---

**更新日志**:
- 2026-01-24: 统一配置文件管理，添加 Pydantic 验证
- 2026-01-24: 添加环境变量支持
- 2026-01-24: 删除冗余配置文件
