# YOLOv8 使用示例

本文档提供了 YOLOv8 增强版的详细使用示例。

---

## 📚 目录

1. [基础使用](#基础使用)
2. [训练示例](#训练示例)
3. [推理示例](#推理示例)
4. [部署示例](#部署示例)
5. [高级功能](#高级功能)
6. [编程接口](#编程接口)

---

## 基础使用

### 1. 查看帮助

```bash
# 查看主帮助
python main.py --help

# 查看训练命令帮助
python main.py train --help

# 查看预测命令帮助
python main.py predict --help
```

### 2. 启动 GUI

```bash
# 启动 YOLOSHOW GUI
python main.py --gui

# 或者
python main.py --yoloshow
```

---

## 训练示例

### 示例 1: 基础训练

```bash
# 使用默认配置训练
python main.py train

# 指定数据集配置
python main.py train --data-config config/coco.yaml
```

### 示例 2: 自定义训练参数

```bash
# 使用环境变量配置
export YOLO_TRAINING_EPOCHS=100
export YOLO_TRAINING_BATCH=32
export YOLO_MODEL_DEVICE=cuda:0

python main.py train --data-config config/coco.yaml
```

### 示例 3: 知识蒸馏训练

```bash
# 使用教师模型进行知识蒸馏
python main.py train \
    --data-config config/coco.yaml \
    --teacher-model yolov8l.pt
```

### 示例 4: 遗传算法优化

```bash
# 启用遗传算法优化超参数
python main.py train \
    --data-config config/coco.yaml \
    --evolve
```

### 示例 5: 编程方式训练

```python
from yolov8.commands import TrainCommand
from yolov8.utils.config_schema import load_config_with_validation
from yolov8.utils.standardized_logger import get_logger

# 加载配置
config = load_config_with_validation()
logger = get_logger(__name__)

# 创建训练命令
train_cmd = TrainCommand(config=config, logger=logger)

# 执行训练
result = train_cmd.run(
    data_config='config/coco.yaml',
    teacher_model=None,
    evolve=False
)

print(f"训练完成: {result}")
```

---

## 推理示例

### 示例 1: 基础预测

```bash
# 预测单张图像
python main.py predict --source image.jpg

# 预测目录中的所有图像
python main.py predict --source data/images

# 指定模型和置信度
python main.py predict \
    --source data/images \
    --model yolov8n.pt \
    --conf 0.5 \
    --iou 0.45
```

### 示例 2: 导出结果

```bash
# 导出为JSON格式
python main.py predict \
    --source data/images \
    --export-format json

# 导出为CSV格式
python main.py predict \
    --source data/images \
    --export-format csv
```

### 示例 3: 编程方式预测

```python
from yolov8.commands.predict import PredictCommand
from yolov8.utils.common_init import init_common_modules

config, logger, path_helper = init_common_modules()

# 创建预测命令
predict_cmd = PredictCommand(config=config, logger=logger)

# 执行预测
result = predict_cmd.run(
    source='data/images',
    model='yolov8n.pt',
    conf=0.5
)

print(f"预测完成: {result}")
```

---

## 视频检测示例

### 示例 1: 视频文件检测

```bash
# 检测视频文件
python main.py video --source video.mp4

# 不保存结果
python main.py video --source video.mp4 --no-save

# 不显示结果
python main.py video --source video.mp4 --no-show
```

### 示例 2: 摄像头检测

```bash
# 使用默认摄像头
python main.py webcam

# 指定摄像头设备ID
python main.py webcam --device-id 1

# 启用截图功能
python main.py webcam --save-screenshot
```

---

## VLM使用示例

### 示例 1: 基础VLM分析

```python
from yolov8.vlm.vlm_manager import VLMManager

# 自动选择后端
vlm = VLMManager(backend='auto')

# 分析图像
result = vlm.analyze('image.jpg', '请描述这张图片中的物体')
print(result)
```

### 示例 2: 使用特定后端

```python
# 使用Claude API
import os
os.environ['ANTHROPIC_API_KEY'] = 'your-key'

vlm = VLMManager(backend='claude')
result = vlm.analyze('image.jpg', '描述图片')
```

### 示例 3: 生成分析报告

```python
vlm = VLMManager(backend='auto')

report = vlm.generate_report(
    images=['img1.jpg', 'img2.jpg', 'img3.jpg'],
    context={
        'detected_objects': ['person', 'car', 'bicycle'],
        'location': 'street',
        'time': 'daytime'
    }
)

print(report)
```

---

## 性能优化示例

### 示例 1: 使用缓存

```python
from yolov8.utils.performance_optimizer import lru_cache_with_ttl

@lru_cache_with_ttl(maxsize=256, ttl=1800)  # 缓存30分钟
def load_model(model_path):
    from ultralytics import YOLO
    return YOLO(model_path)

# 第一次调用会加载模型
model1 = load_model('yolov8n.pt')

# 第二次调用会使用缓存
model2 = load_model('yolov8n.pt')  # 快速返回
```

### 示例 2: 批量处理

```python
from yolov8.utils.performance_optimizer import batch_process

def process_image(image_path):
    # 处理单张图像
    return result

# 批量处理
image_paths = ['img1.jpg', 'img2.jpg', ...]
results = batch_process(
    image_paths,
    process_func=process_image,
    batch_size=32,
    clear_cache_every=10
)
```

### 示例 3: 性能监控

```python
from yolov8.utils.performance_optimizer import performance_monitor

@performance_monitor(threshold_ms=500)
def slow_operation():
    # 如果执行时间超过500ms，会记录警告
    time.sleep(0.6)
    return result
```

---

## 部署示例

### 示例 1: 自动部署

```bash
# 自动检测设备并部署
python main.py deploy --auto-detect

# 指定设备类型
python main.py deploy --device gpu

# 运行性能基准测试
python main.py deploy --device gpu --benchmark
```

### 示例 2: 编程方式部署

```python
from yolov8.commands.deploy import DeployCommand
from yolov8.utils.common_init import init_common_modules

config, logger, path_helper = init_common_modules()

# 创建部署命令
deploy_cmd = DeployCommand(config=config, logger=logger)

# 执行部署
result = deploy_cmd.run(
    auto_detect=True,
    device='gpu',
    benchmark=True
)

print(f"部署完成: {result}")
```

---

## 推理示例

### 示例 1: 单张图片预测

```bash
# 预测单张图片
python main.py predict --source data/images/test.jpg

# 指定模型和置信度
export YOLO_PREDICTION_CONF=0.5
python main.py predict --source data/images/test.jpg
```

### 示例 2: 批量图片预测

```bash
# 预测整个目录
python main.py predict --source data/images/

# 指定导出格式
python main.py predict \
    --source data/images/ \
    --export-format json
```

### 示例 3: 视频检测

```bash
# 检测视频文件
python main.py video --source video.mp4

# 不保存结果
python main.py video \
    --source video.mp4 \
    --no-save

# 不显示结果
python main.py video \
    --source video.mp4 \
    --no-show
```

### 示例 4: 摄像头检测

```bash
# 使用默认摄像头
python main.py webcam

# 指定摄像头 ID
python main.py webcam --device-id 1

# 启用截图功能
python main.py webcam --save-screenshot
```

### 示例 5: 编程方式预测

```python
from yolov8.commands import PredictCommand
from yolov8.utils.config_schema import load_config_with_validation
from yolov8.utils.standardized_logger import get_logger

# 加载配置
config = load_config_with_validation()
logger = get_logger(__name__)

# 创建预测命令
predict_cmd = PredictCommand(config=config, logger=logger)

# 执行预测
result = predict_cmd.run(
    source='data/images/test.jpg',
    conf=0.5,
    iou=0.7
)

print(f"预测完成: {result}")
```

---

## 部署示例

### 示例 1: 自动部署

```bash
# 自动检测设备并部署
python main.py deploy --auto-detect

# 运行性能基准测试
python main.py deploy --auto-detect --benchmark
```

### 示例 2: 指定设备部署

```bash
# 部署到 CPU
python main.py deploy --device cpu

# 部署到 GPU
python main.py deploy --device gpu

# 部署到边缘设备
python main.py deploy --device edge
```

### 示例 3: 跳过验证

```bash
# 快速部署（跳过验证）
python main.py deploy --auto-detect --no-validate
```

---

## 高级功能

### 示例 1: 使用配置文件

创建自定义配置文件 `my_config.yaml`:

```yaml
# 训练配置
training:
  epochs: 100
  batch: 32
  lr0: 0.01

# 模型配置
model:
  device: cuda:0
  imgsz: 640

# 预测配置
prediction:
  conf: 0.5
  iou: 0.7
```

使用配置文件：

```bash
# 复制到 yolov8/config.yaml
cp my_config.yaml yolov8/config.yaml

# 运行训练
python main.py train
```

### 示例 2: 环境变量配置

```bash
# Windows PowerShell
$env:YOLO_TRAINING_EPOCHS = "100"
$env:YOLO_TRAINING_BATCH = "32"
$env:YOLO_MODEL_DEVICE = "cuda:0"
$env:YOLO_PREDICTION_CONF = "0.5"

python main.py train

# Linux/Mac
export YOLO_TRAINING_EPOCHS=100
export YOLO_TRAINING_BATCH=32
export YOLO_MODEL_DEVICE=cuda:0
export YOLO_PREDICTION_CONF=0.5

python main.py train
```

### 示例 3: 数据处理

```python
from yolov8.data.quality_checker import DatasetQualityChecker

# 创建质量检查器
checker = DatasetQualityChecker(
    images_dir='data/images',
    labels_dir='data/labels',
    classes_file='data/classes.txt'
)

# 执行质量检查
result = checker.check_dataset_quality(
    check_annotations=True,
    check_images=True,
    check_distribution=True,
    check_anomalies=True,
    auto_fix=True
)

print(f"数据集质量评分: {result['overall_score']}/100")
print(f"发现问题: {len(result['errors'])} 个")
```

---

## 编程接口

### 示例 1: 自定义命令

```python
from yolov8.commands.base import BaseCommand

class CustomCommand(BaseCommand):
    """自定义命令"""
    
    @classmethod
    def add_arguments(cls, parser):
        parser.add_argument('--custom-option', type=str, help='自定义选项')
    
    def execute(self, custom_option=None, **kwargs):
        """执行自定义逻辑"""
        self.logger.info(f"执行自定义命令: {custom_option}")
        
        # 自定义逻辑
        result = {'success': True, 'option': custom_option}
        
        return result

# 使用自定义命令
from yolov8.utils.config_schema import load_config_with_validation
from yolov8.utils.standardized_logger import get_logger

config = load_config_with_validation()
logger = get_logger(__name__)

cmd = CustomCommand(config=config, logger=logger)
result = cmd.run(custom_option='test')
```

### 示例 2: 配置管理

```python
from yolov8.utils.config_schema import YOLOConfig, load_config_with_validation

# 方式 1: 创建默认配置
config = YOLOConfig()

# 方式 2: 从文件加载
config = load_config_with_validation('yolov8/config.yaml')

# 访问配置
epochs = config.get('training.epochs')
device = config.get('model.device')

# 修改配置
config.set('training.epochs', 200)
config.set('model.device', 'cuda:0')

# 验证配置
errors = config.validate()
if errors:
    print(f"配置错误: {errors}")
```

### 示例 3: 日志管理

```python
from yolov8.utils.standardized_logger import get_logger

# 获取 logger
logger = get_logger(__name__)

# 使用 logger
logger.info("信息日志")
logger.warning("警告日志")
logger.error("错误日志")
logger.debug("调试日志")
```

---

## 性能优化技巧

### 1. 使用混合精度训练

```bash
# 在配置文件中启用 AMP
# yolov8/config.yaml
training:
  amp: true

python main.py train
```

### 2. 调整批次大小

```bash
# 根据 GPU 内存调整批次大小
export YOLO_TRAINING_BATCH=64  # 大 GPU
# 或
export YOLO_TRAINING_BATCH=16  # 小 GPU

python main.py train
```

### 3. 使用多 GPU

```bash
# 指定 GPU
export YOLO_MODEL_DEVICE=cuda:0

# 或使用多 GPU（需要修改训练脚本）
export CUDA_VISIBLE_DEVICES=0,1,2,3
```

---

## 故障排除

### 问题 1: CUDA 内存不足

```bash
# 减小批次大小
export YOLO_TRAINING_BATCH=8

# 减小图像尺寸
export YOLO_MODEL_IMGSZ=320
```

### 问题 2: 配置验证失败

```python
# 检查配置
from yolov8.utils.config_schema import load_config_with_validation

try:
    config = load_config_with_validation()
    print("✓ 配置验证通过")
except ValueError as e:
    print(f"✗ 配置验证失败: {e}")
```

### 问题 3: 模型文件未找到

```bash
# 检查模型路径
ls yolov8n.pt

# 或下载模型
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
```

---

## 更多资源

- [配置管理指南](docs/CONFIG_GUIDE.md)
- [README](README.md)
- [功能状态](FEATURE_STATUS.md)
- [TODO 清单](TODO.md)

---

**更新时间**: 2026-01-24  
**版本**: v8.2.25
