# API参考文档

**最后更新**: 2026-01-26  
**版本**: 8.2.25

---

## 📚 模块索引

### 命令模块 (yolov8.commands)

#### BaseCommand
所有命令的基类

```python
from yolov8.commands.base import BaseCommand

class MyCommand(BaseCommand):
    @classmethod
    def add_arguments(cls, parser):
        parser.add_argument('--my-arg', type=str)
    
    def execute(self, my_arg=None, **kwargs):
        return {'result': my_arg}
```

#### TrainCommand
训练命令

```python
from yolov8.commands.train import TrainCommand

cmd = TrainCommand(config=config, logger=logger)
result = cmd.execute(
    data_config='config/coco.yaml',
    teacher_model='teacher.pt',
    evolve=True
)
```

#### PredictCommand
预测命令

```python
from yolov8.commands.predict import PredictCommand

cmd = PredictCommand(config=config, logger=logger)
result = cmd.execute(
    source='image.jpg',
    model='yolov8n.pt',
    conf=0.5,
    iou=0.45
)
```

#### VideoCommand
视频检测命令

```python
from yolov8.commands.video import VideoCommand

cmd = VideoCommand(config=config, logger=logger)
result = cmd.execute(
    source='video.mp4',
    no_save=False,
    no_show=False
)
```

#### WebcamCommand
摄像头检测命令

```python
from yolov8.commands.webcam import WebcamCommand

cmd = WebcamCommand(config=config, logger=logger)
result = cmd.execute(
    device_id=0,
    save_screenshot=True
)
```

#### DeployCommand
部署命令

```python
from yolov8.commands.deploy import DeployCommand

cmd = DeployCommand(config=config, logger=logger)
result = cmd.execute(
    auto_detect=True,
    device='gpu',
    benchmark=True
)
```

---

### VLM模块 (yolov8.vlm)

#### VLMManager
VLM管理器

```python
from yolov8.vlm.vlm_manager import VLMManager

# 自动选择后端
vlm = VLMManager(backend='auto')

# 分析图像
result = vlm.analyze('image.jpg', '描述图片')

# 生成报告
report = vlm.generate_report(
    images=['img1.jpg', 'img2.jpg'],
    context={'objects': ['person', 'car']}
)
```

#### OptimizedVLMManager
优化的VLM管理器（支持缓存、批处理）

```python
from yolov8.vlm.optimized_manager import OptimizedVLMManager

vlm = OptimizedVLMManager(
    backend='claude',
    enable_cache=True,
    batch_size=4
)
```

#### AsyncVLMManager
异步VLM管理器（支持并发处理）

```python
from yolov8.vlm.async_manager import AsyncVLMManager

vlm = AsyncVLMManager(
    backend='gemini',
    max_workers=4
)
```

---

### 工具模块 (yolov8.utils)

#### 性能优化工具

```python
from yolov8.utils.performance_optimizer import (
    lru_cache_with_ttl,
    performance_monitor,
    batch_process,
    join_strings
)

# 缓存装饰器
@lru_cache_with_ttl(maxsize=256, ttl=1800)
def expensive_function(x):
    return complex_calculation(x)

# 性能监控
@performance_monitor(threshold_ms=500)
def process_data(data):
    return result

# 批量处理
results = batch_process(items, process_func, batch_size=32)

# 字符串拼接
result = join_strings(strings, separator='\n')
```

#### 通用工具

```python
from yolov8.utils.common_utils import (
    get_dir_size,
    format_size,
    archive_assets,
    CacheManager,
    safe_get_config
)

# 目录大小
size = get_dir_size('data/images')
formatted = format_size(size)

# 资产归档
archive_assets('source_dir', 'archive.zip')

# 缓存管理
cache = CacheManager()
cache.set('key', 'value')
value = cache.get('key')
cache.clear_cache()
```

#### 性能工具

```python
from yolov8.utils.performance_utils import (
    ParallelProcessor,
    MemoryManager,
    BatchProcessor
)

# 并行处理
processor = ParallelProcessor(num_workers=4)
results = processor.process_images(image_paths, process_func)

# 内存管理
memory = MemoryManager()
memory.log_memory_usage()
memory.optimize_memory()

# 批处理
batch_processor = BatchProcessor(batch_size=32)
results = batch_processor.process_in_batches(items, process_func)
```

---

### GUI模块 (yolov8.gui)

#### MainWindow
主窗口

```python
from yolov8.gui.main_window import MainWindow
from yolov8.utils.common_init import init_common_modules

config, logger, path_helper = init_common_modules()
window = MainWindow(config=config, logger=logger, path_helper=path_helper)
window.show()
```

#### MenuManager
菜单管理器

```python
from yolov8.gui.managers.menu_manager import MenuManager

menu_manager = MenuManager(main_window)
menu_manager.show_train_dialog()
menu_manager.show_predict_dialog()
```

#### BaseDialog
对话框基类

```python
from yolov8.gui.dialogs.base_dialog import BaseDialog

class MyDialog(BaseDialog):
    def __init__(self, parent=None):
        super().__init__(parent, title="我的对话框")
        # 使用 self.logger, self.config 等
```

---

## 🔗 相关文档

- [配置指南](CONFIG_GUIDE.md)
- [VLM完整指南](VLM_COMPLETE_GUIDE.md)
- [性能优化指南](PERFORMANCE_OPTIMIZATION_GUIDE.md)
- [使用示例](EXAMPLES.md)

---

**最后更新**: 2026-01-26
