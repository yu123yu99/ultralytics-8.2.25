# 最佳实践指南

**最后更新**: 2026-01-26  
**版本**: 8.2.25

---

## 🎯 代码编写最佳实践

### 1. 使用统一初始化

**推荐做法**:
```python
from yolov8.utils.common_init import init_common_modules

config, logger, path_helper = init_common_modules()
```

**不推荐**:
```python
# 不要重复初始化
from yolov8.utils.config import ConfigManager
from yolov8.utils.logger import get_logger
config = ConfigManager()
logger = get_logger()
```

### 2. 使用BaseDialog基类

**推荐做法**:
```python
from yolov8.gui.dialogs.base_dialog import BaseDialog

class MyDialog(BaseDialog):
    def __init__(self, parent=None):
        super().__init__(parent, title="我的对话框")
        # 直接使用 self.logger, self.config
```

**不推荐**:
```python
# 不要重复导入错误处理和日志
from yolov8.utils.enhanced_error_handler import handle_file_errors
from yolov8.utils.standardized_logger import get_logger
# ... 重复的导入逻辑
```

### 3. 使用性能优化工具

**推荐做法**:
```python
from yolov8.utils.performance_optimizer import (
    lru_cache_with_ttl,
    batch_process,
    join_strings
)

@lru_cache_with_ttl(maxsize=256, ttl=1800)
def expensive_function(x):
    return complex_calculation(x)

# 批量处理
results = batch_process(items, process_func, batch_size=32)

# 字符串拼接
result = join_strings(strings, separator='\n')
```

**不推荐**:
```python
# 不要使用低效的字符串拼接
result = ""
for s in strings:
    result += s  # 低效
```

### 4. 使用统一工具函数

**推荐做法**:
```python
from yolov8.utils.common_utils import (
    get_dir_size,
    CacheManager
)

size = get_dir_size('data/images')
cache = CacheManager()
cache.clear_cache()
```

**不推荐**:
```python
# 不要重复实现相同的功能
def get_dir_size(directory):
    # 重复实现
    pass
```

---

## 🚀 性能优化最佳实践

### 1. 避免嵌套循环

**问题代码**:
```python
for item in items:
    for sub_item in sub_items:
        process(item, sub_item)
```

**优化方案**:
```python
from yolov8.utils.performance_utils import ParallelProcessor

processor = ParallelProcessor(num_workers=4)
results = processor.process_batch(
    [(item, sub_item) for item in items for sub_item in sub_items],
    process_func=lambda x: process(x[0], x[1])
)
```

### 2. 批量处理文件I/O

**问题代码**:
```python
for file_path in file_paths:
    with open(file_path, 'r') as f:
        content = f.read()
        process(content)
```

**优化方案**:
```python
# 批量读取
contents = []
for file_path in file_paths:
    with open(file_path, 'r') as f:
        contents.append(f.read())

# 批量处理
results = [process(c) for c in contents]
```

### 3. 使用合适的数据结构

**问题代码**:
```python
if item in large_list:  # O(n)
    process(item)
```

**优化方案**:
```python
large_set = set(large_list)  # O(1)
if item in large_set:
    process(item)
```

### 4. 添加函数缓存

**问题代码**:
```python
def expensive_function(x):
    # 复杂计算，可能被重复调用
    return result
```

**优化方案**:
```python
from yolov8.utils.performance_optimizer import lru_cache_with_ttl

@lru_cache_with_ttl(maxsize=256, ttl=1800)
def expensive_function(x):
    return result
```

---

## 🧪 测试最佳实践

### 1. 使用命令模块测试

**推荐做法**:
```python
from yolov8.commands.train import TrainCommand
from unittest.mock import Mock, patch

def test_train_command():
    with patch('yolov8.commands.train.train_main') as mock_train:
        mock_train.return_value = {'success': True}
        
        cmd = TrainCommand(config=Mock(), logger=Mock())
        result = cmd.execute()
        
        assert result['success'] == True
```

### 2. 使用Mock后端测试VLM

**推荐做法**:
```python
from yolov8.vlm.vlm_manager import VLMManager

def test_vlm():
    vlm = VLMManager(backend='auto')  # 自动选择Mock
    result = vlm.analyze('test.jpg', '描述')
    assert isinstance(result, str)
```

---

## 📝 文档最佳实践

### 1. 添加文档字符串

**推荐做法**:
```python
def process_image(image_path: str, conf: float = 0.5) -> dict:
    """
    处理图像
    
    Args:
        image_path: 图像路径
        conf: 置信度阈值
        
    Returns:
        处理结果字典
    """
    pass
```

### 2. 使用类型提示

**推荐做法**:
```python
from typing import List, Dict, Optional

def process_batch(
    items: List[str],
    config: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    pass
```

---

## 🔧 配置最佳实践

### 1. 使用环境变量

**推荐做法**:
```bash
export YOLO_TRAINING_EPOCHS=100
export YOLO_MODEL_DEVICE=cuda:0
python main.py train
```

### 2. 使用配置文件

**推荐做法**:
```yaml
# config.yaml
training:
  epochs: 100
  batch: 32
model:
  device: cuda:0
```

---

## ⚠️ 常见错误和解决方案

### 1. 重复导入错误处理

**错误**:
```python
# 在每个文件中重复导入
from yolov8.utils.enhanced_error_handler import handle_file_errors
from yolov8.utils.standardized_logger import get_logger
```

**解决**:
```python
# 继承BaseDialog，自动获得错误处理
from yolov8.gui.dialogs.base_dialog import BaseDialog
```

### 2. 低效的字符串拼接

**错误**:
```python
result = ""
for item in items:
    result += str(item)
```

**解决**:
```python
from yolov8.utils.performance_optimizer import join_strings
result = join_strings([str(item) for item in items])
```

### 3. 未使用缓存

**错误**:
```python
def expensive_function(x):
    # 每次调用都重新计算
    return complex_calculation(x)
```

**解决**:
```python
from yolov8.utils.performance_optimizer import lru_cache_with_ttl

@lru_cache_with_ttl(maxsize=256, ttl=1800)
def expensive_function(x):
    return complex_calculation(x)
```

---

## 📚 相关资源

- [API参考](API_REFERENCE.md)
- [配置指南](CONFIG_GUIDE.md)
- [性能优化指南](PERFORMANCE_OPTIMIZATION_GUIDE.md)
- [使用示例](EXAMPLES.md)

---

**最后更新**: 2026-01-26
