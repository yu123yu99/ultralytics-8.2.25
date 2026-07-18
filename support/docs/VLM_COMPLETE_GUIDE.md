# VLM功能完整指南

**最后更新**: 2026-01-26  
**版本**: 8.2.25

---

## 📋 概述

VLM (Vision Language Model) 功能提供了多种视觉语言模型后端，支持图像分析和报告生成。

---

## 🎯 支持的后端

### 1. 本地模型后端

#### MiniCPM-V-2
- **类型**: 本地模型
- **状态**: ✅ 完整实现
- **使用**:
```python
from yolov8.vlm.vlm_manager import VLMManager

vlm = VLMManager(
    backend='minicpm',
    model_path='models/minicpm-v-2'
)

result = vlm.analyze('image.jpg', '描述这张图片')
```

#### LLaVA
- **类型**: 本地模型
- **状态**: ✅ 完整实现
- **依赖**: 需要安装LLaVA
- **使用**:
```python
from yolov8.vlm.vlm_manager import VLMManager

vlm = VLMManager(
    backend='llava',
    model_path='path/to/llava-model'
)

result = vlm.analyze('image.jpg', '描述这张图片')
```

**安装LLaVA**:
```bash
git clone https://github.com/haotian-liu/LLaVA.git
cd LLaVA
pip install -e .
```

### 2. API后端

#### Claude (Anthropic)
- **类型**: API服务
- **状态**: ✅ 完整实现
- **模型**: Claude 3 系列
- **使用**:
```python
import os
os.environ['ANTHROPIC_API_KEY'] = 'your-api-key'

from yolov8.vlm.vlm_manager import VLMManager

vlm = VLMManager(backend='claude')
result = vlm.analyze('image.jpg', '描述这张图片')
```

**安装依赖**:
```bash
pip install anthropic
```

#### Gemini (Google)
- **类型**: API服务
- **状态**: ✅ 完整实现
- **使用**:
```python
import os
os.environ['GOOGLE_API_KEY'] = 'your-api-key'

from yolov8.vlm.vlm_manager import VLMManager

vlm = VLMManager(backend='gemini')
result = vlm.analyze('image.jpg', '描述这张图片')
```

#### OpenAI GPT-4V
- **类型**: API服务
- **状态**: ✅ 完整实现
- **使用**:
```python
import os
os.environ['OPENAI_API_KEY'] = 'your-api-key'

from yolov8.vlm.vlm_manager import VLMManager

vlm = VLMManager(backend='openai')
result = vlm.analyze('image.jpg', '描述这张图片')
```

### 3. Mock后端

- **类型**: 测试后端
- **状态**: ✅ 完整实现
- **用途**: 测试和开发
- **使用**: 自动选择（当没有其他后端可用时）

---

## 🚀 快速开始

### 基本使用

```python
from yolov8.vlm.vlm_manager import VLMManager

# 自动选择后端
vlm = VLMManager(backend='auto')

# 分析单张图像
result = vlm.analyze('image.jpg', '请描述这张图片中的物体')

# 生成报告
report = vlm.generate_report(
    images=['img1.jpg', 'img2.jpg'],
    context={
        'detected_objects': ['person', 'car'],
        'location': 'street'
    }
)
```

### 高级使用

```python
from yolov8.vlm.vlm_manager import VLMManager
from yolov8.vlm.optimized_manager import OptimizedVLMManager
from yolov8.vlm.async_manager import AsyncVLMManager

# 使用优化管理器（支持缓存、批处理等）
optimized_vlm = OptimizedVLMManager(
    backend='claude',
    enable_cache=True,
    batch_size=4
)

# 使用异步管理器（支持并发处理）
async_vlm = AsyncVLMManager(
    backend='gemini',
    max_workers=4
)
```

---

## 📝 API参考

### VLMManager

#### 初始化
```python
VLMManager(
    backend: str = 'auto',
    model_path: Optional[str] = None,
    api_key: Optional[str] = None,
    logger: Optional[logging.Logger] = None
)
```

#### 方法

**analyze(image_path: str, prompt: str) -> str**
- 分析单张图像
- 返回分析结果文本

**generate_report(images: List[str], context: Dict[str, Any]) -> str**
- 生成多图像分析报告
- 返回完整报告文本

---

## 🧪 测试

运行VLM测试：
```bash
# 运行所有VLM测试
pytest tests/vlm/ -v

# 运行特定后端测试
pytest tests/vlm/test_vlm_backends.py::TestClaudeBackend -v
```

---

## ⚙️ 配置

### 环境变量

- `ANTHROPIC_API_KEY`: Claude API密钥
- `GOOGLE_API_KEY`: Gemini API密钥
- `OPENAI_API_KEY`: OpenAI API密钥

### 配置文件

在 `config.yaml` 中配置：
```yaml
vlm:
  default_backend: auto
  model_path: models/minicpm-v-2
  cache_enabled: true
  batch_size: 4
```

---

## 🔧 故障排除

### 问题1: LLaVA后端未安装
**解决方案**:
```bash
git clone https://github.com/haotian-liu/LLaVA.git
cd LLaVA
pip install -e .
```

### 问题2: API密钥未设置
**解决方案**: 设置环境变量或传入api_key参数

### 问题3: 模型加载失败
**解决方案**: 检查模型路径是否正确，磁盘空间是否充足

---

## 📚 更多资源

- [VLM API指南](VLM_API_GUIDE.md)
- [LLaVA集成指南](LLAVA_GUIDE.md)
- [性能优化指南](PERFORMANCE_OPTIMIZATION_GUIDE.md)

---

**最后更新**: 2026-01-26
