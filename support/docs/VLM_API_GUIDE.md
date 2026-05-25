# VLM API 后端使用指南

**创建时间**: 2026-01-24 19:44:00  
**支持的 API**: Claude, Gemini, OpenAI

---

## 🎯 支持的后端

### 1. Claude (Anthropic)

**模型**: Claude 3 系列
- claude-3-opus-20240229 (最强)
- claude-3-sonnet-20240229 (平衡)
- claude-3-haiku-20240307 (最快)

**使用方法**:
```python
from yolov8.vlm.vlm_manager import VLMManager

# 方式 1: 使用环境变量
import os
os.environ['ANTHROPIC_API_KEY'] = 'your-api-key'
vlm = VLMManager(backend='claude')

# 方式 2: 直接传入
vlm = VLMManager(
    backend='claude',
    model_path='your-api-key'  # API key
)

# 分析图像
result = vlm.analyze('image.jpg', '描述这张图片')
```

**获取 API Key**:
1. 访问: https://console.anthropic.com/
2. 注册账号
3. 创建 API Key

---

### 2. Gemini (Google)

**模型**: Gemini Pro Vision

**使用方法**:
```python
from yolov8.vlm.vlm_manager import VLMManager

# 方式 1: 使用环境变量
import os
os.environ['GOOGLE_API_KEY'] = 'your-api-key'
vlm = VLMManager(backend='gemini')

# 方式 2: 直接传入
vlm = VLMManager(
    backend='gemini',
    model_path='your-api-key'
)

# 分析图像
result = vlm.analyze('image.jpg', '描述这张图片')
```

**获取 API Key**:
1. 访问: https://makersuite.google.com/app/apikey
2. 创建 API Key

---

### 3. OpenAI (已支持)

**模型**: GPT-4 Vision

**使用方法**:
```python
import os
os.environ['OPENAI_API_KEY'] = 'your-api-key'
vlm = VLMManager(backend='openai')
```

---

## 🚀 自动后端选择

```python
# 自动选择可用的后端
vlm = VLMManager(backend='auto')

# 优先级:
# 1. 本地模型 (MiniCPM-V)
# 2. Claude (如果设置了 ANTHROPIC_API_KEY)
# 3. Gemini (如果设置了 GOOGLE_API_KEY)
# 4. OpenAI (如果设置了 OPENAI_API_KEY)
# 5. Mock (测试模式)
```

---

## 💰 API 成本对比

| API | 输入价格 | 输出价格 | 速度 | 质量 |
|-----|---------|---------|------|------|
| Claude Opus | $15/1M tokens | $75/1M tokens | 慢 | 最高 |
| Claude Sonnet | $3/1M tokens | $15/1M tokens | 中 | 高 |
| Gemini Pro | 免费 (有限额) | 免费 (有限额) | 快 | 中 |
| GPT-4 Vision | $10/1M tokens | $30/1M tokens | 中 | 高 |

---

## 📝 使用示例

### 示例 1: 比较不同 API

```python
from yolov8.vlm.vlm_manager import VLMManager

image = 'test.jpg'
prompt = '详细描述这张图片'

# 测试 Claude
claude = VLMManager(backend='claude')
claude_result = claude.analyze(image, prompt)
print(f"Claude: {claude_result}")

# 测试 Gemini
gemini = VLMManager(backend='gemini')
gemini_result = gemini.analyze(image, prompt)
print(f"Gemini: {gemini_result}")
```

### 示例 2: 使用优化后的管理器

```python
from yolov8.vlm.optimized_manager import OptimizedVLMManager

# 使用 Claude + 缓存
vlm = OptimizedVLMManager(
    backend='claude',
    use_cache=True,
    batch_size=4
)

# 批量处理
images = ['img1.jpg', 'img2.jpg', 'img3.jpg']
prompts = ['描述图片'] * 3
results = vlm.analyze_batch(images, prompts)
```

---

## ⚙️ 环境变量配置

### Windows PowerShell
```powershell
$env:ANTHROPIC_API_KEY = "your-claude-key"
$env:GOOGLE_API_KEY = "your-gemini-key"
$env:OPENAI_API_KEY = "your-openai-key"
```

### Linux/Mac
```bash
export ANTHROPIC_API_KEY="your-claude-key"
export GOOGLE_API_KEY="your-gemini-key"
export OPENAI_API_KEY="your-openai-key"
```

### .env 文件
```
ANTHROPIC_API_KEY=your-claude-key
GOOGLE_API_KEY=your-gemini-key
OPENAI_API_KEY=your-openai-key
```

---

## 🔒 安全建议

1. **不要硬编码 API Key**
2. **使用环境变量**
3. **不要提交到 Git**
4. **定期轮换密钥**
5. **监控使用量**

---

## 📊 性能建议

1. **使用缓存**: 避免重复调用
2. **批量处理**: 提高效率
3. **选择合适的模型**: 平衡成本和质量
4. **设置超时**: 避免长时间等待

---

**文档更新时间**: 2026-01-24 19:44:00
