# LLaVA 后端安装和使用指南

**创建时间**: 2026-01-24 19:51:00

---

## 📦 安装 LLaVA

### 方法 1: 从源码安装（推荐）

```bash
# 克隆 LLaVA 仓库
git clone https://github.com/haotian-liu/LLaVA.git
cd LLaVA

# 安装依赖
pip install -e .

# 或者安装特定版本
pip install -e ".[train]"  # 包含训练依赖
```

### 方法 2: 使用 pip

```bash
pip install git+https://github.com/haotian-liu/LLaVA.git
```

### 依赖检查

```python
# 验证安装
python -c "from llava.model.builder import load_pretrained_model; print('LLaVA 安装成功')"
```

---

## 🎯 支持的模型

### LLaVA 1.5 系列

1. **llava-v1.5-7b** (推荐)
   - 大小: ~13GB
   - 性能: 优秀
   - 速度: 快

2. **llava-v1.5-13b**
   - 大小: ~26GB
   - 性能: 更好
   - 速度: 中等

### LLaVA 1.6 系列

3. **llava-v1.6-mistral-7b**
   - 基于 Mistral
   - 性能提升

4. **llava-v1.6-vicuna-13b**
   - 基于 Vicuna
   - 最强性能

---

## 🚀 使用方法

### 基本使用

```python
from yolov8.vlm.vlm_manager import VLMManager

# 使用 LLaVA 后端
vlm = VLMManager(
    backend='llava',
    model_path='liuhaotian/llava-v1.5-7b'
)

# 分析图像
result = vlm.analyze('image.jpg', '描述这张图片')
print(result)
```

### 使用量化

```python
from yolov8.vlm.llava_backend import LLaVABackend

# 4-bit 量化（节省内存）
llava = LLaVABackend(
    model_name='liuhaotian/llava-v1.5-7b',
    load_4bit=True
)

# 8-bit 量化
llava = LLaVABackend(
    model_name='liuhaotian/llava-v1.5-7b',
    load_8bit=True
)
```

### 使用本地模型

```python
# 如果已下载模型到本地
llava = LLaVABackend(
    model_path='/path/to/local/llava-model'
)
```

---

## 📊 性能对比

| 模型 | 大小 | 内存 | 速度 | 质量 |
|------|------|------|------|------|
| LLaVA-1.5-7B | 13GB | 14GB | 快 | 优秀 |
| LLaVA-1.5-13B | 26GB | 28GB | 中 | 更好 |
| LLaVA-1.6-7B | 13GB | 14GB | 快 | 优秀+ |
| MiniCPM-V | 6.4GB | 8GB | 中 | 优秀 |
| Claude API | - | - | 中 | 最好 |

---

## 🔧 故障排除

### 问题 1: ImportError

```
ImportError: No module named 'llava'
```

**解决**:
```bash
pip install git+https://github.com/haotian-liu/LLaVA.git
```

### 问题 2: CUDA 内存不足

```
RuntimeError: CUDA out of memory
```

**解决**:
```python
# 使用量化
llava = LLaVABackend(load_4bit=True)

# 或使用 CPU
llava = LLaVABackend(device='cpu')
```

### 问题 3: 模型下载慢

**解决**:
```bash
# 使用镜像
export HF_ENDPOINT=https://hf-mirror.com

# 或手动下载后使用本地路径
llava = LLaVABackend(model_path='/local/path')
```

---

## 💡 最佳实践

### 1. 选择合适的模型

- **内存有限**: 使用 7B 模型 + 4-bit 量化
- **追求质量**: 使用 13B 模型
- **平衡选择**: 使用 7B 模型

### 2. 优化性能

```python
from yolov8.vlm.optimized_manager import OptimizedVLMManager

vlm = OptimizedVLMManager(
    backend='llava',
    model_path='liuhaotian/llava-v1.5-7b',
    use_cache=True,  # 启用缓存
    use_quantization=True,  # 使用量化
    quantization_bits=4
)
```

### 3. 批量处理

```python
images = ['img1.jpg', 'img2.jpg', 'img3.jpg']
prompts = ['描述图片'] * 3

results = vlm.analyze_batch(images, prompts)
```

---

## 📝 示例代码

### 示例 1: 详细描述

```python
result = vlm.analyze(
    'image.jpg',
    '请详细描述这张图片中的所有内容，包括人物、物体、场景和氛围'
)
```

### 示例 2: 特定任务

```python
result = vlm.analyze(
    'traffic.jpg',
    '这张交通场景图片中有哪些潜在的安全隐患？'
)
```

### 示例 3: 多轮对话

```python
# 第一轮
result1 = vlm.analyze('image.jpg', '这张图片中有什么？')

# 第二轮（基于第一轮的结果）
result2 = vlm.analyze('image.jpg', f'基于"{result1}"，请分析图片的情感色彩')
```

---

## 🔗 相关资源

- **LLaVA GitHub**: https://github.com/haotian-liu/LLaVA
- **LLaVA 论文**: https://arxiv.org/abs/2304.08485
- **模型下载**: https://huggingface.co/liuhaotian

---

**文档更新时间**: 2026-01-24 19:51:00
