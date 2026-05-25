# 贡献指南

感谢您考虑为 YOLOv8 项目做出贡献！本指南将帮助您了解如何参与项目开发。

---

## 开始之前

### 环境要求

- Python 3.8+
- Git
- 推荐使用虚拟环境

### 设置开发环境

```bash
# 1. Fork并克隆仓库
git clone https://github.com/YOUR_USERNAME/ultralytics-8.2.25.git
cd ultralytics-8.2.25

# 2. 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows

# 3. 安装开发依赖
pip install -r requirements.txt
pip install -e .

# 4. 检查环境
python yolov8/utils/version_checker.py
```

---

## 贡献流程

### 1. 创建Issue

在开始编码前，先创建一个Issue描述您的计划：

- **Bug报告**：描述问题、复现步骤、期望行为
- **功能请求**：说明用例、预期效果
- **改进建议**：解释为什么需要改进

### 2. 创建分支

```bash
# 更新main分支
git checkout main
git pull upstream main

# 创建功能分支
git checkout -b feature/your-feature-name
# 或  
git checkout -b fix/bug-description
```

### 3. 编写代码

遵循项目的编码规范：

**代码风格**：
- 使用 `black` 格式化代码
- 遵循 PEP 8
- 行长度限制：120字符

```bash
# 格式化代码
black yolov8/
```

**命名约定**：
- 类名：`PascalCase`
- 函数/变量：`snake_case`
- 常量：`UPPER_CASE`
- 私有成员：`_leading_underscore`

**文档字符串**：
```python
def example_function(param1: str, param2: int) -> bool:
    """
    简短描述（一行）
    
    详细描述（可选）
    
    Args:
        param1: 参数1描述
        param2: 参数2描述
        
    Returns:
        返回值描述
        
    Raises:
        ValueError: 错误情况描述
    """
    pass
```

### 4. 添加测试

**单元测试**：
```python
# yolov8/tests/unit_tests/test_your_feature.py
import unittest

class TestYourFeature(unittest.TestCase):
    def test_basic_functionality(self):
        """测试基本功能"""
        result = your_function()
        self.assertEqual(result, expected_value)
```

**运行测试**：
```bash
# 运行所有测试
pytest

# 运行特定测试
pytest yolov8/tests/unit_tests/test_your_feature.py

# 检查覆盖率
pytest --cov=yolov8 --cov-report=html
```

### 5. 提交更改

**Commit消息格式**：
```
<type>(<scope>): <subject>

<body>

<footer>
```

**类型**：
- `feat`: 新功能
- `fix`: Bug修复
- `docs`: 文档更新
- `style`: 代码格式
- `refactor`: 重构
- `test`: 测试相关
- `chore`: 构建/工具更改

**示例**：
```bash
git commit -m "feat(dashboard): 添加GPU温度监控

- 集成pynvml获取GPU温度
- 在GUI中显示温度指标
- 添加温度告警阈值

Closes #123"
```

### 6. 推送并创建PR

```bash
# 推送到您的fork
git push origin feature/your-feature-name  

# 在GitHub上创建Pull Request
```

**PR描述模板**：
```markdown
## 变更类型
- [ ] Bug修复
- [ ] 新功能
- [ ] 重构
- [ ] 文档

## 描述
简要描述此PR的目的和实现方式

## 相关Issue
Closes #issue_number

## 测试
- [ ] 添加了单元测试
- [ ] 手动测试通过
- [ ] 代码覆盖率未降低

## 检查清单
- [ ] 代码符合项目规范
- [ ] 更新了相关文档
- [ ] 运行了测试套件
- [ ] 更新了CHANGELOG.md
```

---

## 代码审查

### 审查者职责

- 检查代码质量和风格
- 验证功能正确性
- 提供建设性反馈
- 确保测试充分

### 贡献者职责

- 及时响应反馈
- 解释设计决策
- 更新代码以解决问题
- 保持友好和专业

---

## 发布流程

### 版本发布（维护者）

```bash
# 1. 确保所有测试通过
pytest --cov=yolov8

# 2. 更新版本号
python scripts/bump_version.py [major|minor|patch]

# 3. 更新CHANGELOG.md

# 4. 创建Release
git push origin main
git push origin v<version>

# 5. 在GitHub创建Release
```

---

## 社区准则

### 行为准则

- 尊重所有贡献者
- 提供建设性批评
- 欢迎不同观点
- 专注于最佳技术方案

### 沟通渠道

- **Issues**: Bug报告、功能请求
- **Discussions**: 讨论、问答
- **Pull Requests**: 代码审查

---

## 故障排除

### 常见问题

#### 测试失败

```bash
# 清理缓存
rm -rf .pytest_cache __pycache__

# 重新运行
pytest -v
```

#### 导入错误

```bash
# 确保以可编辑模式安装
pip install -e .
```

#### 代码格式问题

```bash
# 自动格式化
black yolov8/
isort yolov8/
```

---

## 资源

- [项目架构](developer/architecture.md)
- [测试规范](developer/testing.md)
- [API文档](api/)

---

感谢您的贡献！🎉
