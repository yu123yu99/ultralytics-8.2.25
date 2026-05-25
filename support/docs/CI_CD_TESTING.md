# CI/CD 测试指南

本文档说明如何测试 GitHub Actions CI/CD 配置。

---

## 📋 本地测试

### 1. 代码质量检查

```bash
# 安装工具
pip install black flake8 isort mypy bandit

# 运行 Black
black --check yolov8/ tests/

# 运行 Flake8
flake8 yolov8/ tests/ --max-line-length=120 --ignore=E203,W503

# 运行 isort
isort --check-only yolov8/ tests/

# 运行 mypy
mypy yolov8/ --ignore-missing-imports

# 运行 Bandit (安全扫描)
bandit -r yolov8/ -f json -o bandit-report.json
```

### 2. 运行测试

```bash
# 安装测试依赖
pip install pytest pytest-cov pytest-xdist

# 运行所有测试
pytest tests/ -v

# 运行测试并生成覆盖率报告
pytest tests/ --cov=yolov8 --cov-report=html --cov-report=term

# 并行运行测试
pytest tests/ -n auto
```

### 3. 构建检查

```bash
# 安装构建工具
pip install build twine

# 构建包
python -m build

# 检查包
twine check dist/*
```

---

## 🚀 GitHub Actions 测试

### 方法 1: 推送到 GitHub

```bash
# 1. 提交代码
git add .
git commit -m "Test CI/CD configuration"

# 2. 推送到 GitHub
git push origin main

# 3. 查看 GitHub Actions
# 访问: https://github.com/your-username/your-repo/actions
```

### 方法 2: 使用 Act 本地测试

```bash
# 安装 Act (https://github.com/nektos/act)
# Windows (使用 Chocolatey)
choco install act-cli

# Linux/Mac
brew install act

# 运行 CI 工作流
act -j test

# 运行代码质量检查
act -j lint

# 运行所有工作流
act
```

---

## ✅ 验证清单

### CI 工作流验证

- [ ] 测试在 Ubuntu 上运行
- [ ] 测试在 Windows 上运行
- [ ] Python 3.9 测试通过
- [ ] Python 3.10 测试通过
- [ ] Python 3.11 测试通过
- [ ] 代码覆盖率报告生成
- [ ] 覆盖率上传到 Codecov

### Lint 工作流验证

- [ ] Black 检查通过
- [ ] Flake8 检查通过
- [ ] isort 检查通过
- [ ] mypy 检查通过

### Security 工作流验证

- [ ] Bandit 安全扫描完成
- [ ] 安全报告生成

### Build 工作流验证

- [ ] 包构建成功
- [ ] Twine 检查通过
- [ ] 构建产物上传

---

## 🔧 常见问题

### 问题 1: Black 检查失败

```bash
# 自动格式化代码
black yolov8/ tests/
```

### 问题 2: Flake8 检查失败

```bash
# 查看详细错误
flake8 yolov8/ tests/ --max-line-length=120 --show-source

# 修复常见问题
# - E501: 行太长 (使用 --max-line-length=120)
# - E203: 冒号前有空格 (添加到 --ignore)
# - W503: 二元运算符前换行 (添加到 --ignore)
```

### 问题 3: 测试失败

```bash
# 查看详细错误
pytest tests/ -v --tb=long

# 运行特定测试
pytest tests/test_specific.py -v

# 调试模式
pytest tests/ -v --pdb
```

### 问题 4: 覆盖率太低

```bash
# 查看未覆盖的代码
pytest tests/ --cov=yolov8 --cov-report=term-missing

# 生成 HTML 报告
pytest tests/ --cov=yolov8 --cov-report=html
# 打开 htmlcov/index.html 查看详细报告
```

---

## 📊 CI/CD 状态徽章

添加到 README.md:

```markdown
![CI](https://github.com/your-username/your-repo/workflows/CI/badge.svg)
![codecov](https://codecov.io/gh/your-username/your-repo/branch/main/graph/badge.svg)
```

---

## 🎯 最佳实践

### 1. 提交前检查

```bash
# 创建 pre-commit hook
# .git/hooks/pre-commit

#!/bin/bash
black --check yolov8/ tests/ || exit 1
flake8 yolov8/ tests/ --max-line-length=120 || exit 1
pytest tests/ || exit 1
```

### 2. 持续改进

- 定期查看 CI 运行时间
- 优化慢速测试
- 增加测试覆盖率
- 修复安全问题

### 3. 文档更新

- 更新 CHANGELOG.md
- 更新版本号
- 更新文档

---

## 📝 发布流程

### 1. 准备发布

```bash
# 更新版本号
# 编辑 setup.py 或 pyproject.toml

# 更新 CHANGELOG
# 编辑 CHANGELOG.md

# 提交更改
git add .
git commit -m "Prepare release v8.2.26"
git push
```

### 2. 创建标签

```bash
# 创建标签
git tag v8.2.26

# 推送标签
git push origin v8.2.26
```

### 3. 自动发布

- GitHub Actions 会自动:
  - 创建 GitHub Release
  - 生成变更日志
  - 发布到 PyPI (如果配置了 PYPI_API_TOKEN)

### 4. 验证发布

```bash
# 从 PyPI 安装
pip install ultralytics-enhanced==8.2.26

# 验证版本
python -c "import ultralytics_enhanced; print(ultralytics_enhanced.__version__)"
```

---

**更新时间**: 2026-01-24  
**状态**: ✅ 就绪
