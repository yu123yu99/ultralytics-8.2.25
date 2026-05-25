# GitHub Actions、Codecov 和 PyPI 配置指南

本指南详细说明如何配置 GitHub Actions、Codecov 和 PyPI。

---

## 📋 前置要求

- GitHub 账号
- PyPI 账号 (https://pypi.org)
- Codecov 账号 (https://codecov.io)

---

## 🚀 步骤 1: 推送代码到 GitHub

### 1.1 创建 GitHub 仓库

```bash
# 在 GitHub 网站上创建新仓库
# 仓库名: ultralytics-8.2.25
# 描述: Enhanced YOLOv8 with advanced features
```

### 1.2 推送代码

```bash
# 初始化 Git（如果还没有）
cd d:\YOLOv8\ultralytics-8.2.25
git init

# 添加远程仓库
git remote add origin https://github.com/your-username/ultralytics-8.2.25.git

# 添加所有文件
git add .

# 提交
git commit -m "Initial commit: Complete code audit and optimization"

# 推送到 GitHub
git push -u origin main
```

---

## 🔧 步骤 2: 配置 GitHub Secrets

### 2.1 访问仓库设置

1. 打开 GitHub 仓库
2. 点击 `Settings`
3. 左侧菜单选择 `Secrets and variables` → `Actions`

### 2.2 添加 PyPI 令牌

**获取 PyPI API Token**:

1. 登录 PyPI: https://pypi.org
2. 点击账户设置
3. 选择 `API tokens`
4. 点击 `Add API token`
5. 名称: `ultralytics-8.2.25-ci`
6. 范围: `Entire account` 或选择特定项目
7. 复制生成的令牌（格式: `pypi-...`）

**添加到 GitHub Secrets**:

1. 在 GitHub Secrets 页面点击 `New repository secret`
2. Name: `PYPI_API_TOKEN`
3. Value: 粘贴 PyPI 令牌
4. 点击 `Add secret`

### 2.3 添加 Codecov 令牌（可选）

**获取 Codecov Token**:

1. 访问 Codecov: https://codecov.io
2. 使用 GitHub 账号登录
3. 添加仓库: `ultralytics-8.2.25`
4. 复制 Upload Token

**添加到 GitHub Secrets**:

1. Name: `CODECOV_TOKEN`
2. Value: 粘贴 Codecov 令牌
3. 点击 `Add secret`

---

## ✅ 步骤 3: 验证 GitHub Actions

### 3.1 检查工作流文件

确保以下文件存在：
- `.github/workflows/ci.yml`
- `.github/workflows/release.yml`

### 3.2 触发 CI 运行

```bash
# 推送代码触发 CI
git add .
git commit -m "Trigger CI"
git push
```

### 3.3 查看运行状态

1. 访问 GitHub 仓库
2. 点击 `Actions` 标签
3. 查看工作流运行状态

**预期结果**:
- ✅ CI 工作流开始运行
- ✅ 测试在多个系统上运行
- ✅ 代码质量检查通过
- ✅ 覆盖率报告上传

### 3.4 查看详细日志

点击具体的工作流运行 → 点击任务 → 查看日志

---

## 📊 步骤 4: 配置 Codecov

### 4.1 创建 codecov.yml

在项目根目录创建 `codecov.yml`:

```yaml
# codecov.yml
coverage:
  status:
    project:
      default:
        target: 60%
        threshold: 5%
    patch:
      default:
        target: 60%

comment:
  layout: "header, diff, files"
  behavior: default

ignore:
  - "tests/"
  - "setup.py"
  - "**/__init__.py"
```

### 4.2 提交配置

```bash
git add codecov.yml
git commit -m "Add Codecov configuration"
git push
```

### 4.3 查看覆盖率报告

1. 访问 Codecov 仪表板
2. 选择仓库
3. 查看覆盖率报告

### 4.4 添加徽章到 README

在 `README.md` 中添加：

```markdown
[![CI](https://github.com/your-username/ultralytics-8.2.25/workflows/CI/badge.svg)](https://github.com/your-username/ultralytics-8.2.25/actions)
[![codecov](https://codecov.io/gh/your-username/ultralytics-8.2.25/branch/main/graph/badge.svg)](https://codecov.io/gh/your-username/ultralytics-8.2.25)
[![PyPI](https://img.shields.io/pypi/v/ultralytics-enhanced.svg)](https://pypi.org/project/ultralytics-enhanced/)
```

---

## 🎯 步骤 5: 测试自动发布

### 5.1 创建测试标签

```bash
# 创建版本标签
git tag v8.2.26-test
git push origin v8.2.26-test
```

### 5.2 查看发布工作流

1. 访问 GitHub Actions
2. 查看 Release 工作流
3. 确认构建成功

### 5.3 检查 GitHub Release

1. 访问仓库的 Releases 页面
2. 确认自动创建的 Release
3. 检查附件文件

### 5.4 验证 PyPI 发布（可选）

如果配置了 PyPI 令牌：
1. 访问 PyPI 项目页面
2. 确认新版本已发布

---

## 🔍 故障排除

### 问题 1: CI 运行失败

**检查清单**:
- [ ] 依赖是否正确安装
- [ ] 测试是否通过
- [ ] Python 版本是否兼容

**解决方案**:
```bash
# 本地运行测试
pytest tests/ -v

# 检查依赖
pip install -r yolov8/requirements.txt
```

### 问题 2: Codecov 上传失败

**检查清单**:
- [ ] CODECOV_TOKEN 是否正确
- [ ] coverage.xml 是否生成
- [ ] 网络连接是否正常

**解决方案**:
```bash
# 本地生成覆盖率报告
pytest tests/ --cov=yolov8 --cov-report=xml

# 手动上传
bash <(curl -s https://codecov.io/bash)
```

### 问题 3: PyPI 发布失败

**检查清单**:
- [ ] PYPI_API_TOKEN 是否正确
- [ ] 版本号是否唯一
- [ ] setup.py 是否正确

**解决方案**:
```bash
# 本地测试构建
python -m build

# 检查包
twine check dist/*

# 手动上传到 TestPyPI
twine upload --repository testpypi dist/*
```

---

## 📝 配置检查清单

### GitHub Actions

- [ ] `.github/workflows/ci.yml` 存在
- [ ] `.github/workflows/release.yml` 存在
- [ ] 代码已推送到 GitHub
- [ ] CI 工作流运行成功

### GitHub Secrets

- [ ] `PYPI_API_TOKEN` 已配置
- [ ] `CODECOV_TOKEN` 已配置（可选）
- [ ] Secrets 值正确无误

### Codecov

- [ ] Codecov 账号已创建
- [ ] 仓库已添加到 Codecov
- [ ] `codecov.yml` 已配置
- [ ] 覆盖率报告上传成功

### PyPI

- [ ] PyPI 账号已创建
- [ ] API Token 已生成
- [ ] setup.py 已配置
- [ ] 包名可用

---

## 🎯 验证步骤

### 1. 验证 CI

```bash
# 推送代码
git push

# 等待 CI 运行
# 访问 GitHub Actions 查看状态
```

### 2. 验证 Codecov

```bash
# 访问 Codecov 仪表板
# 检查覆盖率报告
# 确认覆盖率 > 60%
```

### 3. 验证发布

```bash
# 创建标签
git tag v8.2.26
git push origin v8.2.26

# 检查 GitHub Release
# 检查 PyPI 发布（如果配置）
```

---

## 📚 参考资源

### GitHub Actions
- [官方文档](https://docs.github.com/en/actions)
- [工作流语法](https://docs.github.com/en/actions/reference/workflow-syntax-for-github-actions)

### Codecov
- [官方文档](https://docs.codecov.io)
- [配置参考](https://docs.codecov.io/docs/codecov-yaml)

### PyPI
- [官方文档](https://packaging.python.org)
- [Twine 使用](https://twine.readthedocs.io)

---

## ✅ 完成确认

配置完成后，您应该能够：

- [x] 推送代码自动触发 CI
- [x] 查看测试运行状态
- [x] 查看代码覆盖率报告
- [x] 创建标签自动发布
- [x] 在 PyPI 上找到发布的包

---

**配置完成！** 🎉

现在您的项目已经配置了完整的 CI/CD 流程！
