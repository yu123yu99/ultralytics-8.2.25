# 版本管理指南

本指南介绍 YOLOv8 的语义化版本管理和更新检查机制。

---

## 版本规范

YOLOv8 遵循 [语义化版本 2.0.0](https://semver.org/lang/zh-CN/) 规范。

### 版本格式

```
主版本号.次版本号.修订号[-预发布标识][+构建元数据]
```

**示例**：
- `1.0.0` - 正式版本
- `1.1.0-alpha` - Alpha 预览版
- `2.0.0-beta.1` - Beta 测试版
- `1.0.1+20260204` - 带构建元数据

### 版本递增规则

- **主版本号（Major）**：不兼容的API变更
- **次版本号（Minor）**：向后兼容的功能新增
- **修订号（Patch）**：向后兼容的问题修正

---

## 查看当前版本

### 方法1：Python API

```python
import yolov8

print(f"版本: {yolov8.__version__}")
print(f"发布日期: {yolov8.__release_date__}")
print(f"代号: {yolov8.__codename__}")

# 获取详细信息
info = yolov8.get_version_info()
print(info)
```

### 方法2：命令行

```bash
python -c "import yolov8; print(yolov8.__version__)"
```

---

## 版本兼容性检查

使用 `version_checker.py` 检查依赖兼容性。

### 运行检查

```bash
python yolov8/utils/version_checker.py
```

**输出示例**：
```
============================================================
YOLOv8 版本兼容性检查
============================================================

[Python 版本]
[OK] Python 3.10

[核心依赖]
[OK] torch 2.0.1
[OK] numpy 1.24.0
[OK] opencv-python 4.8.0
...

============================================================
[OK] 所有依赖检查通过！
============================================================
```

### JSON格式输出

```bash
python yolov8/utils/version_checker.py --json > compatibility_report.json
```

---

## 更新版本号

使用 `bump_version.py` 自动递增版本号。

### 基本用法

```bash
# 递增修订号 (1.0.0 -> 1.0.1)
python scripts/bump_version.py patch

# 递增次版本号 (1.0.1 -> 1.1.0)
python scripts/bump_version.py minor

# 递增主版本号 (1.1.0 -> 2.0.0)
python scripts/bump_version.py major
```

### 高级选项

```bash
# 预发布版本
python scripts/bump_version.py minor --prerelease alpha

# 添加变更描述
python scripts/bump_version.py patch --changes "修复了XX bug"

# 干运行（不实际修改文件）
python scripts/bump_version.py minor --dry-run

# 不创建Git标签
python scripts/bump_version.py patch --no-git
```

### 自动化流程

`bump_version.py` 会自动执行以下操作：

1. 解析当前版本号
2. 递增版本号
3. 更新 `yolov8/version.py`
4. 更新 `CHANGELOG.md`
5. 创建 Git commit
6. 创建 Git 标签（如 `v1.0.1`）

---

## 检查更新

使用 `update_checker.py` 检查在线更新。

### 手动检查

```bash
python yolov8/utils/update_checker.py
```

**有更新时的输出**：
```
╔═══════════════════════════════════════════════════════════╗
║              🎉 YOLOv8 新版本可用！                       ║
╠═══════════════════════════════════════════════════════════╣
║  当前版本: 1.0.0                                          ║  
║  最新版本: 1.1.0                                          ║
╠═══════════════════════════════════════════════════════════╣
║  下载地址:                                                ║
║  https://github.com/...                                   ║
╚═══════════════════════════════════════════════════════════╝
```

### 编程方式

```python
from yolov8.utils.update_checker import check_for_updates

# 检查更新
update_info = check_for_updates()

if update_info["update_available"]:
    print(f"新版本可用: {update_info['latest_version']}")
    print(f"下载地址: {update_info['release_url']}")
else:
    print("已是最新版本")
```

### 选项

```bash
# 强制检查（不使用缓存）
python yolov8/utils/update_checker.py --no-cache

# 静默模式（仅在有更新时显示）
python yolov8/utils/update_checker.py --silent

# JSON输出
python yolov8/utils/update_checker.py --json
```

---

## 版本比较

### Python API

```python
from yolov8.version import parse_version, compare_versions

v1 = parse_version("1.2.3")
v2 = parse_version("1.3.0")

# 比较版本
if compare_versions("1.3.0", ">", "1.2.3"):
    print("v1.3.0 更新")

# 检查兼容性
from yolov8.version import is_compatible

if is_compatible("1.2.5", "1.2.0"):
    print("兼容")
```

---

## CHANGELOG 管理

遵循 [Keep a Changelog](https://keepachangelog.com/) 规范。

### CHANGELOG.md 结构

```markdown
# Changelog

## [Unreleased]
### Added
- 待发布的新功能

## [1.1.0] - 2026-02-05
### Added
- 新增XX功能

### Changed
- 改进XX性能

### Fixed
- 修复XX bug

## [1.0.0] - 2026-01-01
### Added
- 首次发布
```

### 变更类型

- **Added**: 新功能
- **Changed**: 改进
- **Deprecated**: 即将废弃的功能
- **Removed**: 已移除的功能
- **Fixed**: Bug修复
- **Security**: 安全更新

---

## 最佳实践

### 1. 发布流程

```bash
# 1. 确保所有测试通过
pytest

# 2. 更新版本号
python scripts/bump_version.py minor

# 3. 手动编辑CHANGELOG.md补充详细变更

# 4. 推送到远程
git push origin main
git push origin v1.1.0

# 5. 创建GitHub Release
```

### 2. 自动化CI/CD

在CI/CD流程中集成版本检查：

```yaml
# .github/workflows/release.yml
- name: 检查版本兼容性
  run: python yolov8/utils/version_checker.py

- name: 发布版本
  if: startsWith(github.ref, 'refs/tags/v')
  run: |
    python scripts/bump_version.py patch --no-git
    # ... 构建和发布步骤
```

### 3. 依赖锁定

在生产环境使用精确版本：

```txt
# requirements.txt
torch==2.0.1
numpy==1.24.0
opencv-python==4.8.0
```

---

## 参考

- [语义化版本规范](https://semver.org/)
- [Keep a Changelog](https://keepachangelog.com/)
- [版本工具源码](../../yolov8/version.py)
