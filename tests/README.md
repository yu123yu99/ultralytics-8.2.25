# 主线测试说明

当前项目的默认测试入口是仓库根目录下的 [`tests/`](../tests)。

`pytest.ini` 和 `pyproject.toml` 都已经统一到这条主线：
- 默认只收集 `tests/`
- 默认忽略历史目录 [`yolov8/tests/`](../yolov8/tests)
- 默认使用 `tests/pytest_tmp` 作为 pytest 临时目录

## 推荐命令

在项目根目录执行：

```powershell
python -m pytest tests -q
```

只跑 GUI 主线：

```powershell
python -m pytest tests\gui -q
```

只跑单元与烟测：

```powershell
python -m pytest tests\unit -q
```

检查当前会被收集到哪些测试：

```powershell
python -m pytest tests --collect-only -q
```

## 当前测试结构

- [`tests/gui/`](../tests/gui)：GUI 页面和线程烟测
- [`tests/unit/`](../tests/unit)：入口、配置、API、命令和主线回归
- [`tests/test_api.py`](../tests/test_api.py)：API 集成烟测
- [`tests/test_data_pipeline.py`](../tests/test_data_pipeline.py)：数据管线验证
- [`tests/test_inference.py`](../tests/test_inference.py)：统一推理主线

## 历史测试目录

[`yolov8/tests/`](../yolov8/tests) 仍然保留，主要用于：
- 历史功能回溯
- 旧测试迁移参考
- 逐步挑选仍有价值的用例迁回 `tests/`

它不是当前默认 pytest 入口，也不应该再作为日常回归命令使用。

## 临时文件

测试运行期间可能会生成这些目录：
- `tests/pytest_tmp/`
- `tests/.tmp_config_resolution/`
- `tests/.tmp_doctor_smoke/`

这些目录都属于临时产物，已经通过 `.gitignore` 和 pytest 配置做了收口。
