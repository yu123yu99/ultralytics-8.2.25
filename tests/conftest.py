import os
import sys
import tempfile
from pathlib import Path

import pytest

# 将项目根目录加入 sys.path，确保测试脚本可以直接 import yolov8.*
project_root = Path(__file__).parent.parent.absolute()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

@pytest.fixture(scope="session")
def qapp_args():
    """
    提供给 pytest-qt 启动 QApplication 时所需的参数。
    可以在这里屏蔽一些不必要的 Qt 平台警告。
    """
    return ["--platform", "offscreen"]

@pytest.fixture(autouse=True)
def _mock_env_vars(monkeypatch):
    """
    （全局生效）在所有测试执行前，自动预设一些基础环境变量隔离，
    避免测试代码意外污染或修改真实的开发/线上配置文件。
    使用 tempfile.gettempdir() 代替硬编码 /tmp，确保 Windows 兼容性。
    """
    test_config_dir = str(Path(tempfile.gettempdir()) / "yolov8_test_configs")
    monkeypatch.setenv("YOLOV8_CONFIG_DIR", test_config_dir)


def pytest_collection_modifyitems(session, config, items):
    def _sort_key(item):
        path_text = str(getattr(item, "fspath", "")).replace("\\", "/").lower()
        is_gui = "/tests/gui/" in path_text
        return 1 if is_gui else 0

    items.sort(key=_sort_key)


def pytest_configure(config):
    try:
        import click.testing
        if hasattr(click.testing, "BytesIOCopy"):
            click.testing.BytesIOCopy.close = lambda self: None
    except Exception:
        pass

    if sys.platform != "win32":
        return

    try:
        import pytestqt.plugin as pytestqt_plugin
        from pytestqt.qt_compat import qt_api
    except Exception:
        return

    def _safe_process_events():
        app = qt_api.QtWidgets.QApplication.instance()
        if app is None:
            return
        qt_api.QtCore.QCoreApplication.sendPostedEvents(None, 0)

    pytestqt_plugin._process_events = _safe_process_events
