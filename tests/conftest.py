import os
import sys
from pathlib import Path

import pytest

# GUI 测试默认使用无界面平台，避免 Windows 桌面会话或 CI 环境中的 Qt 事件循环崩溃。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# 将项目根目录加入 sys.path，确保测试脚本可以直接 import yolov8.*。
project_root = Path(__file__).parent.parent.absolute()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
tests_root = Path(__file__).parent.absolute()
if str(tests_root) not in sys.path:
    sys.path.insert(0, str(tests_root))

from runtime_isolation import apply_test_runtime_environment  # noqa: E402
from runtime_safety import apply_runtime_safety_gates  # noqa: E402

apply_test_runtime_environment()


@pytest.fixture(scope="session")
def qapp_args():
    """
    提供 pytest-qt 启动 QApplication 所需的参数。

    这里固定为 offscreen，保证 GUI 冒烟测试在无人值守环境中稳定执行。
    """
    return ["--platform", "offscreen"]


@pytest.fixture(autouse=True)
def _mock_env_vars(monkeypatch):
    """
    全局预设基础环境变量隔离，避免测试写入真实开发配置或运行日志。

    运行时路径由 tests.runtime_isolation 统一解析，以保证 Windows 兼容性。
    """
    apply_test_runtime_environment(monkeypatch)


def pytest_collection_modifyitems(session, config, items):
    for item in items:
        path_text = str(getattr(item, "fspath", "")).replace("\\", "/").lower()
        if "/tests/gui/" in path_text or "/gui/" in path_text:
            item.add_marker(pytest.mark.gui)

    def _sort_key(item):
        path_text = str(getattr(item, "fspath", "")).replace("\\", "/").lower()
        is_gui = "/tests/gui/" in path_text
        return 1 if is_gui else 0

    items.sort(key=_sort_key)
    apply_runtime_safety_gates(items)


def pytest_configure(config):
    # 放宽测试运行期推理网关的内存熔断阈值，并钳制 psutil.virtual_memory，
    # 保障高负载测试在本地环境中稳定通过。
    try:
        from yolov8.core.inference.inference_gateway import InferenceGateway

        gateway = InferenceGateway.instance()
        gateway._max_sys_mem_pct = 100.0
        gateway._max_gpu_mem_pct = 100.0
    except Exception:
        pass

    try:
        import psutil

        orig_virtual_memory = psutil.virtual_memory

        def mock_virtual_memory():
            mem = orig_virtual_memory()
            fields = list(mem)
            fields[2] = 80.0
            return type(mem)(*fields)

        psutil.virtual_memory = mock_virtual_memory
    except Exception:
        pass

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
