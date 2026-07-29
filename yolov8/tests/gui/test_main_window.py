#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MainWindow GUI 测试

对应 code_analysis_report.md 中 P0 计划:
- 为 main_window.py 添加测试 (目标: 60% 覆盖率)
"""

import sys
from pathlib import Path

import pytest

# 添加项目路径
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


def _load_main_window(monkeypatch):
    try:
        from yolov8.gui.main_window import window as window_module
    except Exception as e:
        pytest.skip(f"无法导入 MainWindow: {e}")

    monkeypatch.setattr(
        window_module.MainWindow,
        "_setup_startup_health_check",
        lambda self: None,
    )
    monkeypatch.setattr(
        window_module.MainWindow,
        "_setup_ops_policy_schedule_runner",
        lambda self: None,
    )
    return window_module.MainWindow


@pytest.mark.gui
def test_main_window_basic_init(qapp, skip_if_no_display, qtbot, monkeypatch):
    """基础初始化测试: 能够创建并显示主窗口"""
    MainWindow = _load_main_window(monkeypatch)
    window = MainWindow()
    qtbot.addWidget(window)
    try:
        # 只做轻量级断言，避免依赖外部资源
        assert window.windowTitle() != ""
        assert window.minimumWidth() > 0
        assert window.minimumHeight() > 0
        assert qapp.property("yolov8_fonts_configured") is True
    finally:
        window.close()


@pytest.mark.gui
def test_main_window_core_widgets(qapp, skip_if_no_display, qtbot, monkeypatch):
    """核心组件是否创建: 导航栏、控制条、视频区域、状态栏等"""
    MainWindow = _load_main_window(monkeypatch)
    window = MainWindow()
    qtbot.addWidget(window)
    try:
        # 中央部件与主布局
        assert window.centralWidget() is not None
        assert hasattr(window, "main_layout")

        # 关键 UI 组件
        for attr in ["nav_bar", "control_bar", "video_display", "status_bar"]:
            assert hasattr(window, attr), f"MainWindow 应该包含属性 {attr}"
    finally:
        window.close()


@pytest.mark.gui
def test_main_window_dialog_factory_integration(qapp, skip_if_no_display, qtbot, monkeypatch):
    """
    DialogFactory 集成测试:
    - 验证 open_dialog_by_name 不会崩溃
    - 使用 monkeypatch 注入一个假的对话框类
    """
    try:
        __import__("yolov8.gui.utils.dialog_factory")
    except Exception as e:
        pytest.skip(f"无法导入 dialog_factory: {e}")
    MainWindow = _load_main_window(monkeypatch)

    class _FakeDialog:
        def __init__(self, *_, **__):
            self.exec_called = False

        def exec(self):
            self.exec_called = True

    def _fake_create_dialog(name, parent=None, **_):
        # 仅对特定名称返回 fake dialog，其它沿用原逻辑
        if name == "test_fake_dialog":
            dlg = _FakeDialog()
            # 将实例挂在 parent 上以便断言（仅用于测试）
            parent._last_fake_dialog = dlg
            return dlg
        return None

    from yolov8.gui.main_window import window as window_module
    monkeypatch.setattr(window_module, "DialogFactory", type("DF", (), {"create_dialog": staticmethod(_fake_create_dialog)}))

    window = MainWindow()
    qtbot.addWidget(window)
    try:
        # 调用不会抛异常即可
        window.open_dialog_by_name("test_fake_dialog")
        assert hasattr(window, "_last_fake_dialog")
    finally:
        window.close()
