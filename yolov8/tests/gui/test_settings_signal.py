#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试：设置页 settings_saved 信号联动
验证 SettingsPage 保存后能正确 emit 信号，
且 TrainPage/ControlBar 刷新方法可安全调用。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


# ─── SettingsPage 信号测试 ─────────────────────────────────────────────────

@pytest.mark.gui
def test_settings_saved_signal_exists(qapp, skip_if_no_display):
    """SettingsPage 上应该存在 settings_saved 信号属性。"""
    try:
        from yolov8.gui.widgets.settings_page import SettingsPage
    except Exception as e:
        pytest.skip(f"无法导入 SettingsPage: {e}")

    page = SettingsPage()
    assert hasattr(page, "settings_saved"), "SettingsPage 应该有 settings_saved 信号"


@pytest.mark.gui
def test_settings_saved_signal_emits(qapp, skip_if_no_display, monkeypatch):
    """调用 _save_values() 后，settings_saved 信号必须 emit 一次。"""
    try:
        from yolov8.gui.widgets.settings_page import SettingsPage
        from yolov8.config.config_utils import GUIConfigManager
    except Exception as e:
        pytest.skip(f"无法导入: {e}")

    # 防止实际写文件
    monkeypatch.setattr(GUIConfigManager, "save", lambda self: None)
    monkeypatch.setattr(GUIConfigManager, "set",  lambda self, k, v: None)

    page = SettingsPage()
    emitted = []
    page.settings_saved.connect(lambda: emitted.append(1))
    page._save_values()

    assert len(emitted) == 1, "settings_saved 应该 emit 恰好一次"


# ─── TrainPage refresh_params 测试 ────────────────────────────────────────

@pytest.mark.gui
def test_train_page_refresh_params(qapp, skip_if_no_display):
    """TrainPage.refresh_params() 应该可以安全调用不抛异常。"""
    try:
        from yolov8.gui.widgets.train_page import TrainPage
    except Exception as e:
        pytest.skip(f"无法导入 TrainPage: {e}")

    page = TrainPage()
    assert hasattr(page, "refresh_params"), "TrainPage 应该有 refresh_params 方法"
    # 不抛异常即可
    page.refresh_params()


# ─── ControlBar refresh_model_list 测试 ───────────────────────────────────

@pytest.mark.gui
def test_control_bar_refresh_model_list(qapp, skip_if_no_display):
    """ControlBar.refresh_model_list() 应该可以安全调用且下拉框 items > 0。"""
    try:
        from yolov8.gui.widgets.control_bar import ControlBar
    except Exception as e:
        pytest.skip(f"无法导入 ControlBar: {e}")

    bar = ControlBar()
    assert hasattr(bar, "refresh_model_list"), "ControlBar 应该有 refresh_model_list 方法"
    bar.refresh_model_list()
    # 至少有"默认: ..."这一项
    assert bar._model_combo.count() > 0, "刷新后下拉框应至少有 1 项"


# ─── VideoThread update_config 测试 ───────────────────────────────────────

@pytest.mark.gui
def test_video_thread_update_config(qapp, skip_if_no_display):
    """VideoThread.update_config() 应正确更新内部动态 conf/iou 值。"""
    try:
        from yolov8.gui.core.video_thread import VideoThread
    except Exception as e:
        pytest.skip(f"无法导入 VideoThread: {e}")

    thread = VideoThread()
    assert hasattr(thread, "update_config"), "VideoThread 应该有 update_config 方法"

    thread.update_config(conf=0.5, iou=0.6)
    assert abs(thread._dyn_conf - 0.5) < 1e-6, "_dyn_conf 应为 0.5"
    assert abs(thread._dyn_iou  - 0.6) < 1e-6, "_dyn_iou 应为 0.6"

    # 边界值裁剪
    thread.update_config(conf=2.0, iou=-1.0)
    assert thread._dyn_conf <= 0.99, "conf 超出范围应被裁剪到 0.99"
    assert thread._dyn_iou  >= 0.01, "iou 低于范围应被裁剪到 0.01"


# ─── LayoutManager 属性测试 ────────────────────────────────────────────────

@pytest.mark.gui
def test_layout_manager_page_properties(qapp, skip_if_no_display):
    """LayoutManager 应该公开 settings_page 和 train_page 属性。"""
    try:
        from PySide6.QtWidgets import QWidget
        from yolov8.gui.main_window.layout_manager import LayoutManager
    except Exception as e:
        pytest.skip(f"无法导入 LayoutManager: {e}")

    container = QWidget()
    lm = LayoutManager(container)

    assert hasattr(lm, "settings_page"), "LayoutManager 应该有 settings_page 属性"
    assert hasattr(lm, "train_page"),    "LayoutManager 应该有 train_page 属性"
    assert lm.settings_page is not None
    assert lm.train_page is not None
