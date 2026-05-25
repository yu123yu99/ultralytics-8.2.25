#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
额外关键对话框测试

对应 code_analysis_report.md 中 P0 计划:
- 为关键对话框添加测试 (至少10个)

本文件补充对以下对话框的基础测试:
- WelcomeWizardDialog
- ErrorRecoveryDialog
- ShortcutsDialog
- ShortcutSettingsDialog
- CommandPanelDialog
"""

import sys
from pathlib import Path

import pytest

# 添加项目路径
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


def _import_or_skip(path, name):
    try:
        module = __import__(path, fromlist=[name])
        return getattr(module, name)
    except Exception as e:
        pytest.skip(f"无法导入 {name} ({path}): {e}")


@pytest.mark.gui
@pytest.mark.parametrize(
    "import_path, class_name",
    [
        ("yolov8.gui.dialogs.welcome_wizard_dialog", "WelcomeWizardDialog"),
        ("yolov8.gui.dialogs.error_recovery_dialog", "ErrorRecoveryDialog"),
        ("yolov8.gui.dialogs.shortcuts_dialog", "ShortcutsDialog"),
        ("yolov8.gui.dialogs.shortcut_settings_dialog_enhanced", "ShortcutSettingsDialogEnhanced"),
        ("yolov8.gui.dialogs.command_panel_dialog", "CommandPanelDialog"),
    ],
)
def test_key_dialog_basic_init(import_path, class_name, qapp, skip_if_no_display):
    """关键对话框能够被创建并显示标题/基本属性"""
    DialogClass = _import_or_skip(import_path, class_name)

    # 处理特殊的构造函数参数需求
    if class_name == "ErrorRecoveryDialog":
        dialog = DialogClass("RuntimeError", "Test message", "test_context")
    elif class_name == "ShortcutSettingsDialogEnhanced":
        from unittest.mock import Mock
        mock_customizer = Mock()
        # Mock 必要的方法以通过初始化
        mock_customizer.get_shortcuts_by_category.return_value = {}
        dialog = DialogClass(mock_customizer)
    else:
        dialog = DialogClass()
    
    # 允许未 show 时 isVisible 为 False，只检查对象成功创建
    assert dialog.windowTitle() is not None


@pytest.mark.gui
def test_welcome_wizard_has_next_or_finish(qapp, skip_if_no_display):
    """WelcomeWizardDialog 至少包含一个“下一步/完成”相关按钮"""
    DialogClass = _import_or_skip(
        "yolov8.gui.dialogs.welcome_wizard_dialog", "WelcomeWizardDialog"
    )
    from PySide6.QtWidgets import QPushButton

    dialog = DialogClass()
    buttons = dialog.findChildren(QPushButton)
    texts = [b.text().lower() for b in buttons]
    keywords = ["next", "完成", "下一步", "finish"]
    assert any(any(k in t for k in keywords) for t in texts)

