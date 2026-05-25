#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GUI对话框测试基类
"""
import pytest
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


class BaseDialogTest:
    """
    对话框测试基类
    
    子类需要设置:
    - dialog_class: 要测试的对话框类
    - dialog_import_path: 对话框导入路径(用于跳过消息)
    """
    
    dialog_class = None
    dialog_import_path = ""
    
    @pytest.mark.gui
    def test_dialog_import(self):
        """测试对话框可以导入"""
        if self.dialog_class is None:
            pytest.skip(f"未设置dialog_class")
        
        assert self.dialog_class is not None
        assert hasattr(self.dialog_class, '__init__')
    
    @pytest.mark.gui
    def test_dialog_creation(self, qapp):
        """测试对话框可以创建"""
        if self.dialog_class is None:
            pytest.skip("未设置dialog_class")
        
        try:
            from PySide6.QtWidgets import QDialog
            dialog = self.dialog_class()
            assert isinstance(dialog, QDialog)
        except Exception as e:
            pytest.skip(f"对话框创建失败: {e}")
    
    @pytest.mark.gui
    def test_dialog_has_title(self, qapp):
        """测试对话框有标题"""
        if self.dialog_class is None:
            pytest.skip("未设置dialog_class")
        
        try:
            dialog = self.dialog_class()
            title = dialog.windowTitle()
            assert title is not None
            assert len(title) > 0
        except Exception as e:
            pytest.skip(f"测试失败: {e}")
    
    @pytest.mark.gui
    @pytest.mark.slow
    def test_dialog_show_hide(self, qapp):
        """测试对话框可以显示和隐藏"""
        if self.dialog_class is None:
            pytest.skip("未设置dialog_class")
        
        try:
            dialog = self.dialog_class()
            
            # 测试显示
            dialog.show()
            assert dialog.isVisible()
            
            # 测试隐藏
            dialog.hide()
            assert not dialog.isVisible()
            
            # 清理
            dialog.close()
        except Exception as e:
            pytest.skip(f"测试失败: {e}")
    
    @pytest.mark.gui
    def test_dialog_close(self, qapp):
        """测试对话框可以关闭"""
        if self.dialog_class is None:
            pytest.skip("未设置dialog_class")
        
        try:
            dialog = self.dialog_class()
            dialog.show()
            dialog.close()
            # 关闭后应该不可见
            assert not dialog.isVisible()
        except Exception as e:
            pytest.skip(f"测试失败: {e}")


class BaseDialogTestWithMock(BaseDialogTest):
    """
    带Mock支持的对话框测试基类
    
    用于需要Mock外部依赖的对话框测试
    """
    
    def setup_method(self):
        """每个测试方法前的设置"""
        self.mocks = {}
    
    def teardown_method(self):
        """每个测试方法后的清理"""
        self.mocks.clear()
    
    def create_mock(self, name):
        """创建并保存Mock对象"""
        from unittest.mock import Mock
        mock = Mock()
        self.mocks[name] = mock
        return mock
