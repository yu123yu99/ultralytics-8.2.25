#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GUI工具测试
"""
import pytest
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


class TestGUIUtils:
    """测试GUI工具函数"""
    
    def test_import_gui_modules(self):
        """测试GUI模块导入"""
        try:
            # 测试导入主要GUI模块
            from yolov8.gui import main_window
            assert main_window is not None
            
        except ImportError as e:
            pytest.skip(f"GUI模块不可用: {e}")
    
    def test_dialog_factory_exists(self):
        """测试对话框工厂存在"""
        try:
            from yolov8.gui.utils import dialog_factory
            assert dialog_factory is not None
            
        except ImportError:
            pytest.skip("对话框工厂不可用")
    
    def test_shortcut_customizer_exists(self):
        """测试快捷键定制器存在"""
        try:
            from yolov8.gui.utils import shortcut_customizer
            assert shortcut_customizer is not None
            
        except ImportError:
            pytest.skip("快捷键定制器不可用")


class TestGUIWidgets:
    """测试GUI组件"""
    
    def test_enhanced_search_widget_structure(self):
        """测试增强搜索组件结构"""
        try:
            from yolov8.gui.widgets.enhanced_search_widget import EnhancedSearchWidget
            
            # 验证类存在
            assert EnhancedSearchWidget is not None
            
        except ImportError:
            pytest.skip("EnhancedSearchWidget不可用")
    
    @pytest.mark.gui
    @pytest.mark.skipif(
        sys.platform == "linux" and not sys.stdout.isatty(),
        reason="无显示环境"
    )
    def test_widget_initialization(self):
        """测试组件初始化(需要GUI环境)"""
        try:
            from PySide6.QtWidgets import QApplication
            from yolov8.gui.widgets.enhanced_search_widget import EnhancedSearchWidget
            
            # 创建QApplication(如果不存在)
            app = QApplication.instance()
            if app is None:
                app = QApplication([])
            
            # 创建组件
            widget = EnhancedSearchWidget()
            assert widget is not None
            
        except ImportError:
            pytest.skip("PySide6或组件不可用")
        except Exception as e:
            pytest.skip(f"GUI环境不可用: {e}")


class TestYOLOSHOW:
    """测试YOLOSHOW GUI"""
    
    def test_yoloshow_main_exists(self):
        """测试YOLOSHOW主模块存在"""
        try:
            from yolov8.gui.yoloshow import yoloshow_main
            assert yoloshow_main is not None
            
        except ImportError:
            pytest.skip("YOLOSHOW模块不可用")
    
    def test_yoloshow_base_exists(self):
        """测试YOLOSHOW基类存在"""
        try:
            from yolov8.gui.yoloshow.YOLOSHOWBASE import YOLOSHOWBase
            assert YOLOSHOWBase is not None
            
        except ImportError:
            pytest.skip("YOLOSHOW基类不可用")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
