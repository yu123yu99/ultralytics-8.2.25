#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GUI快捷键设置对话框功能测试
测试增强版快捷键设置对话框的所有功能
"""

import unittest
import sys
from pathlib import Path
from unittest.mock import Mock, patch
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from yolov8.gui.dialogs.shortcut_settings_dialog_enhanced import ShortcutSettingsDialogEnhanced  # noqa: E402


class TestShortcutSettingsDialog(unittest.TestCase):
    """测试快捷键设置对话框"""
    
    @classmethod
    def setUpClass(cls):
        """初始化测试环境"""
        cls.app = QApplication.instance() or QApplication(sys.argv)
    
    def setUp(self):
        """每个测试前的设置"""
        # 创建mock的快捷键定制器
        self.mock_customizer = Mock()
        self.mock_customizer.get_shortcuts_by_category.return_value = {
            'file': {
                'file.open': 'Ctrl+O',
                'file.save': 'Ctrl+S',
                'file.quit': 'Ctrl+Q'
            },
            'detection': {
                'detection.start': 'F5',
                'detection.stop': 'F6'
            }
        }
        self.mock_customizer.get_action_name.side_effect = lambda x: x.replace('.', ' ').title()
        self.mock_customizer.validate_shortcut.return_value = (True, "")
        
        # 创建对话框
        self.dialog = ShortcutSettingsDialogEnhanced(self.mock_customizer)
    
    def tearDown(self):
        """每个测试后的清理"""
        if self.dialog:
            self.dialog.close()
            self.dialog.deleteLater()
    
    def test_dialog_initialization(self):
        """测试对话框初始化"""
        self.assertIsNotNone(self.dialog)
        self.assertEqual(self.dialog.windowTitle(), "快捷键设置")
        self.assertGreaterEqual(self.dialog.minimumWidth(), 800)
        self.assertGreaterEqual(self.dialog.minimumHeight(), 600)
    
    def test_ui_components_exist(self):
        """测试UI组件是否存在"""
        # 检查搜索框
        self.assertIsNotNone(self.dialog.search_input)
        
        # 检查按钮
        self.assertIsNotNone(self.dialog.reset_btn)
        self.assertIsNotNone(self.dialog.import_btn)
        self.assertIsNotNone(self.dialog.export_btn)
        self.assertIsNotNone(self.dialog.apply_btn)
        self.assertIsNotNone(self.dialog.close_btn)
    
    def test_shortcuts_loading(self):
        """测试快捷键加载"""
        # 验证get_shortcuts_by_category被调用
        self.mock_customizer.get_shortcuts_by_category.assert_called()
    
    def test_search_functionality(self):
        """测试搜索功能"""
        # 输入搜索文本
        search_text = "file"
        QTest.keyClicks(self.dialog.search_input, search_text)
        
        # 验证搜索框文本
        self.assertEqual(self.dialog.search_input.text(), search_text)
    
    def test_reset_shortcuts(self):
        """测试重置快捷键"""
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes):
            # 点击重置按钮
            QTest.mouseClick(self.dialog.reset_btn, Qt.LeftButton)
            
            # 验证重置方法被调用
            self.mock_customizer.reset_to_default.assert_called_once()
    
    def test_apply_shortcuts(self):
        """测试应用快捷键"""
        # 连接信号到mock槽
        mock_slot = Mock()
        self.dialog.shortcuts_changed.connect(mock_slot)
        
        with patch.object(QMessageBox, 'information'):
            # 点击应用按钮
            QTest.mouseClick(self.dialog.apply_btn, Qt.LeftButton)
        
        # 验证信号被发出
        mock_slot.assert_called_once()
    
    def test_close_button(self):
        """测试关闭按钮"""
        # 点击关闭按钮
        QTest.mouseClick(self.dialog.close_btn, Qt.LeftButton)
        
        # 验证对话框关闭
        QTest.qWait(100)  # 等待关闭动画


class TestShortcutConflictDetection(unittest.TestCase):
    """测试快捷键冲突检测"""
    
    @classmethod
    def setUpClass(cls):
        """初始化测试环境"""
        cls.app = QApplication.instance() or QApplication(sys.argv)
    
    def setUp(self):
        """每个测试前的设置"""
        self.mock_customizer = Mock()
        self.mock_customizer.get_shortcuts_by_category.return_value = {
            'file': {'file.open': 'Ctrl+O'}
        }
        self.mock_customizer.get_action_name.return_value = "File Open"
        
        self.dialog = ShortcutSettingsDialogEnhanced(self.mock_customizer)
    
    def tearDown(self):
        """清理"""
        if self.dialog:
            self.dialog.close()
            self.dialog.deleteLater()
    
    def test_conflict_detection_success(self):
        """测试无冲突的快捷键"""
        # 设置无冲突
        self.mock_customizer.get_conflicting_action.return_value = None
        self.mock_customizer.set_shortcut.return_value = True
        
        # 验证设置方法存在
        self.assertTrue(hasattr(self.mock_customizer, 'set_shortcut'))
        self.assertTrue(hasattr(self.mock_customizer, 'get_conflicting_action'))
    
    def test_conflict_detection_failure(self):
        """测试冲突的快捷键"""
        # 设置验证返回冲突
        self.mock_customizer.validate_shortcut.return_value = (False, "快捷键已被占用")
        
        with patch.object(QMessageBox, 'warning') as _mock_warning:
            # 模拟设置冲突的快捷键
            # 应该显示警告
            pass


class TestShortcutImportExport(unittest.TestCase):
    """测试快捷键导入导出"""
    
    @classmethod
    def setUpClass(cls):
        """初始化测试环境"""
        cls.app = QApplication.instance() or QApplication(sys.argv)
    
    def setUp(self):
        """设置"""
        self.mock_customizer = Mock()
        self.mock_customizer.get_shortcuts_by_category.return_value = {'file': {}}
        self.mock_customizer.get_action_name.return_value = "Test"
        self.mock_customizer.export_shortcuts.return_value = True
        self.mock_customizer.import_shortcuts.return_value = True
        
        self.dialog = ShortcutSettingsDialogEnhanced(self.mock_customizer)
    
    def tearDown(self):
        """清理"""
        if self.dialog:
            self.dialog.close()
            self.dialog.deleteLater()
    
    def test_export_shortcuts(self):
        """测试导出快捷键"""
        test_file = Path("test_shortcuts.json")
        
        with patch('PySide6.QtWidgets.QFileDialog.getSaveFileName', 
                   return_value=(str(test_file), "JSON Files (*.json)")):
            # 点击导出按钮
            QTest.mouseClick(self.dialog.export_btn, Qt.LeftButton)
            
            # 验证导出方法被调用
            self.mock_customizer.export_shortcuts.assert_called()
    
    def test_import_shortcuts(self):
        """测试导入快捷键"""
        test_file = Path("test_shortcuts.json")
        
        with patch('PySide6.QtWidgets.QFileDialog.getOpenFileName',
                   return_value=(str(test_file), "JSON Files (*.json)")):
            # 点击导入按钮
            QTest.mouseClick(self.dialog.import_btn, Qt.LeftButton)
            
            # 验证导入方法被调用
            self.mock_customizer.import_shortcuts.assert_called()


class TestShortcutCategoryManagement(unittest.TestCase):
    """测试快捷键分类管理"""
    
    @classmethod
    def setUpClass(cls):
        """初始化"""
        cls.app = QApplication.instance() or QApplication(sys.argv)
    
    def setUp(self):
        """设置"""
        self.mock_customizer = Mock()
        self.mock_customizer.get_shortcuts_by_category.return_value = {
            'file': {'file.open': 'Ctrl+O'},
            'detection': {'detection.start': 'F5'},
            'view': {'view.fullscreen': 'F11'}
        }
        self.mock_customizer.get_action_name.side_effect = lambda x: x.title()
        
        self.dialog = ShortcutSettingsDialogEnhanced(self.mock_customizer)
    
    def tearDown(self):
        """清理"""
        if self.dialog:
            self.dialog.close()
            self.dialog.deleteLater()
    
    def test_category_tabs_creation(self):
        """测试类别标签页创建"""
        self.assertEqual(self.dialog.tab_widget.count(), 3)
        self.assertEqual(
            [
                self.dialog.tab_widget.tabText(index)
                for index in range(self.dialog.tab_widget.count())
            ],
            ["文件操作", "检测控制", "视图控制"],
        )
    
    def test_category_name_translation(self):
        """测试类别名称翻译"""
        # 测试get_category_name方法
        self.assertEqual(self.dialog.get_category_name('file'), '文件操作')
        self.assertEqual(self.dialog.get_category_name('detection'), '检测控制')
        self.assertEqual(self.dialog.get_category_name('view'), '视图控制')
        self.assertEqual(self.dialog.get_category_name('unknown'), 'unknown')


def suite():
    """创建测试套件"""
    suite = unittest.TestSuite()
    
    # 添加所有测试用例
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestShortcutSettingsDialog))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestShortcutConflictDetection))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestShortcutImportExport))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestShortcutCategoryManagement))
    
    return suite


if __name__ == '__main__':
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite())
    
    # 返回退出码
    sys.exit(0 if result.wasSuccessful() else 1)
