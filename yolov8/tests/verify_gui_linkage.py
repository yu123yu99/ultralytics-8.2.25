#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证 GUI 与 UnifiedErrorHandler 的联动
"""
import sys
import time
from pathlib import Path
from PySide6.QtWidgets import QApplication

# 添加项目根目录
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from yolov8.gui.main_window.window import MainWindow
from yolov8.utils.common.error_management import UnifiedErrorHandler, ErrorCategory

def test_gui_error_linkage():
    app = QApplication(sys.argv)
    
    # 模拟配置和路径助手
    window = MainWindow()
    window.show()
    
    # 延迟触发错误以模拟真实场景
    def trigger_errors():
        print("触发模拟错误...")
        
        # 1. 触发一般错误
        UnifiedErrorHandler.handle_error(
            "测试异常：模型权限不足",
            category=ErrorCategory.PERMISSION,
            context="ModelLoader",
            suggestion="请检查权重文件读取权限"
        )
        
        QApplication.processEvents()
        time.sleep(1)
        
        # 2. 触发致命错误（状态栏变红）
        UnifiedErrorHandler.handle_error(
            "测试致命异常：检测到硬件故障",
            category=ErrorCategory.HARDWARE,
            context="InferenceEngine",
            severity="CRITICAL",
            suggestion="请检查 GPU 驱动或连接"
        )
    
    from PySide6.QtCore import QTimer
    QTimer.singleShot(2000, trigger_errors)
    
    # 5秒后自动关闭
    QTimer.singleShot(8000, app.quit)
    
    sys.exit(app.exec())

if __name__ == "__main__":
    test_gui_error_linkage()
