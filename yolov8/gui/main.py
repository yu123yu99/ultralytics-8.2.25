#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO 视觉中枢 — GUI 统一启动入口 (main.py)
"""
import sys
from PySide6.QtWidgets import QApplication
from yolov8.gui.main_window.window import MainWindow
from yolov8.gui.utils.font_manager import configure_application_fonts, configure_font_substitutions

def main():
    """GUI 应用程序主入口点。"""
    import os
    os.environ["QT_AUTO_SCREEN_SCALE_FACTOR"] = "1"

    configure_font_substitutions()
    app = QApplication(sys.argv)
    configure_application_fonts(app)
    app.setApplicationName("YOLO 视觉中枢")

    # 初始化并显示主窗口
    window = MainWindow()
    window.show()

    return app.exec()

if __name__ == "__main__":
    sys.exit(main())
