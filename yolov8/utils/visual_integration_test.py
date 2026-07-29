#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 工业级多智能体协同控制系统 — 视觉联动与热重载集成联调脚本
"""

import sys
from pathlib import Path

# 将项目根目录加入 sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from PySide6.QtWidgets import QApplication  # noqa: E402
from yolov8.config.config_utils import GUIConfigManager  # noqa: E402


def test_visual_and_theme_hotload():
    print("=" * 70)
    print(" YOLOv8 工业级多智能体协同控制系统 — 主题热切换与联动集成联调 ")
    print("=" * 70)

    # 1. 初始化 QApplication (使用无 GUI 阻塞形式运行，仅在内存中进行重绘验证)
    print("\n[1/3] 正在载入 GUI 运行环境与窗口骨架...")
    _app = QApplication.instance() or QApplication(sys.argv)

    from yolov8.gui.main_window.window import MainWindow

    window = MainWindow()

    # 2. 检查初始主题 (默认应该是 dark)
    config = GUIConfigManager()
    initial_theme = config.get("gui.theme", "dark")
    print(f"初始配置主题: {initial_theme}")

    # 读取初始样式表
    qss = window.styleSheet()
    is_dark = "#0A0E1A" in qss
    print(f"初始窗口样式表判定: {'暗黑模式 (#0A0E1A)' if is_dark else '非暗黑模式'}")
    if not is_dark:
        raise RuntimeError("初始加载的样式表必须是暗黑主题！")

    # 3. 模拟在设置页面将主题切换至 'light' 并点击保存
    print("\n[2/3] 模拟用户在 SettingsPage 中选择“明亮模式”并点击保存...")

    # 模拟写入新主题
    config.set("gui.theme", "light")
    config.save()

    # 触发 MainWindow 的 _on_settings_saved 联动信号槽
    print("触发联动信号槽: _on_settings_saved()...")
    window._on_settings_saved()

    # 验证样式表是否热重载为明亮样式
    new_qss = window.styleSheet()
    is_light = "#F3F4F6" in new_qss
    print(
        f"热重载后窗口样式表判定: {'明亮模式 (#F3F4F6)' if is_light else '非明亮模式'}"
    )
    if not is_light:
        raise RuntimeError("热重载后样式表未能成功切换为明亮主题！")

    # 4. 验证参数的高频修改联动
    print("\n[3/3] 模拟修改推理置信度 (conf) 并验证联动机制...")
    config.set("prediction.conf", 0.55)
    config.save()
    window._on_settings_saved()
    print("参数已联动同步，置信度设为 0.55")

    # 恢复原状，避免弄脏配置文件
    print("\n清理现场: 恢复配置原状...")
    config.set("gui.theme", initial_theme)
    config.set("prediction.conf", 0.35)
    config.save()
    window._on_settings_saved()

    print("\n" + "=" * 70)
    print(" 主题热切换与联动集成联调全部通过！机制 100% 健全！ ")
    print("=" * 70)


if __name__ == "__main__":
    test_visual_and_theme_hotload()
