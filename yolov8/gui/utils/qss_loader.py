#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QSS 样式表加载器

职责：从 styles/ 目录加载 .qss 文件并提供给 QApplication。
"""
from pathlib import Path


def load_stylesheet(name: str = "command_center") -> str:
    """
    加载指定名称的 QSS 样式表字符串。

    优先从可执行文件同级的外置 styles/ 目录加载，以便在现场热更新界面主题。
    其次从 PyInstaller 临时目录和开发环境 fallback 路径中查找。
    """
    import sys

    # 1. 优先在可执行文件/当前工作目录同级查找 (允许外部 QSS 覆盖)
    exe_dir = Path(sys.executable).resolve().parent
    qss_path = exe_dir / "styles" / f"{name}.qss"
    if qss_path.exists():
        return qss_path.read_text(encoding="utf-8")

    # 2. 其次在 PyInstaller 解压运行期目录中查找
    if hasattr(sys, "_MEIPASS"):
        qss_path = Path(sys._MEIPASS) / "yolov8" / "gui" / "styles" / f"{name}.qss"
        if qss_path.exists():
            return qss_path.read_text(encoding="utf-8")

    # 3. 开发环境默认 Fallback
    qss_path = Path(__file__).resolve().parents[1] / "styles" / f"{name}.qss"
    if not qss_path.exists():
        return ""
    return qss_path.read_text(encoding="utf-8")
