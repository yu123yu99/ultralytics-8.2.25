#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 GUI 快捷键弹窗集成状态。"""

from __future__ import annotations

import sys
from pathlib import Path


def _contains(path: Path, needle: str) -> bool:
    return path.exists() and needle in path.read_text(encoding="utf-8")


def verify_gui_shortcut_integration() -> int:
    """验证快捷键增强弹窗是否按当前架构完成集成。"""
    print("=" * 60)
    print("GUI 快捷键设置集成验证")
    print("=" * 60)

    project_root = Path(__file__).resolve().parent.parent
    dialogs_dir = project_root / "yolov8" / "gui" / "dialogs"
    old_dialog = dialogs_dir / "shortcut_settings_dialog.py"
    enhanced_dialog = dialogs_dir / "shortcut_settings_dialog_enhanced.py"
    wrapper_dialog = dialogs_dir / "shortcuts_dialog.py"
    dialogs_init = dialogs_dir / "__init__.py"

    checks = {
        "legacy_file_removed": not old_dialog.exists(),
        "enhanced_dialog_exists": enhanced_dialog.exists(),
        "wrapper_uses_enhanced_dialog": _contains(wrapper_dialog, "ShortcutSettingsDialogEnhanced"),
        "package_exports_enhanced_dialog": _contains(dialogs_init, "ShortcutSettingsDialogEnhanced"),
        "package_exports_shortcuts_dialog": _contains(dialogs_init, "ShortcutsDialog"),
        "import_test": False,
    }

    print("\n[1] 文件结构")
    print(f"  旧弹窗文件已移除: {'是' if checks['legacy_file_removed'] else '否'}")
    if enhanced_dialog.exists():
        line_count = len(enhanced_dialog.read_text(encoding="utf-8").splitlines())
        print(f"  增强弹窗文件存在: 是，{line_count} 行")
    else:
        print("  增强弹窗文件存在: 否")

    print("\n[2] 当前架构引用")
    print(f"  shortcuts_dialog.py 继承增强弹窗: {'是' if checks['wrapper_uses_enhanced_dialog'] else '否'}")
    print(f"  dialogs 包导出增强弹窗: {'是' if checks['package_exports_enhanced_dialog'] else '否'}")
    print(f"  dialogs 包导出快捷键入口: {'是' if checks['package_exports_shortcuts_dialog'] else '否'}")

    print("\n[3] 导入验证")
    try:
        sys.path.insert(0, str(project_root))
        from yolov8.gui.dialogs import ShortcutSettingsDialogEnhanced, ShortcutsDialog

        checks["import_test"] = issubclass(ShortcutsDialog, ShortcutSettingsDialogEnhanced)
        print("  导入成功，ShortcutsDialog 继承增强弹窗")
    except Exception as exc:
        print(f"  导入失败: {exc}")

    print("\n" + "=" * 60)
    print("验证结果")
    print("=" * 60)

    for name, passed in checks.items():
        print(f"{'通过' if passed else '失败'} {name}")

    passed_count = sum(checks.values())
    total = len(checks)
    print(f"\n通过: {passed_count}/{total}")

    if passed_count == total:
        print("\nGUI 快捷键增强弹窗集成验证通过。")
        return 0

    print("\nGUI 快捷键增强弹窗集成验证未通过。")
    return 1


if __name__ == "__main__":
    sys.exit(verify_gui_shortcut_integration())
