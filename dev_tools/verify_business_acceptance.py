#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run a repeatable business acceptance smoke for the desktop GUI."""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


def _run_check(name: str, fn: Callable[[], str]) -> CheckResult:
    try:
        return CheckResult(name=name, passed=True, detail=fn())
    except Exception as exc:  # pragma: no cover - traceback is printed by CLI usage
        return CheckResult(name=name, passed=False, detail=f"{exc}\n{traceback.format_exc()}")


def _check_configured_paths() -> str:
    from yolov8.utils.config import get_config_manager

    config = get_config_manager()
    model_dir = config.get("paths.models") or config.get("model.dir") or "yolov8/weights"
    resolved = Path(model_dir)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    if not resolved.exists():
        raise FileNotFoundError(f"模型目录不存在：{resolved}")
    return f"模型目录存在：{resolved}"


def _check_command_palette_contract() -> str:
    from PySide6.QtWidgets import QApplication

    from yolov8.gui.main_window.window import MainWindow
    from yolov8.gui.widgets.command_palette_dialog import CommandPaletteDialog

    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    window = MainWindow()
    entries = window._build_command_palette_entries()
    if not entries:
        raise AssertionError("Ctrl+K 命令入口为空")

    dialog = CommandPaletteDialog(entries, window, config_manager=window._config)
    dialog.show()
    dialog._search_edit.setText("__acceptance_no_result__")
    app.processEvents()
    if dialog._empty_state is None or not dialog._empty_state.isVisible():
        raise AssertionError("Ctrl+K 无结果状态未显示推荐入口")
    dialog.close()
    window.close()
    app.processEvents()
    return f"命令入口 {len(entries)} 个，含无结果推荐"


def _check_gui_navigation() -> str:
    from PySide6.QtWidgets import QApplication

    from yolov8.gui.main_window.window import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    window = MainWindow()
    window.show()
    app.processEvents()

    targets = [
        "rtsp_manager",
        "validate",
        "model_delivery",
        "market",
        "plugins",
        "dataset",
        "ops_policy_orchestration",
        "acceptance_report_center",
    ]
    for target in targets:
        window._open_command_target(target)
        app.processEvents()

    window.close()
    app.processEvents()
    return "关键 GUI 导航链路已完成：" + ", ".join(targets)


def run_acceptance(*, offscreen: bool = True) -> list[CheckResult]:
    if offscreen:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return [
        _run_check("配置路径", _check_configured_paths),
        _run_check("Ctrl+K 命令面板", _check_command_palette_contract),
        _run_check("GUI 关键导航", _check_gui_navigation),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onscreen", action="store_true", help="使用真实桌面后端而不是 offscreen Qt 后端")
    args = parser.parse_args(argv)

    results = run_acceptance(offscreen=not args.onscreen)
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {result.name}: {result.detail}", flush=True)
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
