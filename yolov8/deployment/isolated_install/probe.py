"""Probe GUI behavior from an installed wheel, outside its source tree."""

from __future__ import annotations

import argparse
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import threading
import time
import traceback
from typing import Any
from uuid import uuid4

import psutil

from yolov8.deployment.isolated_install.models import IsolatedInstallSettings


_DISTRIBUTION_NAME = "yolov8-industrial"
_GUI_ENTRYPOINT_GROUP = "gui_scripts"
_EMERGENCY_REPORT_MAX_BYTES = 1_048_576


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe an isolated YOLOv8 Industrial wheel installation"
    )
    parser.add_argument("--report", type=Path, required=True)
    return parser


def _pump_events(app, settings: IsolatedInstallSettings) -> None:
    for _ in range(settings.event_process_iterations):
        app.processEvents()
        if settings.event_process_interval_ms:
            time.sleep(settings.event_process_interval_ms / 1000.0)


def _gui_entrypoints() -> tuple[tuple[str, str], ...]:
    return tuple(
        sorted(
            (entry.name, entry.value)
            for entry in distribution(_DISTRIBUTION_NAME).entry_points
            if entry.group == _GUI_ENTRYPOINT_GROUP
        )
    )


def _running_child_pids() -> tuple[int, ...]:
    child_pids = []
    try:
        children = psutil.Process().children(recursive=True)
    except (psutil.Error, OSError):
        return ()
    for child in children:
        try:
            if child.is_running():
                child_pids.append(child.pid)
        except (psutil.Error, OSError):
            continue
    return tuple(child_pids)


def _write_report_atomic(report_path: Path, payload: bytes) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    staging = report_path.with_name(f".{report_path.name}.staging-{uuid4().hex}")
    descriptor = os.open(
        staging,
        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        0o600,
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            descriptor = -1
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, report_path)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        staging.unlink(missing_ok=True)


def run_probe(settings: IsolatedInstallSettings) -> dict[str, Any]:
    import yolov8
    from PySide6.QtWidgets import QApplication

    from yolov8.config.config_utils import GUIConfigManager
    from yolov8.gui.main_window.window import MainWindow
    from yolov8.gui.utils.qss_loader import load_stylesheet

    payload: dict[str, Any] = {
        "successful": False,
        "package_file": str(Path(yolov8.__file__).resolve()),
        "probe_file": str(Path(__file__).resolve()),
        "gui_entrypoints": _gui_entrypoints(),
        "errors": [],
    }
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("YOLO 视觉中枢隔离安装验收")
    window = None
    try:
        config = GUIConfigManager()
        payload["config_theme"] = str(config.get("gui.theme", ""))
        payload["stylesheet_characters"] = len(
            load_stylesheet(settings.stylesheet_name)
        )

        window = MainWindow()
        window.show()
        _pump_events(app, settings)
        payload["main_window_visible"] = window.isVisible()

        for page_id in settings.required_navigation_pages:
            window._layout_manager.switch_page(page_id)
            _pump_events(app, settings)
        payload["navigation_page_ids"] = tuple(sorted(window._layout_manager._pages))

        project_health = window._layout_manager._pages.get("project_health")
        payload["project_health_loaded"] = project_health is not None
        if project_health is None:
            payload["simulation_acceptance_state"] = "missing_page"
            payload["simulation_acceptance_message"] = ""
        else:
            profile = getattr(project_health, "_simulation_profile", None)
            source_required = bool(
                getattr(project_health, "_simulation_profile_source_required", False)
            )
            payload["simulation_acceptance_state"] = (
                "ready"
                if profile is not None
                else "source_required"
                if source_required
                else "error"
            )
            payload["simulation_acceptance_message"] = (
                project_health._simulation_summary_lbl.text()
            )

        window.close()
        _pump_events(app, settings)
        payload["main_window_closed"] = not window.isVisible()
        payload["non_daemon_threads_after_close"] = tuple(
            thread.name
            for thread in threading.enumerate()
            if thread is not threading.main_thread() and not thread.daemon
        )
        payload["child_processes_after_close"] = _running_child_pids()
        payload["successful"] = True
    finally:
        if window is not None and window.isVisible():
            window.close()
            _pump_events(app, settings)
        app.quit()
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload: dict[str, Any]
    settings = None
    try:
        settings = IsolatedInstallSettings.from_config()
        payload = run_probe(settings)
    except Exception:
        payload = {
            "successful": False,
            "errors": [traceback.format_exc()],
        }
    maximum_bytes = (
        settings.max_report_bytes
        if settings is not None
        else _EMERGENCY_REPORT_MAX_BYTES
    )
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")
    if len(serialized) > maximum_bytes:
        payload = {
            "successful": False,
            "errors": ["probe report exceeded configured size limit"],
        }
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8")
    _write_report_atomic(args.report, serialized)
    return 0 if payload.get("successful") else 1


if __name__ == "__main__":
    raise SystemExit(main())
