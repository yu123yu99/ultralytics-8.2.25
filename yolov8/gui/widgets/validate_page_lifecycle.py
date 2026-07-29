"""Background-task lifecycle for the validation page."""
from __future__ import annotations

from yolov8.gui.widgets.background_thread_lifecycle import (
    shutdown_thread_attributes,
    thread_is_running,
)


class ValidatePageLifecycleMixin:
    """Coordinate cooperative shutdown of validation page workers."""

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        attr_names = ("_thread", "_export_thread")
        if not any(thread_is_running(getattr(self, name, None)) for name in attr_names):
            return shutdown_thread_attributes(self, attr_names, 0)

        configured_timeout = timeout_ms
        if configured_timeout is None:
            configured_timeout = self._config.get(
                "gui.defaults.validation.background_thread_shutdown_timeout_ms",
                None,
            )
        try:
            timeout = max(0, int(configured_timeout))
        except (TypeError, ValueError, OverflowError):
            # A missing or invalid timeout must never escape through Qt's C++
            # closeEvent callback. The page stays open while workers stop.
            timeout = 0

        return shutdown_thread_attributes(self, attr_names, timeout)

    def closeEvent(self, event) -> None:
        if not self.shutdown_background_tasks():
            event.ignore()
            return
        super().closeEvent(event)


__all__ = ["ValidatePageLifecycleMixin"]
