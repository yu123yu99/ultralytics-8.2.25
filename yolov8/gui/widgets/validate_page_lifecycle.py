"""Background-task lifecycle for the validation page."""
from __future__ import annotations

import time


class ValidatePageLifecycleMixin:
    """Coordinate cooperative shutdown of validation page workers."""

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        threads = [getattr(self, name, None) for name in ("_thread", "_export_thread")]
        running_threads = []
        for thread in threads:
            if thread is None:
                continue
            try:
                if not thread.isRunning():
                    continue
                request_stop = getattr(thread, "request_stop", None)
                if callable(request_stop):
                    request_stop()
                else:
                    thread.requestInterruption()
                running_threads.append(thread)
            except RuntimeError:
                continue

        if not running_threads:
            for attr_name, thread in (("_thread", threads[0]), ("_export_thread", threads[1])):
                if thread is not None:
                    setattr(self, attr_name, None)
            return True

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

        deadline = time.monotonic() + max(0, timeout) / 1000.0
        for thread in running_threads:
            remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
            if remaining_ms > 0:
                thread.wait(remaining_ms)

        all_stopped = True
        for attr_name, thread in (("_thread", threads[0]), ("_export_thread", threads[1])):
            if thread is None:
                continue
            try:
                still_running = thread.isRunning()
            except RuntimeError:
                still_running = False
            if still_running:
                all_stopped = False
            else:
                setattr(self, attr_name, None)
        return all_stopped

    def closeEvent(self, event) -> None:
        if not self.shutdown_background_tasks():
            event.ignore()
            return
        super().closeEvent(event)


__all__ = ["ValidatePageLifecycleMixin"]
