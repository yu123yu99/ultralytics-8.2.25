"""Helpers for cooperatively stopping a single GUI worker thread."""
from __future__ import annotations


def thread_is_running(thread) -> bool:
    """Return whether a Qt thread is running, tolerating deleted wrappers."""
    if thread is None:
        return False
    try:
        return bool(thread.isRunning())
    except RuntimeError:
        return False


def request_thread_stop(thread) -> None:
    """Request cooperative cancellation without terminating the worker."""
    if thread is None:
        return
    try:
        request_stop = getattr(thread, "request_stop", None)
        if callable(request_stop):
            request_stop()
            return
        request_interruption = getattr(thread, "requestInterruption", None)
        if callable(request_interruption):
            request_interruption()
    except RuntimeError:
        return


def delete_thread_later(thread) -> None:
    """Schedule a stopped Qt worker for deletion when its wrapper is alive."""
    if thread is None:
        return
    try:
        thread.deleteLater()
    except RuntimeError:
        return


def shutdown_thread(thread, timeout_ms: int) -> bool:
    """Request cancellation and wait up to ``timeout_ms`` for completion."""
    if not thread_is_running(thread):
        return True

    request_thread_stop(thread)
    try:
        timeout = max(0, int(timeout_ms))
    except (TypeError, ValueError, OverflowError):
        timeout = 0
    if timeout > 0:
        try:
            thread.wait(timeout)
        except RuntimeError:
            return True
    return not thread_is_running(thread)


__all__ = [
    "delete_thread_later",
    "request_thread_stop",
    "shutdown_thread",
    "thread_is_running",
]
