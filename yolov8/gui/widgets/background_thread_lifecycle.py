"""Helpers for cooperatively stopping a single GUI worker thread."""
from __future__ import annotations

import time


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
        delete_later = getattr(thread, "deleteLater", None)
        if callable(delete_later):
            delete_later()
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
            wait = getattr(thread, "wait", None)
            if callable(wait):
                wait(timeout)
        except RuntimeError:
            return True
        except (AttributeError, TypeError):
            pass
    return not thread_is_running(thread)


def shutdown_thread_attributes(owner, attr_names, timeout_ms: int) -> bool:
    """Stop several thread attributes within one shared timeout budget."""
    try:
        timeout = max(0, int(timeout_ms))
    except (TypeError, ValueError, OverflowError):
        timeout = 0
    deadline = time.monotonic() + timeout / 1000.0
    all_stopped = True

    for attr_name in tuple(attr_names):
        thread = getattr(owner, attr_name, None)
        if thread is None:
            continue
        remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
        stopped = shutdown_thread(thread, remaining_ms)
        if not stopped:
            all_stopped = False
            continue
        if getattr(owner, attr_name, None) is thread:
            setattr(owner, attr_name, None)
        delete_thread_later(thread)

    return all_stopped


__all__ = [
    "delete_thread_later",
    "request_thread_stop",
    "shutdown_thread",
    "shutdown_thread_attributes",
    "thread_is_running",
]
