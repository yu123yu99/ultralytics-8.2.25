"""Reentrant thread and process lock for file-backed repositories."""

from __future__ import annotations

import os
import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Callable, Iterator
from typing import BinaryIO

if os.name == "nt":
    import msvcrt
else:
    import fcntl


@dataclass
class _LockState:
    thread_lock: threading.RLock = field(default_factory=threading.RLock)
    depth: int = 0
    handle: BinaryIO | None = None


_STATE_GUARD = threading.Lock()
_LOCK_STATES: dict[Path, _LockState] = {}
logger = logging.getLogger(__name__)


def _state_for(path: Path) -> _LockState:
    resolved = path.expanduser().resolve()
    with _STATE_GUARD:
        return _LOCK_STATES.setdefault(resolved, _LockState())


def _try_lock(handle: BinaryIO) -> bool:
    try:
        handle.seek(0)
        if os.name == "nt":
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, OSError):
        return False
    return True


def _unlock(handle: BinaryIO) -> None:
    handle.seek(0)
    if os.name == "nt":
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def interprocess_file_lock(
    lock_path: str | Path,
    *,
    timeout_ms: int,
    poll_ms: int,
    should_cancel: Callable[[], bool] | None = None,
) -> Iterator[None]:
    """Acquire a reentrant process-local and OS-level exclusive lock."""
    path = Path(lock_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    timeout_seconds = max(int(timeout_ms), 0) / 1000.0
    poll_seconds = max(int(poll_ms), 1) / 1000.0
    deadline = time.monotonic() + timeout_seconds
    state = _state_for(path)

    acquired = False
    while not acquired:
        if should_cancel is not None and should_cancel():
            raise InterruptedError(f"File lock acquisition was cancelled: {path}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Timed out acquiring file lock: {path}")
        acquired = state.thread_lock.acquire(timeout=min(poll_seconds, remaining))
    try:
        if state.depth == 0:
            handle = path.open("a+b")
            if handle.seek(0, os.SEEK_END) == 0:
                handle.write(b"\0")
                handle.flush()
                os.fsync(handle.fileno())
            while not _try_lock(handle):
                if should_cancel is not None and should_cancel():
                    handle.close()
                    raise InterruptedError(
                        f"File lock acquisition was cancelled: {path}"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    handle.close()
                    raise TimeoutError(f"Timed out acquiring file lock: {path}")
                time.sleep(min(poll_seconds, remaining))
            state.handle = handle
        state.depth += 1
        try:
            yield
        finally:
            state.depth -= 1
            if state.depth == 0 and state.handle is not None:
                handle = state.handle
                state.handle = None
                try:
                    _unlock(handle)
                except OSError as exc:
                    logger.warning("Unable to explicitly release file lock %s: %s", path, exc)
                finally:
                    try:
                        handle.close()
                    except OSError as exc:
                        logger.warning("Unable to close file lock %s: %s", path, exc)
    finally:
        state.thread_lock.release()


__all__ = ["interprocess_file_lock"]
