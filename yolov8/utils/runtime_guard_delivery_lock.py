"""Cross-process operation gate for Runtime Guard delivery persistence."""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterator

if os.name == "nt":
    import msvcrt
else:
    import fcntl


@dataclass
class _ProcessLockState:
    thread_lock: threading.RLock = field(default_factory=threading.RLock)
    depth: int = 0
    handle: BinaryIO | None = None


_STATE_GUARD = threading.Lock()
_LOCK_STATES: dict[Path, _ProcessLockState] = {}


def _state_for(path: Path) -> _ProcessLockState:
    resolved = path.resolve()
    with _STATE_GUARD:
        return _LOCK_STATES.setdefault(resolved, _ProcessLockState())


def _try_os_lock(handle: BinaryIO) -> bool:
    try:
        handle.seek(0)
        if os.name == "nt":
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, OSError):
        return False
    return True


def _unlock_os(handle: BinaryIO) -> None:
    handle.seek(0)
    if os.name == "nt":
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def runtime_guard_delivery_operation_lock(
    db_path: str | Path,
    *,
    timeout_seconds: float,
    poll_seconds: float,
) -> Iterator[None]:
    """Acquire a reentrant process-local and OS-released cross-process lock."""
    database_path = Path(db_path)
    lock_path = database_path.with_suffix(database_path.suffix + ".operation.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    timeout = max(float(timeout_seconds), 0.0)
    poll = max(float(poll_seconds), 0.001)
    deadline = time.monotonic() + timeout
    state = _state_for(lock_path)
    remaining = max(deadline - time.monotonic(), 0.0)
    if not state.thread_lock.acquire(timeout=remaining):
        raise TimeoutError(f"投递库操作锁超时：{lock_path}")
    try:
        if state.depth == 0:
            handle = lock_path.open("a+b")
            if handle.seek(0, os.SEEK_END) == 0:
                handle.write(b"\0")
                handle.flush()
                os.fsync(handle.fileno())
            while not _try_os_lock(handle):
                if time.monotonic() >= deadline:
                    handle.close()
                    raise TimeoutError(f"投递库操作锁超时：{lock_path}")
                time.sleep(min(poll, max(deadline - time.monotonic(), 0.0)))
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
                    _unlock_os(handle)
                finally:
                    handle.close()
    finally:
        state.thread_lock.release()


__all__ = ["runtime_guard_delivery_operation_lock"]
