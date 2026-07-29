#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Process-local single-thread lanes for native model inference calls."""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import threading
from typing import Any, Callable
import weakref

_DEFAULT_WORKER_KEY = "global"


class InferenceWorkerRetiredError(RuntimeError):
    """Raised when a late call targets a permanently released model lane."""


@dataclass(eq=False, slots=True)
class InferenceWorkerKey:
    """Unique revocable identity for one model-owned inference lane."""

    label: str
    _retired: threading.Event = field(default_factory=threading.Event, repr=False)

    def __str__(self) -> str:
        return self.label

    @property
    def retired(self) -> bool:
        return self._retired.is_set()

    def retire(self) -> None:
        self._retired.set()


WorkerKey = str | InferenceWorkerKey


_EXECUTORS: dict[WorkerKey, ThreadPoolExecutor] = {}
_EXECUTORS_LOCK = threading.RLock()
_WORKER_CONTEXT = threading.local()
_MODEL_WORKER_KEY_ATTR = "_yolov8_inference_worker_key"
_MODEL_WORKER_KEYS: dict[
    int,
    tuple[weakref.ReferenceType[Any] | None, WorkerKey],
] = {}


def build_inference_worker_key(
    model_path: str | Path,
    device_key: str,
    *,
    owner_key: str | None = None,
) -> InferenceWorkerKey:
    """Build a stable, non-sensitive lane key for one model/device identity."""

    try:
        normalized_path = str(Path(model_path).expanduser().resolve())
    except Exception:
        normalized_path = str(model_path)
    identity = f"{str(device_key).strip().casefold()}\0{normalized_path.casefold()}"
    if owner_key:
        identity = f"{identity}\0{owner_key}"
    digest = sha256(identity.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]
    device_label = "".join(
        character if character.isalnum() else "-"
        for character in str(device_key).strip().casefold()
    ).strip("-") or "runtime"
    return InferenceWorkerKey(f"{device_label}-{digest}")


def bind_model_inference_worker(model: Any, worker_key: WorkerKey) -> WorkerKey:
    """Associate a model with the lane that owns its native runtime calls."""

    key = _normalize_worker_key(worker_key)
    try:
        setattr(model, _MODEL_WORKER_KEY_ATTR, key)
        return key
    except Exception:
        pass

    model_id = id(model)

    def _remove(reference, *, expected_id=model_id) -> None:
        with _EXECUTORS_LOCK:
            current = _MODEL_WORKER_KEYS.get(expected_id)
            if current is not None and current[0] is reference:
                _MODEL_WORKER_KEYS.pop(expected_id, None)

    try:
        reference = weakref.ref(model, _remove)
    except TypeError:
        reference = None
    with _EXECUTORS_LOCK:
        _MODEL_WORKER_KEYS[model_id] = (reference, key)
    return key


def get_model_inference_worker_key(model: Any) -> WorkerKey | None:
    try:
        key = getattr(model, _MODEL_WORKER_KEY_ATTR, None)
    except Exception:
        key = None
    if key:
        return _normalize_worker_key(key)
    with _EXECUTORS_LOCK:
        entry = _MODEL_WORKER_KEYS.get(id(model))
        if entry is None:
            return None
        reference, worker_key = entry
        if reference is None or reference() is model:
            return worker_key
        _MODEL_WORKER_KEYS.pop(id(model), None)
        return None


def unbind_model_inference_worker(
    model: Any,
    worker_key: WorkerKey | None = None,
) -> None:
    expected_key = _normalize_worker_key(worker_key) if worker_key else None
    try:
        current_key = getattr(model, _MODEL_WORKER_KEY_ATTR, None)
        if current_key and (expected_key is None or current_key == expected_key):
            delattr(model, _MODEL_WORKER_KEY_ATTR)
    except Exception:
        pass
    with _EXECUTORS_LOCK:
        entry = _MODEL_WORKER_KEYS.get(id(model))
        if entry is not None and (expected_key is None or entry[1] == expected_key):
            _MODEL_WORKER_KEYS.pop(id(model), None)


def _normalize_worker_key(worker_key: WorkerKey | None) -> WorkerKey:
    if isinstance(worker_key, InferenceWorkerKey):
        return worker_key
    normalized = str(worker_key or _DEFAULT_WORKER_KEY).strip()
    return normalized or _DEFAULT_WORKER_KEY


def _raise_if_retired(worker_key: WorkerKey) -> None:
    if isinstance(worker_key, InferenceWorkerKey) and worker_key.retired:
        raise InferenceWorkerRetiredError(
            f"inference worker lane has been retired: {worker_key}"
        )


def _invoke_in_worker(
    worker_key: WorkerKey,
    func: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    previous_key = getattr(_WORKER_CONTEXT, "worker_key", None)
    _WORKER_CONTEXT.worker_key = worker_key
    try:
        return func(*args, **kwargs)
    finally:
        _WORKER_CONTEXT.worker_key = previous_key


def run_on_inference_worker(
    func: Callable[..., Any],
    /,
    *args: Any,
    worker_key: WorkerKey | None = None,
    **kwargs: Any,
) -> Any:
    """Run a native call on its serial lane while allowing other lanes in parallel."""

    key = _normalize_worker_key(worker_key)
    _raise_if_retired(key)
    if getattr(_WORKER_CONTEXT, "worker_key", None) == key:
        return func(*args, **kwargs)
    with _EXECUTORS_LOCK:
        _raise_if_retired(key)
        executor = _EXECUTORS.get(key)
        if executor is None:
            executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"YoloInference-{str(key)}",
            )
            _EXECUTORS[key] = executor
        future = executor.submit(_invoke_in_worker, key, func, args, kwargs)
    return future.result()


def shutdown_inference_worker(
    worker_key: WorkerKey | None,
    *,
    wait: bool = True,
) -> bool:
    """Remove and shut down one lane, returning whether it existed."""

    key = _normalize_worker_key(worker_key)
    with _EXECUTORS_LOCK:
        executor = _EXECUTORS.pop(key, None)
    if executor is None:
        return False
    if getattr(_WORKER_CONTEXT, "worker_key", None) == key:
        wait = False
    executor.shutdown(wait=wait, cancel_futures=False)
    return True


def retire_inference_worker(
    worker_key: WorkerKey | None,
    *,
    wait: bool = True,
) -> bool:
    """Permanently revoke a model-owned lane and shut down its executor."""

    key = _normalize_worker_key(worker_key)
    if isinstance(key, InferenceWorkerKey):
        key.retire()
    return shutdown_inference_worker(key, wait=wait)


def get_active_inference_worker_keys() -> tuple[str, ...]:
    with _EXECUTORS_LOCK:
        return tuple(sorted(str(key) for key in _EXECUTORS))


def shutdown_all_inference_workers(*, wait: bool = True) -> None:
    with _EXECUTORS_LOCK:
        executors = tuple(_EXECUTORS.values())
        _EXECUTORS.clear()
    for executor in executors:
        executor.shutdown(wait=wait, cancel_futures=False)


atexit.register(shutdown_all_inference_workers)


__all__ = [
    "InferenceWorkerKey",
    "InferenceWorkerRetiredError",
    "bind_model_inference_worker",
    "build_inference_worker_key",
    "get_active_inference_worker_keys",
    "get_model_inference_worker_key",
    "run_on_inference_worker",
    "retire_inference_worker",
    "shutdown_all_inference_workers",
    "shutdown_inference_worker",
    "unbind_model_inference_worker",
]
