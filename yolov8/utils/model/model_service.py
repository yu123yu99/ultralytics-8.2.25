#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Thread-safe lifecycle manager for shared YOLO model instances."""

from __future__ import annotations

import gc
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.utils.inference_config import build_inference_params
from yolov8.utils.model.model_service_config import (
    ModelServiceConfig,
    resolve_model_service_config,
)

logger = logging.getLogger(__name__)

try:
    from yolov8.utils.config import config as _global_cfg
except ImportError:
    _global_cfg = None


class ModelSlotState(Enum):
    EMPTY = "empty"
    LOADING = "loading"
    READY = "ready"
    WARMING_UP = "warming"
    SWAPPING = "swapping"
    ERROR = "error"


@dataclass
class ModelSlot:
    name: str
    model_path: str
    state: ModelSlotState = ModelSlotState.EMPTY
    model: Optional[Any] = None
    loaded_at: Optional[float] = None
    last_used_at: Optional[float] = None
    request_count: int = 0
    error_message: Optional[str] = None
    warmup_done: bool = False
    tags: List[str] = field(default_factory=list)
    generation: int = 0
    revision: int = 0
    warmup_error: Optional[str] = None

    def mark_used(self) -> None:
        self.last_used_at = time.time()
        self.request_count += 1


@dataclass
class _SwapOperation:
    event: threading.Event = field(default_factory=threading.Event)
    error: Optional[BaseException] = None


class ModelService:
    """Own shared model slots and coordinate every model lifecycle transition."""

    _instance: Optional["ModelService"] = None
    _singleton_lock = threading.Lock()

    @classmethod
    def get_instance(cls, cfg: Optional[Any] = None) -> "ModelService":
        with cls._singleton_lock:
            if cls._instance is None or cls._instance._closed:
                cls._instance = cls(cfg=cfg)
            return cls._instance

    @classmethod
    def get_existing_instance(cls) -> Optional["ModelService"]:
        with cls._singleton_lock:
            if cls._instance is None or cls._instance._closed:
                return None
            return cls._instance

    def __init__(
        self,
        cfg: Optional[Any] = None,
        *,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ) -> None:
        self._cfg = cfg if cfg is not None else _global_cfg
        self._runtime_factory = runtime_factory
        self._settings: ModelServiceConfig = resolve_model_service_config(self._cfg)
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._slots: Dict[str, ModelSlot] = {}
        self._loader_threads: set[threading.Thread] = set()
        self._generation = 0
        self._closed = False

        inference_params = build_inference_params(self._cfg)
        self._imgsz = int(inference_params["imgsz"])
        self._device = self._resolve_device(str(inference_params["device"]))
        self._oom_threshold_gb = self._settings.oom_memory_threshold_gb
        self._enable_warmup = self._settings.warmup_enabled

        logger.info(
            "[ModelService] initialized: device=%s, oom_threshold=%sGB, warmup=%s",
            self._device,
            self._oom_threshold_gb,
            self._enable_warmup,
        )

    def register(
        self,
        name: str,
        model_path: str,
        tags: Optional[List[str]] = None,
        preload: bool = False,
    ) -> None:
        resolved_name = self._validate_name(name)
        resolved_path = self._validate_model_path(model_path)
        resolved_tags = self._validate_tags(tags)

        old_slot = None
        with self._condition:
            self._ensure_running()
            self._generation += 1
            slot = ModelSlot(
                name=resolved_name,
                model_path=resolved_path,
                generation=self._generation,
                tags=resolved_tags,
            )
            old_slot = self._slots.get(resolved_name)
            self._slots[resolved_name] = slot
            self._condition.notify_all()

        if old_slot is not None:
            logger.warning("[ModelService] replacing existing slot %r", resolved_name)
            self._release_slot(old_slot)

        logger.info("[ModelService] registered slot %s -> %s", resolved_name, resolved_path)
        if preload:
            self._start_slot_load(resolved_name, slot)

    def unregister(self, name: str) -> bool:
        with self._condition:
            slot = self._slots.pop(name, None)
            if slot is None:
                return False
            slot.revision += 1
            self._condition.notify_all()

        self._release_slot(slot)
        logger.info("[ModelService] unregistered slot %s", name)
        return True

    def get_model(self, name: Optional[str] = None) -> Any:
        with self._condition:
            self._ensure_running()
            target_name = name or self._pick_default_name()
            if target_name is None:
                raise RuntimeError("[ModelService] no model slots are registered")
            slot = self._slots.get(target_name)
            if slot is None:
                raise ValueError(f"[ModelService] unknown model slot: {target_name}")
            should_start = slot.state in (ModelSlotState.EMPTY, ModelSlotState.ERROR)

        if should_start:
            self._start_slot_load(target_name, slot)

        deadline = time.monotonic() + self._settings.load_wait_timeout_sec
        with self._condition:
            while True:
                self._ensure_running()
                current = self._slots.get(target_name)
                if current is None:
                    raise RuntimeError(f"[ModelService] slot {target_name} was unregistered")
                if current is not slot:
                    raise RuntimeError(f"[ModelService] slot {target_name} was replaced while loading")
                if slot.state == ModelSlotState.READY:
                    if slot.model is None:
                        raise RuntimeError(f"[ModelService] slot {target_name} is ready without a model")
                    slot.mark_used()
                    return slot.model
                if slot.state == ModelSlotState.ERROR:
                    raise RuntimeError(
                        f"[ModelService] model {target_name!r} failed to load: {slot.error_message}"
                    )

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"[ModelService] timed out waiting for model {target_name!r}")
                self._condition.wait(timeout=remaining)

    def hot_swap(self, name: str, new_model_path: str) -> None:
        resolved_path = self._validate_model_path(new_model_path)
        operation = _SwapOperation()

        with self._condition:
            self._ensure_running()
            slot = self._slots.get(name)
            if slot is None:
                raise ValueError(f"[ModelService] hot-swap slot does not exist: {name}")
            if slot.state in (
                ModelSlotState.LOADING,
                ModelSlotState.WARMING_UP,
                ModelSlotState.SWAPPING,
            ):
                raise RuntimeError(f"[ModelService] slot {name!r} is busy")
            old_state = ModelSlotState.READY if slot.model is not None else ModelSlotState.EMPTY
            slot.revision += 1
            revision = slot.revision
            slot.state = ModelSlotState.SWAPPING
            slot.error_message = None
            self._condition.notify_all()

        thread = threading.Thread(
            target=self._hot_swap_worker,
            args=(slot, revision, resolved_path, old_state, operation),
            daemon=True,
            name=f"ModelService-swap-{name}-{revision}",
        )
        self._start_tracked_thread(thread, slot, old_state)

        if not operation.event.wait(timeout=self._settings.load_wait_timeout_sec):
            with self._condition:
                current = self._slots.get(name)
                if (
                    current is slot
                    and slot.revision == revision
                    and slot.state == ModelSlotState.READY
                    and slot.model_path == resolved_path
                ):
                    return
                if (
                    current is slot
                    and slot.revision == revision
                    and slot.state == ModelSlotState.SWAPPING
                ):
                    slot.revision += 1
                    slot.state = old_state
                    slot.error_message = "hot-swap timed out"
                    self._condition.notify_all()
            raise TimeoutError(f"[ModelService] hot-swap timed out for slot {name!r}")
        if operation.error is not None:
            raise RuntimeError(f"[ModelService] hot-swap failed for slot {name!r}") from operation.error

    def check_and_evict_oom(self) -> int:
        if not self._uses_cuda_device():
            return 0
        if self._get_available_gpu_memory_gb() >= self._oom_threshold_gb:
            return 0

        with self._condition:
            candidates = [
                slot
                for slot in self._slots.values()
                if slot.state == ModelSlotState.READY and slot.model is not None
            ]
        candidates.sort(key=lambda item: item.last_used_at or 0.0)

        evicted = 0
        for candidate in candidates:
            if self._get_available_gpu_memory_gb() >= self._oom_threshold_gb:
                break
            with self._condition:
                current = self._slots.get(candidate.name)
                if current is not candidate or candidate.state != ModelSlotState.READY:
                    continue
                model = self._detach_slot_model(candidate)
                candidate.state = ModelSlotState.EMPTY
                candidate.revision += 1
                self._condition.notify_all()
            self._release_model(model)
            evicted += 1
            logger.info("[ModelService] evicted slot %s for memory pressure", candidate.name)
        return evicted

    def status(self) -> Dict[str, Any]:
        available_gb = (
            self._get_available_gpu_memory_gb()
            if self._uses_cuda_device()
            else float("inf")
        )
        serialized_available_gb = available_gb if math.isfinite(available_gb) else None
        now = time.time()
        with self._condition:
            return {
                "closed": self._closed,
                "device": self._device,
                "gpu_available_gb": serialized_available_gb,
                "oom_threshold_gb": self._oom_threshold_gb,
                "registered_slots": len(self._slots),
                "active_loader_threads": sum(thread.is_alive() for thread in self._loader_threads),
                "slots": {
                    name: {
                        "state": slot.state.value,
                        "model_path": slot.model_path,
                        "generation": slot.generation,
                        "warmup_done": slot.warmup_done,
                        "warmup_error": slot.warmup_error,
                        "request_count": slot.request_count,
                        "last_used_ago_sec": (
                            round(now - slot.last_used_at, 1) if slot.last_used_at is not None else None
                        ),
                        "error": slot.error_message,
                    }
                    for name, slot in self._slots.items()
                },
            }

    def shutdown(self) -> bool:
        with self._singleton_lock:
            if type(self)._instance is self:
                type(self)._instance = None

        with self._condition:
            if self._closed:
                return not any(thread.is_alive() for thread in self._loader_threads)
            self._closed = True
            slots = list(self._slots.values())
            self._slots.clear()
            for slot in slots:
                slot.revision += 1
            threads = list(self._loader_threads)
            self._condition.notify_all()

        for slot in slots:
            self._release_slot(slot)

        deadline = time.monotonic() + self._settings.loader_shutdown_timeout_sec
        for thread in threads:
            if thread is threading.current_thread():
                continue
            remaining = max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)

        stopped = not any(thread.is_alive() for thread in threads)
        if not stopped:
            logger.warning("[ModelService] loader threads did not stop before shutdown timeout")
        return stopped

    close = shutdown

    def __enter__(self) -> "ModelService":
        self._ensure_running()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.shutdown()

    def _pick_default_name(self) -> Optional[str]:
        for name, slot in self._slots.items():
            if slot.state == ModelSlotState.READY:
                return name
        return next(iter(self._slots), None)

    def _start_slot_load(self, name: str, expected_slot: ModelSlot) -> bool:
        with self._condition:
            current = self._slots.get(name)
            if current is not expected_slot or self._closed:
                return False
            if expected_slot.state in (
                ModelSlotState.LOADING,
                ModelSlotState.READY,
                ModelSlotState.WARMING_UP,
                ModelSlotState.SWAPPING,
            ):
                return False
            expected_slot.state = ModelSlotState.LOADING
            expected_slot.error_message = None
            expected_slot.warmup_error = None
            expected_slot.revision += 1
            revision = expected_slot.revision
            self._condition.notify_all()

        thread = threading.Thread(
            target=self._slot_load_worker,
            args=(expected_slot, revision),
            daemon=True,
            name=f"ModelService-load-{name}-{revision}",
        )
        self._start_tracked_thread(thread, expected_slot, ModelSlotState.ERROR)
        return True

    def _load_slot(self, name: str) -> None:
        with self._condition:
            slot = self._slots.get(name)
            if slot is None or self._closed:
                return
            if slot.state in (
                ModelSlotState.LOADING,
                ModelSlotState.READY,
                ModelSlotState.WARMING_UP,
                ModelSlotState.SWAPPING,
            ):
                return
            slot.state = ModelSlotState.LOADING
            slot.error_message = None
            slot.warmup_error = None
            slot.revision += 1
            revision = slot.revision
            self._condition.notify_all()
        self._execute_slot_load(slot, revision)

    def _slot_load_worker(self, slot: ModelSlot, revision: int) -> None:
        try:
            self._execute_slot_load(slot, revision)
        finally:
            self._finish_tracked_thread()

    def _execute_slot_load(self, slot: ModelSlot, revision: int) -> None:
        model = None
        try:
            model = self._do_load(slot.model_path)
            with self._condition:
                if not self._slot_operation_is_current(slot, revision, ModelSlotState.LOADING):
                    return
                slot.state = ModelSlotState.WARMING_UP
                self._condition.notify_all()

            warmup_done, warmup_error = self._warmup_model(model)
            with self._condition:
                if not self._slot_operation_is_current(slot, revision, ModelSlotState.WARMING_UP):
                    return
                slot.model = model
                model = None
                slot.loaded_at = time.time()
                slot.state = ModelSlotState.READY
                slot.error_message = None
                slot.warmup_done = warmup_done
                slot.warmup_error = warmup_error
                self._condition.notify_all()
            logger.info("[ModelService] loaded slot %s (%s)", slot.name, slot.model_path)
        except Exception as exc:
            with self._condition:
                if self._slot_operation_is_current(
                    slot,
                    revision,
                    (ModelSlotState.LOADING, ModelSlotState.WARMING_UP),
                ):
                    slot.state = ModelSlotState.ERROR
                    slot.error_message = str(exc)
                    slot.warmup_done = False
                    self._condition.notify_all()
            logger.exception("[ModelService] failed to load slot %s", slot.name)
        finally:
            if model is not None:
                self._release_model(model)

    def _hot_swap_worker(
        self,
        slot: ModelSlot,
        revision: int,
        new_model_path: str,
        old_state: ModelSlotState,
        operation: _SwapOperation,
    ) -> None:
        new_model = None
        old_model = None
        try:
            new_model = self._do_load(new_model_path)
            warmup_done, warmup_error = self._warmup_model(new_model)
            with self._condition:
                if not self._slot_operation_is_current(slot, revision, ModelSlotState.SWAPPING):
                    raise RuntimeError("hot-swap operation was cancelled")
                old_model = slot.model
                slot.model = new_model
                new_model = None
                slot.model_path = new_model_path
                slot.loaded_at = time.time()
                slot.state = ModelSlotState.READY
                slot.error_message = None
                slot.warmup_done = warmup_done
                slot.warmup_error = warmup_error
                self._condition.notify_all()
            operation.event.set()
            self._release_model(old_model)
            old_model = None
            logger.info("[ModelService] hot-swapped slot %s -> %s", slot.name, new_model_path)
        except BaseException as exc:
            operation.error = exc
            with self._condition:
                if self._slot_operation_is_current(slot, revision, ModelSlotState.SWAPPING):
                    slot.state = old_state
                    slot.error_message = f"hot-swap failed: {exc}"
                    self._condition.notify_all()
            logger.exception("[ModelService] hot-swap failed for slot %s", slot.name)
        finally:
            if new_model is not None:
                self._release_model(new_model)
            if old_model is not None:
                self._release_model(old_model)
            operation.event.set()
            self._finish_tracked_thread()

    def _start_tracked_thread(
        self,
        thread: threading.Thread,
        slot: ModelSlot,
        failure_state: ModelSlotState,
    ) -> None:
        with self._condition:
            self._loader_threads.add(thread)
        try:
            thread.start()
        except Exception as exc:
            with self._condition:
                self._loader_threads.discard(thread)
                current = self._slots.get(slot.name)
                if current is slot:
                    slot.state = failure_state
                    slot.error_message = f"unable to start loader thread: {exc}"
                    self._condition.notify_all()
            raise

    def _finish_tracked_thread(self) -> None:
        current_thread = threading.current_thread()
        with self._condition:
            self._loader_threads.discard(current_thread)
            self._condition.notify_all()

    def _slot_operation_is_current(
        self,
        slot: ModelSlot,
        revision: int,
        expected_state: ModelSlotState | Sequence[ModelSlotState],
    ) -> bool:
        states = (expected_state,) if isinstance(expected_state, ModelSlotState) else tuple(expected_state)
        return (
            not self._closed
            and self._slots.get(slot.name) is slot
            and slot.revision == revision
            and slot.state in states
        )

    def _warmup_model(self, model: Any) -> tuple[bool, Optional[str]]:
        if not self._enable_warmup:
            return False, None
        try:
            self._do_warmup(model)
            return True, None
        except Exception as exc:
            logger.warning("[ModelService] warm-up failed: %s", exc)
            return False, str(exc)

    def _do_load(self, model_path: str) -> Any:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"model file does not exist: {model_path}")
        model = load_raw_inference_runtime(
            str(path),
            self._cfg,
            device=self._device,
            runtime_factory=self._runtime_factory,
        )
        logger.debug("[ModelService] loaded weights %s", model_path)
        return model

    def _do_warmup(self, model: Any) -> None:
        import numpy as np

        dummy = np.zeros((self._imgsz, self._imgsz, 3), dtype=np.uint8)
        model(dummy, verbose=False)

    @staticmethod
    def _detach_slot_model(slot: ModelSlot) -> Any:
        model = slot.model
        slot.model = None
        slot.loaded_at = None
        slot.last_used_at = None
        slot.warmup_done = False
        slot.warmup_error = None
        slot.error_message = None
        return model

    @classmethod
    def _release_slot(cls, slot: ModelSlot) -> None:
        cls._release_model(cls._detach_slot_model(slot))

    @staticmethod
    def _release_model(model: Any) -> None:
        if model is None:
            return
        outer_close = getattr(model, "close", None)
        targets = (
            (model,)
            if callable(outer_close)
            else (getattr(model, "model", None),)
        )
        for target in targets:
            if target is None:
                continue
            close = getattr(target, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.exception("[ModelService] failed to close model resource")
        del model
        gc.collect()
        ModelService._try_empty_gpu_cache()

    @staticmethod
    def _try_empty_gpu_cache() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            logger.debug("Unable to release CUDA cache: %s", exc)

    @staticmethod
    def _get_available_gpu_memory_gb() -> float:
        try:
            import torch

            if torch.cuda.is_available():
                free, _ = torch.cuda.mem_get_info(0)
                return free / (1024**3)
        except Exception as exc:
            logger.debug("Unable to query available CUDA memory: %s", exc)
        return float("inf")

    @staticmethod
    def _resolve_device(device_str: str) -> str:
        normalized = device_str.strip().lower()
        if not normalized:
            raise ValueError("inference device must not be empty")
        if normalized == "auto":
            try:
                import torch

                return "cuda:0" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        if normalized.isdigit():
            return f"cuda:{normalized}"
        return normalized

    def _uses_cuda_device(self) -> bool:
        return self._device == "cuda" or self._device.startswith("cuda:")

    def _validate_name(self, name: Any) -> str:
        if not isinstance(name, str):
            raise TypeError("model slot name must be a string")
        if not name or name != name.strip():
            raise ValueError("model slot name must be non-empty and trimmed")
        if len(name) > self._settings.max_name_length:
            raise ValueError("model slot name exceeds the configured length limit")
        return name

    @staticmethod
    def _validate_model_path(model_path: Any) -> str:
        if not isinstance(model_path, (str, Path)):
            raise TypeError("model path must be a string or Path")
        resolved = str(model_path)
        if not resolved or resolved != resolved.strip():
            raise ValueError("model path must be non-empty and trimmed")
        return resolved

    def _validate_tags(self, tags: Optional[List[str]]) -> List[str]:
        if tags is None:
            return []
        if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
            raise TypeError("model tags must be a sequence of strings")
        if len(tags) > self._settings.max_tags:
            raise ValueError("model tag count exceeds the configured limit")
        resolved = []
        for tag in tags:
            if not isinstance(tag, str):
                raise TypeError("model tags must contain only strings")
            if not tag or tag != tag.strip():
                raise ValueError("model tags must be non-empty and trimmed")
            if len(tag) > self._settings.max_tag_length:
                raise ValueError("model tag exceeds the configured length limit")
            resolved.append(tag)
        return resolved

    def _ensure_running(self) -> None:
        if self._closed:
            raise RuntimeError("[ModelService] service is closed")


def get_model_service(cfg: Optional[Any] = None) -> ModelService:
    return ModelService.get_instance(cfg=cfg)


__all__ = [
    "ModelSlotState",
    "ModelSlot",
    "ModelService",
    "get_model_service",
]
