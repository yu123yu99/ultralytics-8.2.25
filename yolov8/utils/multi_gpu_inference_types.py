"""Runtime records used by multi-GPU inference."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class GPUStatus(Enum):
    AVAILABLE = "available"
    BUSY = "busy"
    ERROR = "error"
    OFFLINE = "offline"


@dataclass
class InferenceTask:
    task_id: str
    source: Any
    conf: float
    iou: float
    callback: Callable[[Any], None] | None
    kwargs: dict[str, Any]
    max_retries: int
    retry_count: int = 0
    current_gpu_id: int | None = None
    result: Any = None
    error: str | None = None
    cancelled: bool = False
    completion_event: threading.Event = field(
        default_factory=threading.Event,
        repr=False,
    )


@dataclass
class GPUWorker:
    gpu_id: int
    model: Any
    status: GPUStatus = GPUStatus.AVAILABLE
    current_task: InferenceTask | None = None
    task_queue: queue.Queue[InferenceTask | None] = field(default_factory=queue.Queue)
    thread: threading.Thread | None = None
    error_count: int = 0
    total_inferences: int = 0
    total_time: float = 0.0


__all__ = ["GPUStatus", "GPUWorker", "InferenceTask"]
