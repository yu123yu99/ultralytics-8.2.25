"""Thread-safe runtime helpers used by the MQTT client."""

from __future__ import annotations

import logging
import queue
import threading
from collections import deque
from typing import Any, Callable, Optional

from yolov8.core.protocols.mqtt_config import MQTTMessage

logger = logging.getLogger(__name__)


class OfflineMessageBuffer:
    """Bounded FIFO with explicit overflow accounting."""

    def __init__(self, capacity: int, overflow_policy: str) -> None:
        self._capacity = capacity
        self._overflow_policy = overflow_policy
        self._items: deque[MQTTMessage] = deque()
        self._dropped = 0
        self._lock = threading.RLock()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def enqueue(self, message: MQTTMessage) -> bool:
        with self._lock:
            if self._capacity <= 0:
                self._dropped += 1
                logger.warning(
                    "[MQTT] 离线缓冲已禁用，拒绝消息: %s",
                    message.topic,
                )
                return False
            if len(self._items) >= self._capacity:
                self._dropped += 1
                if self._overflow_policy == "reject_new":
                    logger.warning(
                        "[MQTT] 离线缓冲已满，拒绝新消息: %s",
                        message.topic,
                    )
                    return False
                dropped = self._items.popleft()
                logger.warning(
                    "[MQTT] 离线缓冲已满，丢弃最旧消息: %s",
                    dropped.topic,
                )
            self._items.append(message)
            return True

    def peek(self) -> MQTTMessage | None:
        with self._lock:
            return self._items[0] if self._items else None

    def pop_if_head(self, message: MQTTMessage) -> bool:
        with self._lock:
            if self._items and self._items[0] is message:
                self._items.popleft()
                return True
            return False

    def snapshot(self) -> list[MQTTMessage]:
        with self._lock:
            return list(self._items)


CallbackTask = tuple[Callable[..., Any], tuple[Any, ...]]


class CallbackDispatcher:
    """Runs user callbacks outside paho's network thread."""

    def __init__(
        self,
        *,
        queue_size: int,
        poll_interval_sec: float,
        join_timeout_sec: float,
    ) -> None:
        self._queue_size = queue_size
        self._poll_interval_sec = poll_interval_sec
        self._join_timeout_sec = join_timeout_sec
        self._lock = threading.RLock()
        self._queue: queue.Queue[CallbackTask | None] = queue.Queue(maxsize=queue_size)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def thread(self) -> Optional[threading.Thread]:
        with self._lock:
            return self._thread

    def start(self) -> None:
        with self._lock:
            thread = self._thread
            if (
                thread is not None
                and thread.is_alive()
                and not self._stop_event.is_set()
            ):
                return
            work_queue: queue.Queue[CallbackTask | None] = queue.Queue(
                maxsize=self._queue_size
            )
            stop_event = threading.Event()
            thread = threading.Thread(
                target=self._run,
                args=(work_queue, stop_event),
                name="MQTTCallbackWorker",
                daemon=True,
            )
            self._queue = work_queue
            self._stop_event = stop_event
            self._thread = thread
        thread.start()

    def dispatch(
        self,
        callback: Optional[Callable[..., Any]],
        *args: Any,
    ) -> bool:
        if callback is None:
            return False
        with self._lock:
            thread = self._thread
            work_queue = self._queue
            active = (
                thread is not None
                and thread.is_alive()
                and not self._stop_event.is_set()
            )
        if not active:
            self._safe_invoke(callback, args)
            return True
        try:
            work_queue.put_nowait((callback, args))
            return True
        except queue.Full:
            logger.error("[MQTT] 回调队列已满，丢弃回调: %r", callback)
            return False

    def stop(self) -> None:
        with self._lock:
            thread = self._thread
            if thread is None:
                return
            stop_event = self._stop_event
            work_queue = self._queue
            stop_event.set()
            try:
                work_queue.put_nowait(None)
            except queue.Full:
                pass
        if thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=self._join_timeout_sec)
            if thread.is_alive():
                logger.warning(
                    "[MQTT] 回调线程未在超时内退出: %s",
                    thread.name,
                )
        with self._lock:
            if self._thread is thread and not thread.is_alive():
                self._thread = None

    def _run(
        self,
        work_queue: queue.Queue[CallbackTask | None],
        stop_event: threading.Event,
    ) -> None:
        while True:
            try:
                task = work_queue.get(timeout=self._poll_interval_sec)
            except queue.Empty:
                if stop_event.is_set():
                    break
                continue
            if task is None:
                work_queue.task_done()
                break
            callback, args = task
            self._safe_invoke(callback, args)
            work_queue.task_done()

    @staticmethod
    def _safe_invoke(
        callback: Callable[..., Any],
        args: tuple[Any, ...],
    ) -> None:
        try:
            callback(*args)
        except Exception as exc:
            logger.error("[MQTT] 用户回调执行失败: %s", exc, exc_info=True)


__all__ = ["CallbackDispatcher", "OfflineMessageBuffer"]
