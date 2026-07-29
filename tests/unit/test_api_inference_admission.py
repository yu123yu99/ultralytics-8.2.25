from __future__ import annotations

import pytest

from yolov8.api import inference_admission
from yolov8.api.inference_admission import (
    InferenceQueueFullError,
    inference_queue_slot,
    resolve_max_queue_requests,
)


class Config:
    def __init__(self, value):
        self.value = value

    def get(self, key, default=None):
        assert key == "api.max_queue_requests"
        return self.value


class Runtime:
    def __init__(self, *, allow=True):
        self.allow = allow
        self.increment_count = 0
        self.decrement_count = 0

    def try_increment_detect_queue(self, max_queue):
        assert max_queue > 0
        self.increment_count += 1
        return self.allow

    def decrement_detect_queue(self):
        self.decrement_count += 1


@pytest.mark.parametrize("value", [True, None, "10", -1])
def test_resolve_max_queue_requests_rejects_invalid_values(value) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        resolve_max_queue_requests(Config(value))


def test_resolve_max_queue_requests_falls_back_only_when_key_is_missing(
    monkeypatch,
) -> None:
    monkeypatch.setattr(inference_admission, "_global_cfg", Config(7))

    assert resolve_max_queue_requests({}) == 7
    assert resolve_max_queue_requests({"api": {"max_queue_requests": 3}}) == 3
    with pytest.raises(ValueError, match="non-negative integer"):
        resolve_max_queue_requests({"api": {"max_queue_requests": None}})


def test_inference_queue_slot_releases_only_acquired_slot() -> None:
    runtime = Runtime()

    with inference_queue_slot(runtime, Config(2)):
        assert runtime.increment_count == 1
        assert runtime.decrement_count == 0

    assert runtime.decrement_count == 1

    with pytest.raises(RuntimeError, match="processing failed"):
        with inference_queue_slot(runtime, Config(2)):
            raise RuntimeError("processing failed")

    assert runtime.increment_count == 2
    assert runtime.decrement_count == 2


def test_inference_queue_slot_handles_unlimited_missing_and_full_runtime() -> None:
    unlimited_runtime = Runtime()
    with inference_queue_slot(unlimited_runtime, Config(0)):
        pass
    assert unlimited_runtime.increment_count == 0
    assert unlimited_runtime.decrement_count == 0

    with inference_queue_slot(None, Config(2)):
        pass

    full_runtime = Runtime(allow=False)
    with pytest.raises(InferenceQueueFullError, match="queue is full"):
        with inference_queue_slot(full_runtime, Config(2)):
            pass
    assert full_runtime.increment_count == 1
    assert full_runtime.decrement_count == 0
