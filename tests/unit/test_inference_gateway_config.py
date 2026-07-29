from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from yolov8.core.inference.inference_engine import InferenceEngine
from yolov8.core.inference.inference_gateway import InferenceGateway


class _Config:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def test_inference_gateway_ignores_non_scalar_config_values() -> None:
    gateway = InferenceGateway(MagicMock())

    assert gateway._max_gpu_mem_pct == 90.0
    assert gateway._max_sys_mem_pct == 92.0
    assert gateway._degradation_ratio == 0.7


def test_inference_gateway_reads_numeric_config_values() -> None:
    gateway = InferenceGateway(
        _Config(
            {
                "prediction.max_gpu_mem_pct": "88.5",
                "prediction.max_sys_mem_pct": 91,
                "prediction.degradation_ratio": "0.6",
            }
        )
    )

    assert gateway._max_gpu_mem_pct == 88.5
    assert gateway._max_sys_mem_pct == 91.0
    assert gateway._degradation_ratio == 0.6


def test_inference_gateway_canonicalizes_equivalent_device_keys(monkeypatch) -> None:
    from yolov8.utils import device_resolution

    gateway = InferenceGateway(_Config({}))
    monkeypatch.setattr(device_resolution, "torch_cuda_is_usable", lambda *_args: True)

    assert gateway._resolve_device_key(0) == "cuda:0"
    assert gateway._resolve_device_key("CUDA") == "cuda:0"
    assert gateway._resolve_device_key("gpu:0") == "cuda:0"
    assert gateway._resolve_device_key(" AUTO ") == "cuda:0"


def test_inference_gateway_runs_distinct_model_lanes_in_parallel() -> None:
    state = {"active": 0, "maximum": 0}
    state_lock = threading.Lock()

    class Model:
        predictor = None

        def predict(self, *_args, **_kwargs):
            with state_lock:
                state["active"] += 1
                state["maximum"] = max(state["maximum"], state["active"])
            time.sleep(0.1)
            with state_lock:
                state["active"] -= 1
            return [SimpleNamespace(boxes=[], names={}, orig_shape=(1, 1))]

    config = _Config(
        {
            "prediction.imgsz": 32,
            "prediction.oom_retry.max_retries": 0,
        }
    )
    gateway = InferenceGateway(config)
    gateway.check_memory_breaker = lambda _device=None: 1.0
    cpu_engine = InferenceEngine(config)
    cuda_engine = InferenceEngine(config)
    cpu_engine._model = Model()
    cuda_engine._model = Model()
    cpu_engine._model_worker_key = "gateway-cpu"
    cuda_engine._model_worker_key = "gateway-cuda"
    errors = []

    def run(engine, device) -> None:
        try:
            gateway.execute_predict(engine, "source", device=device, imgsz=32)
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=run, args=(cpu_engine, "cpu")),
        threading.Thread(target=run, args=(cuda_engine, 0)),
    ]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2)
            assert not thread.is_alive()

        assert errors == []
        assert state["maximum"] == 2
    finally:
        cpu_engine.release()
        cuda_engine.release()
