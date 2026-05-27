from __future__ import annotations

from unittest.mock import MagicMock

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
