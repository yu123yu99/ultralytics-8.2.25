from __future__ import annotations

import sys

import pytest


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def test_remote_sync_numeric_config_accepts_float_strings(
    monkeypatch,
    tmp_path,
) -> None:
    from yolov8.data.remote_sync import RemoteSyncEngine

    monkeypatch.setitem(sys.modules, "paramiko", None)
    monkeypatch.setattr(
        "yolov8.data.remote_sync.time.sleep",
        lambda _seconds: None,
    )

    progress: list[tuple[int, int]] = []
    engine = RemoteSyncEngine(
        host="edge",
        port="2222.9",
        username="operator",
        password_or_key="secret",
        cfg=DictConfig(
            {
                "remote_sync.timeout_sec": "inf",
                "remote_sync.mock_total_size_bytes": "3.9",
                "remote_sync.mock_chunk_size_bytes": "2.9",
                "remote_sync.mock_sleep_sec": "-1",
            }
        ),
    )

    result = engine.pull_dataset(
        "/remote/dataset.zip",
        str(tmp_path / "downloads"),
        lambda transferred, total: progress.append((transferred, total)),
    )

    assert engine.port == 2222
    assert engine.timeout_sec == 10.0
    assert engine.mock_total_size == 3
    assert engine.mock_chunk_size == 2
    assert engine.mock_sleep_sec == 0.0
    assert result["protocol"] == "mock"
    assert progress == [(2, 3), (3, 3)]


def test_active_sampler_budget_normalization_handles_nonfinite_values(
    tmp_path,
) -> None:
    from yolov8.data.active_sampler import ActiveSampler

    sampler = ActiveSampler(str(tmp_path / "missing"), cfg=DictConfig())

    assert sampler._normalize_budget("2.9") == 2
    assert sampler._normalize_budget(float("inf")) == 0
    assert sampler._normalize_budget(float("nan")) == 0
    assert sampler._normalize_budget(-1) == 0
    assert sampler.uncertainty_sampling(budget=float("inf")) == {
        "sampled_paths": [],
        "scores": [],
        "strategy": "uncertainty",
    }


def test_canary_config_accepts_float_strings_and_short_booleans() -> None:
    from yolov8.deployment.canary_deployer import CanaryConfig

    config = CanaryConfig.from_config(
        DictConfig(
            {
                "canary.traffic_pct": "12.5",
                "canary.eval_window_frames": "2.9",
                "canary.eval_window_sec": "15.5",
                "canary.min_conf_delta": "3.25",
                "canary.auto_promote": "y",
                "canary.auto_rollback": "n",
            }
        )
    )

    assert config.canary_traffic_pct == 12.5
    assert config.eval_window_frames == 2
    assert config.eval_window_sec == 15.5
    assert config.min_conf_delta == 3.25
    assert config.auto_promote_on_pass is True
    assert config.auto_rollback_on_fail is False


def test_splitter_positive_int_uses_finite_numeric_coercion() -> None:
    from yolov8.data.splitter import _positive_int

    assert _positive_int("3.9", 1) == 3
    assert _positive_int(float("nan"), 4) == 4
    assert _positive_int(float("inf"), 4) == 4
    assert _positive_int(0, 4) == 4

    with pytest.raises(ValueError, match="finite"):
        from yolov8.data.splitter import _coerce_split_rates

        _coerce_split_rates(0.8, 0.1, float("nan"))
