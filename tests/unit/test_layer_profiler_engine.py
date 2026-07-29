from __future__ import annotations

import pytest
import torch

from yolov8.optimization import layer_profiler_engine as profiler_module


def _toy_model():
    return torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, kernel_size=3, padding=1),
        torch.nn.ReLU(),
    )


def test_profile_model_profiles_leaf_modules_and_removes_hooks(tmp_path):
    model_path = tmp_path / "toy.pt"
    model_path.write_bytes(b"placeholder")
    model = _toy_model()

    stats = profiler_module.profile_model(
        str(model_path),
        input_size=(1, 3, 8, 8),
        warmup=1,
        repeat=2,
        device_str="cpu",
        checkpoint_loader=lambda *_args, **_kwargs: model,
    )

    assert {stat.name for stat in stats} == {"0", "1"}
    assert all(stat.latency_ms >= 0 for stat in stats)
    assert stats == sorted(stats, key=lambda stat: stat.latency_ms, reverse=True)
    for module in model.modules():
        assert not module._forward_hooks
        assert not module._forward_pre_hooks


def test_profile_model_cancellation_removes_hooks(tmp_path):
    model_path = tmp_path / "toy.pt"
    model_path.write_bytes(b"placeholder")
    model = _toy_model()
    checks = 0

    def should_cancel():
        nonlocal checks
        checks += 1
        return checks >= 4

    with pytest.raises(profiler_module.ProfilingCancelledError):
        profiler_module.profile_model(
            str(model_path),
            input_size=(1, 3, 8, 8),
            warmup=0,
            repeat=5,
            device_str="cpu",
            should_cancel=should_cancel,
            checkpoint_loader=lambda *_args, **_kwargs: model,
        )

    for module in model.modules():
        assert not module._forward_hooks
        assert not module._forward_pre_hooks


def test_profile_model_rejects_unavailable_cuda_instead_of_falling_back(tmp_path, monkeypatch):
    model_path = tmp_path / "toy.pt"
    model_path.write_bytes(b"placeholder")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="未检测到可用 CUDA"):
        profiler_module.profile_model(
            str(model_path),
            input_size=(1, 3, 8, 8),
            warmup=0,
            repeat=1,
            device_str="cuda",
        )


def test_profiler_thread_keeps_qthread_finished_signal_contract():
    assert "finished" not in profiler_module.ProfilerThread.__dict__
    assert "result_ready" in profiler_module.ProfilerThread.__dict__
    assert "cancelled" in profiler_module.ProfilerThread.__dict__
