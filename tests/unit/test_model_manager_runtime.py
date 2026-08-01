from __future__ import annotations

import threading
import time
from collections import OrderedDict
from pathlib import Path

import pytest
import torch

from yolov8.utils import model_manager as manager_module


class _FakeModel:
    def __init__(self, loads: list[str], *, failing_path=None) -> None:
        self.path = None
        self.loads = loads
        self.failing_path = failing_path
        self.moves: list[str] = []
        self.close_calls = 0

    def load(self, path: str, *, device=None) -> None:
        if path == self.failing_path:
            raise RuntimeError("invalid checkpoint")
        self.path = path
        self.loads.append(path)
        if device is not None:
            self.moves.append(str(device))

    def close(self) -> None:
        self.close_calls += 1

    release = close


@pytest.fixture
def isolated_manager(monkeypatch):
    manager = manager_module.model_manager
    original_pool = manager._pool
    original_limit = manager._max_models
    original_factory = manager._runtime_factory
    manager._pool = OrderedDict()
    manager._max_models = 2
    monkeypatch.setattr(manager, "_clear_vram", lambda: None)
    try:
        yield manager
    finally:
        manager.release_all()
        manager._pool = original_pool
        manager._max_models = original_limit
        manager._runtime_factory = original_factory


def _install_fake_loader(monkeypatch, loads: list[str], *, failing_path=None):
    instances: list[_FakeModel] = []

    def factory(_config):
        runtime = _FakeModel(loads, failing_path=failing_path)
        instances.append(runtime)
        return runtime

    monkeypatch.setattr(
        manager_module.model_manager,
        "_runtime_factory",
        factory,
    )
    return instances


def test_model_manager_separates_explicit_devices_and_normalizes_aliases(
    monkeypatch,
    isolated_manager,
) -> None:
    loads: list[str] = []
    _install_fake_loader(monkeypatch, loads)

    cpu_model = isolated_manager.get_model("model.pt", device="CPU")
    same_cpu_model = isolated_manager.get_model(Path("model.pt"), device="cpu")
    cuda_model = isolated_manager.get_model("model.pt", device="0")
    same_cuda_model = isolated_manager.get_model(
        "model.pt",
        device=torch.device("cuda:0"),
    )

    assert same_cpu_model is cpu_model
    assert same_cuda_model is cuda_model
    assert cuda_model is not cpu_model
    assert loads == ["model.pt", "model.pt"]
    assert cpu_model.moves == ["cpu"]
    assert cuda_model.moves == ["cuda:0"]


def test_model_manager_refreshes_lru_order_on_cache_hit(
    monkeypatch,
    isolated_manager,
) -> None:
    loads: list[str] = []
    _install_fake_loader(monkeypatch, loads)

    first = isolated_manager.get_model("first.pt", device="cpu")
    second = isolated_manager.get_model("second.pt", device="cpu")
    assert isolated_manager.get_model("first.pt", device="cpu") is first

    isolated_manager.get_model("third.pt", device="cpu")

    assert isolated_manager.get_model("first.pt", device="cpu") is first
    assert loads.count("first.pt") == 1
    assert second.close_calls == 0
    assert second.path == "second.pt"


def test_model_manager_failed_construction_preserves_healthy_cache(
    monkeypatch,
    isolated_manager,
) -> None:
    loads: list[str] = []
    isolated_manager._max_models = 1
    instances = _install_fake_loader(
        monkeypatch,
        loads,
        failing_path="broken.pt",
    )
    healthy = isolated_manager.get_model("healthy.pt", device="cpu")

    with pytest.raises(RuntimeError, match="invalid checkpoint"):
        isolated_manager.get_model("broken.pt", device="cpu")

    assert isolated_manager.get_model("healthy.pt", device="cpu") is healthy
    assert loads == ["healthy.pt"]
    assert len(instances) == 2
    assert instances[1].close_calls == 1


def test_model_manager_failed_cpu_transfer_preserves_healthy_cache(
    monkeypatch,
    isolated_manager,
) -> None:
    loads: list[str] = []
    isolated_manager._max_models = 1

    class TransferFailingModel(_FakeModel):
        def load(self, path, *, device=None):
            if path == "broken.pt":
                raise RuntimeError(f"cannot move to {device}")
            super().load(path, device=device)

    monkeypatch.setattr(
        isolated_manager,
        "_runtime_factory",
        lambda _config: TransferFailingModel(loads),
    )
    healthy = isolated_manager.get_model("healthy.pt", device="cpu")

    with pytest.raises(RuntimeError, match="cannot move to cpu"):
        isolated_manager.get_model("broken.pt", device="cpu")

    assert isolated_manager.get_model("healthy.pt", device="cpu") is healthy


def test_model_manager_auto_device_does_not_call_model_to(
    monkeypatch,
    isolated_manager,
) -> None:
    loads: list[str] = []
    _install_fake_loader(monkeypatch, loads)

    model = isolated_manager.get_model("automatic.pt", device="auto")

    assert model.moves == []


def test_model_manager_release_all_drops_entries_and_reclaims_resources(
    monkeypatch,
    isolated_manager,
) -> None:
    loads: list[str] = []
    cleanup_calls: list[None] = []
    _install_fake_loader(monkeypatch, loads)
    monkeypatch.setattr(
        isolated_manager,
        "_clear_vram",
        lambda: cleanup_calls.append(None),
    )
    first = isolated_manager.get_model("first.pt", device="cpu")
    second = isolated_manager.get_model("second.pt", device="cpu")

    isolated_manager.release_all()

    assert not isolated_manager._pool
    assert cleanup_calls == [None]
    assert first.close_calls == 1
    assert second.close_calls == 1


def test_model_manager_serializes_duplicate_concurrent_loads(
    monkeypatch,
    isolated_manager,
) -> None:
    loads: list[str] = []
    load_started = threading.Event()

    class SlowRuntime(_FakeModel):
        def load(self, path, *, device=None):
            load_started.set()
            time.sleep(0.05)
            super().load(path, device=device)

    monkeypatch.setattr(
        isolated_manager,
        "_runtime_factory",
        lambda _config: SlowRuntime(loads),
    )
    models: list[_FakeModel] = []
    threads = [
        threading.Thread(
            target=lambda: models.append(
                isolated_manager.get_model("shared.pt", device="cpu")
            )
        )
        for _ in range(4)
    ]

    for thread in threads:
        thread.start()
    assert load_started.wait(1.0)
    for thread in threads:
        thread.join(timeout=1.0)

    assert all(not thread.is_alive() for thread in threads)
    assert len(models) == 4
    assert all(model is models[0] for model in models)
    assert loads == ["shared.pt"]


@pytest.mark.parametrize("model_path", ["", "   ", None])
def test_model_manager_rejects_empty_model_path(
    monkeypatch,
    isolated_manager,
    model_path,
) -> None:
    monkeypatch.setattr(
        isolated_manager,
        "_runtime_factory",
        lambda _config: pytest.fail("invalid paths must not reach the loader"),
    )

    with pytest.raises((TypeError, ValueError)):
        isolated_manager.get_model(model_path)
