from __future__ import annotations

import threading
import time
from collections import OrderedDict
from pathlib import Path

import pytest
import torch

from yolov8.utils import model_manager as manager_module


class _FakeModel:
    def __init__(self, path: str, loads: list[str]) -> None:
        self.path = path
        self.moves: list[str] = []
        loads.append(path)

    def to(self, device) -> "_FakeModel":
        self.moves.append(str(device))
        return self


@pytest.fixture
def isolated_manager(monkeypatch):
    manager = manager_module.model_manager
    original_pool = manager._pool
    original_limit = manager._max_models
    manager._pool = OrderedDict()
    manager._max_models = 2
    monkeypatch.setattr(manager, "_clear_vram", lambda: None)
    try:
        yield manager
    finally:
        manager._pool = original_pool
        manager._max_models = original_limit


def _install_fake_loader(monkeypatch, loads: list[str], *, failing_path=None):
    def load(path: str):
        if path == failing_path:
            raise RuntimeError("invalid checkpoint")
        return _FakeModel(path, loads)

    monkeypatch.setattr(manager_module, "YOLO", load)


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
    isolated_manager.get_model("second.pt", device="cpu")
    assert isolated_manager.get_model("first.pt", device="cpu") is first

    isolated_manager.get_model("third.pt", device="cpu")

    assert isolated_manager.get_model("first.pt", device="cpu") is first
    assert loads.count("first.pt") == 1


def test_model_manager_failed_construction_preserves_healthy_cache(
    monkeypatch,
    isolated_manager,
) -> None:
    loads: list[str] = []
    isolated_manager._max_models = 1
    _install_fake_loader(monkeypatch, loads, failing_path="broken.pt")
    healthy = isolated_manager.get_model("healthy.pt", device="cpu")

    with pytest.raises(RuntimeError, match="invalid checkpoint"):
        isolated_manager.get_model("broken.pt", device="cpu")

    assert isolated_manager.get_model("healthy.pt", device="cpu") is healthy
    assert loads == ["healthy.pt"]


def test_model_manager_failed_cpu_transfer_preserves_healthy_cache(
    monkeypatch,
    isolated_manager,
) -> None:
    loads: list[str] = []
    isolated_manager._max_models = 1

    class TransferFailingModel(_FakeModel):
        def to(self, device):
            raise RuntimeError(f"cannot move to {device}")

    def load(path: str):
        if path == "broken.pt":
            return TransferFailingModel(path, loads)
        return _FakeModel(path, loads)

    monkeypatch.setattr(manager_module, "YOLO", load)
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
    isolated_manager.get_model("first.pt", device="cpu")
    isolated_manager.get_model("second.pt", device="cpu")

    isolated_manager.release_all()

    assert not isolated_manager._pool
    assert cleanup_calls == [None]


def test_model_manager_serializes_duplicate_concurrent_loads(
    monkeypatch,
    isolated_manager,
) -> None:
    loads: list[str] = []
    load_started = threading.Event()

    def load(path: str):
        load_started.set()
        time.sleep(0.05)
        return _FakeModel(path, loads)

    monkeypatch.setattr(manager_module, "YOLO", load)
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
        manager_module,
        "YOLO",
        lambda _path: pytest.fail("invalid paths must not reach the loader"),
    )

    with pytest.raises((TypeError, ValueError)):
        isolated_manager.get_model(model_path)
