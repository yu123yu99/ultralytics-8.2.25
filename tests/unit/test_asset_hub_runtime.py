from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import pytest
import yaml

from yolov8.deployment import asset_hub as module
from yolov8.deployment.asset_hub import AssetHub, AssetHubError
from yolov8.deployment.asset_hub_config import load_asset_hub_config


class DictConfig:
    def __init__(self, values=None) -> None:
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


def _config(**overrides) -> DictConfig:
    values = {
        "asset_hub.target_path": "yolov8/weights",
        "asset_hub.cloud_manifest_url": "",
        "asset_hub.request_timeout_sec": 5.0,
        "asset_hub.max_manifest_bytes": 1_048_576,
        "asset_hub.max_manifest_models": 10_000,
        "asset_hub.hash_chunk_bytes": 1_048_576,
        "asset_hub.allowed_extensions": [".pt", ".engine"],
        "asset_hub.core_models": ["yolov8n.pt", "yolov8s.pt"],
    }
    values.update(overrides)
    return DictConfig(values)


class FakeResponse:
    def __init__(self, document, *, content_length=None) -> None:
        self.payload = json.dumps(document).encode("utf-8")
        self.headers = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)
        self.closed = False
        self.status_checked = False

    def raise_for_status(self) -> None:
        self.status_checked = True

    def iter_content(self, chunk_size):
        assert chunk_size > 0
        midpoint = max(1, len(self.payload) // 2)
        yield self.payload[:midpoint]
        yield self.payload[midpoint:]

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("asset_hub.request_timeout_sec", 0),
        ("asset_hub.request_timeout_sec", float("nan")),
        ("asset_hub.request_timeout_sec", True),
        ("asset_hub.max_manifest_bytes", 1.5),
        ("asset_hub.max_manifest_models", "bad"),
        ("asset_hub.hash_chunk_bytes", 0),
        ("asset_hub.core_models", "yolov8n.pt"),
        ("asset_hub.allowed_extensions", ".pt"),
    ],
)
def test_asset_hub_config_rejects_invalid_types_and_limits(key, value) -> None:
    with pytest.raises(ValueError):
        load_asset_hub_config(_config(**{key: value}))


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.test/manifest.json",
        "https://user:pass@example.test/manifest.json",
        "https://example.test/manifest.json#fragment",
        42,
    ],
)
def test_asset_hub_config_rejects_unsafe_manifest_urls(url) -> None:
    with pytest.raises(ValueError):
        load_asset_hub_config(_config(**{"asset_hub.cloud_manifest_url": url}))


def test_inventory_only_hashes_nonempty_regular_supported_files(
    tmp_path,
) -> None:
    weights = tmp_path / "weights"
    weights.mkdir()
    valid = weights / "valid.pt"
    valid.write_bytes(b"model")
    (weights / "empty.pt").touch()
    (weights / "notes.txt").write_text("ignore", encoding="utf-8")
    (weights / "directory.engine").mkdir()

    hub = AssetHub(str(weights), config_manager=_config())
    assert hub.get_local_inventory() == {
        "valid.pt": hashlib.sha256(b"model").hexdigest()
    }


@pytest.mark.parametrize(
    "name",
    [
        "../escape.pt",
        "..\\escape.pt",
        "/absolute.pt",
        "nested/model.pt",
        "model.txt",
        "bad\nname.pt",
    ],
)
def test_manifest_rejects_traversal_and_unsupported_names(tmp_path, name) -> None:
    hub = AssetHub(str(tmp_path), config_manager=_config())
    with pytest.raises(AssetHubError, match="invalid name"):
        hub._iter_manifest_models([{"name": name}])


def test_manifest_rejects_bad_hash_conflicts_and_excess_items(
    tmp_path,
) -> None:
    hub = AssetHub(
        str(tmp_path),
        config_manager=_config(**{"asset_hub.max_manifest_models": 1}),
    )
    with pytest.raises(AssetHubError, match="not SHA-256"):
        hub._iter_manifest_models([{"name": "model.pt", "sha256": "abc123"}])
    with pytest.raises(AssetHubError, match="count limit"):
        hub._iter_manifest_models(["one.pt", "two.pt"])

    hub = AssetHub(str(tmp_path), config_manager=_config())
    first_hash = "a" * 64
    second_hash = "b" * 64
    with pytest.raises(AssetHubError, match="conflicting"):
        hub._iter_manifest_models(
            [
                {"name": "model.pt", "sha256": first_hash},
                {"name": "model.pt", "sha256": second_hash},
            ]
        )


def test_manifest_download_is_bounded_and_response_is_closed(
    tmp_path, monkeypatch
) -> None:
    response = FakeResponse({"models": ["model.pt"]})

    def fake_get(url, *, timeout, stream):
        assert url == "https://example.test/manifest.json"
        assert timeout == 2.0
        assert stream is True
        return response

    monkeypatch.setattr(module.requests, "get", fake_get)
    hub = AssetHub(
        str(tmp_path),
        config_manager=_config(
            **{
                "asset_hub.cloud_manifest_url": ("https://example.test/manifest.json"),
                "asset_hub.request_timeout_sec": 2.0,
                "asset_hub.max_manifest_bytes": 8,
            }
        ),
    )

    with pytest.raises(AssetHubError, match="size limit"):
        hub.check_for_updates()
    assert response.status_checked is True
    assert response.closed is True


def test_check_updates_and_sync_verify_manifest_hash(tmp_path, monkeypatch) -> None:
    weights = tmp_path / "weights"
    weights.mkdir()
    destination = weights / "model.pt"
    destination.write_bytes(b"stale")
    fresh_payload = b"fresh-model"
    fresh_hash = hashlib.sha256(fresh_payload).hexdigest()
    response = FakeResponse({"models": [{"name": "model.pt", "sha256": fresh_hash}]})
    monkeypatch.setattr(
        module.requests,
        "get",
        lambda *_args, **_kwargs: response,
    )

    def fake_yolo(path):
        Path(path).write_bytes(fresh_payload)
        return object()

    monkeypatch.setattr(module, "YOLO", fake_yolo)
    hub = AssetHub(
        str(weights),
        config_manager=_config(
            **{"asset_hub.cloud_manifest_url": ("https://example.test/manifest.json")}
        ),
    )

    assert hub.check_for_updates() == ["model.pt"]
    cwd_before = Path.cwd()
    assert hub.hot_sync(["model.pt"]) == {"model.pt": True}
    assert Path.cwd() == cwd_before
    assert destination.read_bytes() == fresh_payload
    assert list(weights.glob(".model.pt.asset-backup-*")) == []


def test_hash_mismatch_restores_previous_model(tmp_path, monkeypatch) -> None:
    weights = tmp_path / "weights"
    weights.mkdir()
    destination = weights / "model.pt"
    destination.write_bytes(b"previous-model")
    hub = AssetHub(str(weights), config_manager=_config())
    hub._manifest_hashes = {"model.pt": hashlib.sha256(b"expected-model").hexdigest()}

    def fake_yolo(path):
        Path(path).write_bytes(b"wrong-model")
        return object()

    monkeypatch.setattr(module, "YOLO", fake_yolo)
    assert hub.hot_sync(["model.pt"]) == {"model.pt": False}
    assert destination.read_bytes() == b"previous-model"
    assert list(weights.glob(".model.pt.asset-backup-*")) == []


def test_missing_download_artifact_is_failure_and_restores_previous_model(
    tmp_path, monkeypatch
) -> None:
    destination = tmp_path / "model.pt"
    destination.write_bytes(b"previous-model")
    hub = AssetHub(str(tmp_path), config_manager=_config())
    monkeypatch.setattr(module, "YOLO", lambda _path: object())

    assert hub.hot_sync(["model.pt"]) == {"model.pt": False}
    assert destination.read_bytes() == b"previous-model"


def test_invalid_sync_names_are_rejected_without_calling_downloader(
    tmp_path, monkeypatch
) -> None:
    calls = []
    monkeypatch.setattr(module, "YOLO", lambda path: calls.append(path))
    hub = AssetHub(str(tmp_path), config_manager=_config())

    outcomes = hub.hot_sync(["../escape.pt", "nested/model.pt", "model.txt", 123])

    assert outcomes == {
        "../escape.pt": False,
        "nested/model.pt": False,
        "model.txt": False,
        "123": False,
    }
    assert calls == []
    assert not (tmp_path.parent / "escape.pt").exists()


def test_configured_manifest_is_an_allowlist(tmp_path, monkeypatch) -> None:
    response = FakeResponse({"models": ["allowed.pt"]})
    monkeypatch.setattr(
        module.requests,
        "get",
        lambda *_args, **_kwargs: response,
    )
    calls = []
    monkeypatch.setattr(module, "YOLO", lambda path: calls.append(path))
    hub = AssetHub(
        str(tmp_path),
        config_manager=_config(
            **{"asset_hub.cloud_manifest_url": ("https://example.test/manifest.json")}
        ),
    )

    assert hub.hot_sync(["unlisted.pt"]) == {"unlisted.pt": False}
    assert calls == []


def test_sync_lock_serializes_concurrent_download_transactions(
    tmp_path, monkeypatch
) -> None:
    hub = AssetHub(str(tmp_path), config_manager=_config())
    state_lock = threading.Lock()
    active = 0
    max_active = 0

    def fake_yolo(path):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.03)
            Path(path).write_bytes(b"model")
            return object()
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(module, "YOLO", fake_yolo)
    results = []
    threads = [
        threading.Thread(target=lambda name=name: results.append(hub.hot_sync([name])))
        for name in ("one.pt", "two.pt")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2.0)

    assert all(not thread.is_alive() for thread in threads)
    assert max_active == 1
    assert results == [{"one.pt": True}, {"two.pt": True}]


def test_all_shipped_configs_define_asset_hub_resource_limits() -> None:
    root = Path(__file__).resolve().parents[2]
    expected = {
        "max_manifest_bytes": 1_048_576,
        "max_manifest_models": 10_000,
        "hash_chunk_bytes": 1_048_576,
        "allowed_extensions": [".pt", ".engine"],
    }
    for relative in (
        "config.example.yaml",
        "config.yaml",
        "yolov8/config.yaml",
        "yolov8/config/default_config.yaml",
    ):
        payload = yaml.safe_load((root / relative).read_text(encoding="utf-8"))
        section = payload["asset_hub"]
        assert {key: section[key] for key in expected} == expected
