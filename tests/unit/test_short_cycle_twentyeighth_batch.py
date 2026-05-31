from __future__ import annotations

import hashlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class TestLogger:
    def __init__(self) -> None:
        self.debug_messages: list[str] = []
        self.error_messages: list[str] = []
        self.info_messages: list[str] = []
        self.warning_messages: list[str] = []

    def debug(self, message, *args, **_kwargs) -> None:
        self.debug_messages.append(
            str(message) % args if args else str(message)
        )

    def error(self, message, *args, **_kwargs) -> None:
        self.error_messages.append(
            str(message) % args if args else str(message)
        )

    def info(self, message, *args, **_kwargs) -> None:
        self.info_messages.append(
            str(message) % args if args else str(message)
        )

    def warning(self, message, *args, **_kwargs) -> None:
        self.warning_messages.append(
            str(message) % args if args else str(message)
        )


def _cache_key(image_hash: str, prompt: str) -> str:
    return f"{image_hash}_{hashlib.md5(prompt.encode()).hexdigest()}"


def _install_database(monkeypatch, upserts: list[tuple[str, str]]) -> None:
    module = ModuleType("yolov8.utils.database")
    module.db_manager = SimpleNamespace(
        query_semantic_cache=lambda _key: None,
        upsert_semantic_cache=lambda key, value: upserts.append((key, value)),
    )
    monkeypatch.setitem(sys.modules, "yolov8.utils.database", module)


def test_vlm_manager_degrades_bad_l1_cache_pop_failures(monkeypatch):
    from yolov8.vlm.vlm_manager import VLMManager

    class Backend:
        def __init__(self) -> None:
            self.calls = 0

        def analyze_image(self, image_path: str, prompt: str) -> str:
            self.calls += 1
            return f"fresh:{image_path}:{prompt}"

    class PopRaisesDict(dict):
        def pop(self, key, default=None):
            raise RuntimeError(f"locked:{key}")

    upserts: list[tuple[str, str]] = []
    _install_database(monkeypatch, upserts)
    backend = Backend()
    logger = TestLogger()
    key = _cache_key("image-hash", "inspect")

    manager = object.__new__(VLMManager)
    manager.backend = backend
    manager.config = {"semantic_cache_max_entries": 5}
    manager.logger = logger
    manager.semantic_cache = PopRaisesDict({key: {"bad": "cache"}})
    manager.shm_buffer = SimpleNamespace(buffer=None, lock=nullcontext())
    manager._get_image_hash = lambda _path: "image-hash"

    result = manager.analyze("frame.jpg", "inspect")

    assert result == "fresh:frame.jpg:inspect"
    assert backend.calls == 1
    assert manager.semantic_cache[key] == result
    assert upserts == [(key, result)]
    assert any("locked:" in message for message in logger.debug_messages)


def test_vlm_report_coerces_structured_backend_payload() -> None:
    from yolov8.vlm.vlm_manager import VLMManager

    class Backend:
        def __init__(self) -> None:
            self.calls: list[tuple[list[str], dict[str, object]]] = []

        def generate_report(self, images, context):
            self.calls.append((images, context))
            return {
                "site": context["site"],
                "images": images,
                "status": "ok",
            }

    backend = Backend()
    manager = object.__new__(VLMManager)
    manager.backend = backend

    result = manager.generate_report([Path("frame.jpg")], {"site": "line-a"})

    assert json.loads(result) == {
        "site": "line-a",
        "images": ["frame.jpg"],
        "status": "ok",
    }
    assert backend.calls == [(["frame.jpg"], {"site": "line-a"})]


def test_dataset_purity_validator_normalizes_config_and_disabled_orphans(
    tmp_path,
) -> None:
    from yolov8.data.dataset_validator import DatasetPurityValidator

    root = tmp_path / "dataset"
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    (images / "frame.JPG").write_bytes(b"x" * 1024)
    (images / "orphan.PNG").write_bytes(b"x" * 1024)
    (labels / "frame.txt").write_text(
        "79 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )
    (labels / "label_without_image.txt").write_text(
        "0 0.5 0.5 0.1 0.1\n",
        encoding="utf-8",
    )

    validator = DatasetPurityValidator(
        cfg=DictConfig(
            {
                "data_pipeline.dataset_validation.check_label_bounds": "yes",
                "data_pipeline.dataset_validation.check_orphan_files": "false",
                "data_pipeline.dataset_validation.image_extensions": "jpg,png",
                "data.num_classes": "bad",
            }
        )
    )

    report = validator.validate_strict(str(root), num_classes="bad")

    assert validator._check_bounds is True
    assert validator._check_orphans is False
    assert validator._img_exts == frozenset({".jpg", ".png"})
    assert validator._num_classes == 80
    assert report["total_images"] == 2
    assert report["total_labels"] == 2
    assert report["error_count"] == 0
    assert report["warning_count"] == 0
    assert report["orphan_images"] == 0
    assert report["orphan_labels"] == 0
