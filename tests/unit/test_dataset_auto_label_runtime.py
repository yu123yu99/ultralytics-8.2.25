from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from yolov8.data.dataset_auto_label_config import DatasetAutoLabelSettings
from yolov8.data.dataset_generation_store import DatasetGenerationStore
from yolov8.utils.data.auto_labeler import AutoLabeler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "config.yaml.stable",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)


class _Tensor:
    def __init__(self, values) -> None:
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class _Boxes:
    def __init__(self, coordinates, classes) -> None:
        self.xywhn = _Tensor(coordinates)
        self.cls = _Tensor(classes)

    def __len__(self) -> int:
        return len(self.cls.values)


class _Model:
    names = {0: "defect", 1: "scratch"}

    def __init__(self, responses=None, on_predict=None) -> None:
        self.responses = responses or {}
        self.on_predict = on_predict
        self.calls: list[tuple[Path, dict]] = []

    def predict(self, path: str, **kwargs):
        source = Path(path)
        self.calls.append((source, kwargs))
        if self.on_predict is not None:
            self.on_predict(source, len(self.calls))
        boxes = self.responses.get(source.name)
        return [SimpleNamespace(boxes=boxes)]


def _cfg(**values) -> dict:
    return {"data_auto_label": values}


def _write_images(root: Path, names: tuple[str, ...]) -> list[Path]:
    paths = []
    for index, name in enumerate(names):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"image-{index}".encode())
        paths.append(path)
    return paths


def test_auto_label_default_model_uses_backend_policy_and_releases(
) -> None:
    state = SimpleNamespace(load_calls=[], released=False)

    class FakeRuntime:
        active_model_path = "policy-model.engine"
        names = {0: "defect"}

        def __init__(self, _cfg) -> None:
            pass

        def load(self, model_path=None) -> None:
            state.load_calls.append(model_path)

        def predict(self, _source, **_kwargs):
            return [SimpleNamespace(boxes=None)]

        def release(self) -> None:
            state.released = True

    labeler = AutoLabeler(None, runtime_factory=FakeRuntime)

    assert state.load_calls == [None]
    assert labeler.model_path == "policy-model.engine"
    assert labeler.model.names == {0: "defect"}
    labeler.close()
    assert state.released is True


def test_auto_label_config_blocks_are_synchronized_and_safe() -> None:
    blocks = [
        yaml.safe_load(path.read_text(encoding="utf-8"))["data_auto_label"]
        for path in CONFIG_PATHS
    ]
    assert all(block == blocks[0] for block in blocks[1:])
    for invalid in ("..", "CON", "bad:name.json", "trailing."):
        with pytest.raises(ValueError, match="safe filename"):
            DatasetAutoLabelSettings.from_config(
                {"data_auto_label": {"manifest_filename": invalid}}
            )


def test_auto_label_preserves_nested_paths_writes_empty_labels_and_reuses(tmp_path) -> None:
    images = tmp_path / "images"
    first, second = _write_images(images, ("site-a/same.jpg", "site-b/same.jpg"))
    boxes = _Boxes([[0.5, 0.5, 0.25, 0.25]], [1])
    model = _Model({first.name: boxes, second.name: boxes})
    output = tmp_path / "labels"
    progress: list[tuple[int, int]] = []
    labeler = AutoLabeler("runtime-model", model=model)

    result = labeler.run_on_folder(
        str(images),
        str(output),
        conf=0.6,
        progress=lambda current, total: progress.append((current, total)),
    )

    assert result["success"] is True
    assert result["processed_images"] == 2
    assert result["labels_written"] == 2
    assert result["detections_written"] == 2
    assert (output / "site-a" / "same.txt").read_text(encoding="utf-8") == (
        "1 0.500000 0.500000 0.250000 0.250000\n"
    )
    assert (output / "site-b" / "same.txt").is_file()
    assert (output / "classes.txt").read_text(encoding="utf-8") == "defect\nscratch\n"
    assert progress == [(1, 2), (2, 2)]
    assert all(call[1]["conf"] == 0.6 for call in model.calls)
    assert all("device" not in call[1] for call in model.calls)
    manifest = json.loads(
        (output / "auto_label_manifest.json").read_text(encoding="utf-8")
    )
    assert len(manifest["artifacts"]) == 3

    reused = labeler.run_on_folder(str(images), str(output), conf=0.6)
    assert reused["success"] is True
    assert reused["status"] == "unchanged"
    assert len(model.calls) == 2


def test_auto_label_creates_empty_label_for_no_detections(tmp_path) -> None:
    images = tmp_path / "images"
    image = _write_images(images, ("empty.jpg",))[0]
    model = _Model({image.name: None})
    output = tmp_path / "labels"

    result = AutoLabeler("runtime-model", model=model).run_on_folder(
        str(images),
        str(output),
    )

    assert result["success"] is True
    assert result["empty_labels"] == 1
    assert (output / "empty.txt").read_bytes() == b""


def test_auto_label_rejects_colliding_stems_and_invalid_predictions(tmp_path) -> None:
    images = tmp_path / "images"
    _write_images(images, ("same.jpg", "same.png"))
    output = tmp_path / "labels"
    collision = AutoLabeler("runtime-model", model=_Model()).run_on_folder(
        str(images),
        str(output),
    )
    assert collision["success"] is False
    assert "colliding" in collision["error"].casefold()
    assert not output.exists()

    images = tmp_path / "invalid_images"
    image = _write_images(images, ("bad.jpg",))[0]
    invalid_boxes = _Boxes([[1.5, 0.5, 0.2, 0.2]], [0])
    invalid = AutoLabeler(
        "runtime-model",
        model=_Model({image.name: invalid_boxes}),
    ).run_on_folder(str(images), str(tmp_path / "invalid_labels"))
    assert invalid["success"] is False
    assert "invalid detection" in invalid["error"].casefold()
    assert not (tmp_path / "invalid_labels").exists()


def test_auto_label_detects_source_mutation_and_cancellation(tmp_path) -> None:
    images = tmp_path / "images"
    first, second = _write_images(images, ("a.jpg", "b.jpg"))

    def mutate(_source: Path, call_count: int) -> None:
        if call_count == 1:
            second.write_bytes(b"changed")

    model = _Model(on_predict=mutate)
    output = tmp_path / "labels"
    changed = AutoLabeler("runtime-model", model=model).run_on_folder(
        str(images),
        str(output),
    )
    assert changed["success"] is False
    assert "changed before commit" in changed["error"].casefold()
    assert not output.exists()

    cancelled_output = tmp_path / "cancelled"
    cancelled = AutoLabeler("runtime-model", model=_Model()).run_on_folder(
        str(images),
        str(cancelled_output),
        should_cancel=lambda: True,
    )
    assert cancelled["success"] is False
    assert "cancelled" in cancelled["error"].casefold()
    assert not cancelled_output.exists()
    assert first.is_file()


def test_auto_label_tamper_requires_overwrite_and_removes_stale_files(tmp_path) -> None:
    images = tmp_path / "images"
    image = _write_images(images, ("sample.jpg",))[0]
    model = _Model({image.name: None})
    output = tmp_path / "labels"
    labeler = AutoLabeler("runtime-model", model=model)
    assert labeler.run_on_folder(str(images), str(output))["success"] is True
    (output / "sample.txt").write_text("tampered", encoding="utf-8")
    (output / "stale.txt").write_text("stale", encoding="utf-8")

    blocked = labeler.run_on_folder(str(images), str(output))
    assert blocked["success"] is False
    assert (output / "sample.txt").read_text(encoding="utf-8") == "tampered"

    repaired = labeler.run_on_folder(str(images), str(output), overwrite=True)
    assert repaired["success"] is True
    assert (output / "sample.txt").read_bytes() == b""
    assert not (output / "stale.txt").exists()


class _FailInstallStore(DatasetGenerationStore):
    @classmethod
    def _replace_with_retry(
        cls,
        source: Path,
        destination: Path,
        *,
        attempts: int,
        delay_seconds: float,
    ) -> None:
        if ".generate_" in source.name and destination.name == "labels":
            raise OSError("injected auto-label install failure")
        super()._replace_with_retry(
            source,
            destination,
            attempts=attempts,
            delay_seconds=delay_seconds,
        )


def test_auto_label_install_failure_restores_existing_output(tmp_path) -> None:
    images = tmp_path / "images"
    image = _write_images(images, ("sample.jpg",))[0]
    output = tmp_path / "labels"
    output.mkdir()
    marker = output / "original.txt"
    marker.write_text("preserve", encoding="utf-8")
    labeler = AutoLabeler(
        "runtime-model",
        model=_Model({image.name: None}),
        store=_FailInstallStore(),
    )

    result = labeler.run_on_folder(str(images), str(output), overwrite=True)

    assert result["success"] is False
    assert "injected auto-label install failure" in result["error"]
    assert marker.read_text(encoding="utf-8") == "preserve"
    assert list(output.iterdir()) == [marker]
