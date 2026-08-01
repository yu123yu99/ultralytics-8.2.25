from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from yolov8.data.active_sampler import ActiveSampler
from yolov8.data.pseudo_labeler import PseudoLabeler
from yolov8.utils.data.active_learning import ActiveLearningSelector
from yolov8.utils.data.annotation_auto_fixer import AnnotationAutoFixer
from yolov8.utils.data.auto_annotation import AutoAnnotation
from yolov8.utils.data.auto_labeler import AutoLabeler


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class EmptyBoxes:
    conf = np.asarray([], dtype=np.float32)

    def __len__(self) -> int:
        return 0

    def __iter__(self):
        return iter(())


class FakeRuntime:
    def __init__(self, config) -> None:
        self.config = config
        self.loaded_paths: list[str | None] = []
        self.predict_calls: list[tuple[object, dict[str, object]]] = []
        self.active_model_path: str | None = None
        self.released = False

    def load(self, model_path: str | None = None) -> None:
        self.loaded_paths.append(model_path)
        self.active_model_path = model_path or "policy-selected.engine"

    def predict(self, source=None, **kwargs):
        self.predict_calls.append((source, kwargs))
        return [SimpleNamespace(boxes=EmptyBoxes(), names={})]

    def release(self) -> None:
        self.released = True


def _runtime_factory(instances: list[FakeRuntime]):
    def factory(config):
        runtime = FakeRuntime(config)
        instances.append(runtime)
        return runtime

    return factory


def _write_image(path: Path) -> None:
    image = np.full((24, 24, 3), 96, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_active_sampler_uses_policy_runtime_and_releases_it(tmp_path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "sample.jpg")
    runtimes: list[FakeRuntime] = []
    sampler = ActiveSampler(
        str(images),
        cfg=DictConfig(),
        runtime_factory=_runtime_factory(runtimes),
    )

    result = sampler.uncertainty_sampling(budget=1)

    assert result["status"] == "ok"
    assert result["model_path"] == "policy-selected.engine"
    assert runtimes[0].loaded_paths == [None]
    assert "device" not in runtimes[0].predict_calls[0][1]
    sampler.close()
    assert runtimes[0].released is True


def test_active_learning_selector_preserves_explicit_model_override(
    tmp_path,
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "sample.jpg")
    runtimes: list[FakeRuntime] = []
    selector = ActiveLearningSelector(
        "teacher.pt",
        cfg=DictConfig(),
        runtime_factory=_runtime_factory(runtimes),
    )
    selector.initialize_pool(str(images))

    selected = selector.select_samples(1, strategy="uncertainty")

    assert len(selected) == 1
    assert runtimes[0].loaded_paths == ["teacher.pt"]
    assert "device" in runtimes[0].predict_calls[0][1]
    selector.close()
    assert runtimes[0].released is True


def test_pseudo_labeler_uses_policy_runtime_and_releases_it(tmp_path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "sample.jpg")
    runtimes: list[FakeRuntime] = []
    labeler = PseudoLabeler(
        cfg=DictConfig(),
        runtime_factory=_runtime_factory(runtimes),
    )

    result = labeler.generate_yolo_labels(
        str(images),
        str(tmp_path / "labels"),
    )

    assert result["empty_or_filtered"] == 1
    assert runtimes[0].loaded_paths == [None]
    assert "device" not in runtimes[0].predict_calls[0][1]
    labeler.close()
    assert runtimes[0].released is True


def test_auto_annotation_loads_policy_lazily_and_fixer_does_not_load_model(
    tmp_path,
) -> None:
    image = tmp_path / "sample.jpg"
    label = tmp_path / "sample.txt"
    _write_image(image)
    runtimes: list[FakeRuntime] = []
    annotator = AutoAnnotation(
        cfg=DictConfig({"prediction.conf": 0.42}),
        runtime_factory=_runtime_factory(runtimes),
    )

    assert runtimes == []
    result = annotator.annotate_image(str(image), save_path=str(label))

    assert result is not None
    assert label.is_file()
    assert annotator.confidence_threshold == 0.42
    assert runtimes[0].loaded_paths == [None]
    annotator.close()
    assert runtimes[0].released is True

    fixer = AnnotationAutoFixer(model_path="unused.pt", backup=False)
    assert fixer.model is None


def test_auto_labeler_releases_runtime_after_load_failure() -> None:
    instances: list[object] = []

    class FailingRuntime:
        def __init__(self, _config) -> None:
            self.released = False
            instances.append(self)

        def load(self, _model_path=None) -> None:
            raise RuntimeError("injected load failure")

        def release(self) -> None:
            self.released = True

    with pytest.raises(RuntimeError, match="injected load failure"):
        AutoLabeler(
            None,
            cfg=DictConfig(),
            runtime_factory=FailingRuntime,
        )

    assert len(instances) == 1
    assert instances[0].released is True
