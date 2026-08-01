from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from yolov8.data.active_sampler import ActiveSampler
from yolov8.data.data_flywheel import DataFlywheel, FlywheelReport
from yolov8.utils.ai.active_learning_config import ActiveLearningSettings
from yolov8.utils.ai.active_learning_system import (
    ActiveLearningSystem,
    Sample,
    SamplingStrategy,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class Boxes:
    def __init__(self, confidences: list[float]) -> None:
        self.conf = np.asarray(confidences, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.conf)


class DetectionModel:
    def __init__(
        self,
        predictions: dict[str, list[float] | Exception],
    ) -> None:
        self.predictions = predictions
        self.calls: list[tuple[str, dict[str, object]]] = []

    def predict(self, image_path: str, **kwargs):
        self.calls.append((image_path, kwargs))
        value = self.predictions[Path(image_path).name]
        if isinstance(value, Exception):
            raise value
        return [SimpleNamespace(boxes=Boxes(value))]


def _image(path: Path, value: int) -> None:
    image = np.full((24, 24, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_active_learning_configuration_is_synchronized_and_validated() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(document["active_learning"])

    assert all(section == sections[0] for section in sections[1:])
    settings = ActiveLearningSettings.from_config(DictConfig())
    assert settings.normalized_hybrid_weights == pytest.approx((0.6, 0.4))
    assert settings.commit_retry_attempts == 5
    assert settings.commit_retry_delay_seconds == pytest.approx(0.1)

    with pytest.raises(ValueError, match="conf_low"):
        ActiveLearningSettings.from_config(
            DictConfig(
                {
                    "active_learning.conf_low": 0.9,
                    "active_learning.conf_high": 0.1,
                }
            )
        )


@pytest.mark.parametrize("value", [0, 1.5, True, float("nan")])
def test_active_learning_rejects_invalid_commit_retry_attempts(
    value: object,
) -> None:
    with pytest.raises(ValueError):
        ActiveLearningSettings.from_config(
            DictConfig({"active_learning.commit.retry_attempts": value})
        )


@pytest.mark.parametrize("value", [-0.1, True, float("inf"), float("nan")])
def test_active_learning_rejects_invalid_commit_retry_delay(
    value: object,
) -> None:
    with pytest.raises(ValueError):
        ActiveLearningSettings.from_config(
            DictConfig({"active_learning.commit.retry_delay_seconds": value})
        )


def test_uncertainty_sampling_uses_detector_entropy_and_reports_partial_coverage(
    tmp_path,
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        (images / name).write_bytes(b"candidate")
    model = DetectionModel(
        {
            "a.jpg": [0.5],
            "b.jpg": [0.9],
            "c.jpg": RuntimeError("predict failed"),
        }
    )

    result = ActiveSampler(str(images), cfg=DictConfig(), model=model).uncertainty_sampling(
        budget=3
    )

    assert [Path(path).name for path in result["sampled_paths"]] == [
        "a.jpg",
        "b.jpg",
    ]
    assert result["scores"][0] == pytest.approx(1.0)
    assert 0.0 < result["scores"][1] < result["scores"][0]
    assert result["status"] == "partial"
    assert result["evaluated_count"] == 2
    assert result["failed_count"] == 1
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["failures"][0]["path"].endswith("c.jpg")
    assert all(call[1]["conf"] == pytest.approx(0.001) for call in model.calls)


def test_uncertainty_sampling_honors_cancellation_between_images(
    tmp_path,
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        (images / name).write_bytes(b"candidate")
    state = {"stop": False}

    class CancellingModel(DetectionModel):
        def predict(self, image_path: str, **kwargs):
            result = super().predict(image_path, **kwargs)
            state["stop"] = True
            return result

    model = CancellingModel(
        {name: [0.5] for name in ("a.jpg", "b.jpg", "c.jpg")}
    )

    result = ActiveSampler(
        str(images),
        cfg=DictConfig(),
        model=model,
    ).uncertainty_sampling(
        budget=3,
        should_cancel=lambda: state["stop"],
    )

    assert len(model.calls) == 1
    assert result["evaluated_count"] == 1


def test_missing_model_never_fabricates_random_samples(tmp_path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    (images / "a.jpg").write_bytes(b"candidate")

    result = ActiveSampler(
        str(images),
        cfg=DictConfig({"model.path": str(tmp_path / "missing.pt")}),
    ).uncertainty_sampling(budget=1)

    assert result["status"] == "failed"
    assert result["sampled_paths"] == []
    assert result["scores"] == []
    assert result["coverage"] == 0.0
    assert result["failures"] == [
        {
            "stage": "model_load",
            "error": f"模型文件不存在: {tmp_path / 'missing.pt'}",
        }
    ]


def test_diversity_sampling_is_deterministic_and_excludes_corrupt_images(
    tmp_path,
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    for index, value in enumerate((16, 96, 224)):
        _image(images / f"{index}.jpg", value)
    (images / "broken.jpg").write_bytes(b"not-an-image")

    first = ActiveSampler(str(images), cfg=DictConfig()).diversity_sampling(
        budget=3
    )
    second = ActiveSampler(str(images), cfg=DictConfig()).diversity_sampling(
        budget=3
    )

    assert first["sampled_paths"] == second["sampled_paths"]
    assert len(first["sampled_paths"]) == 3
    assert first["status"] == "partial"
    assert first["evaluated_count"] == 3
    assert first["failed_count"] == 1
    assert first["coverage"] == pytest.approx(0.75)
    assert all(0.0 <= score <= 1.0 for score in first["diversity_scores"])
    assert first["failures"][0]["path"].endswith("broken.jpg")


def test_hybrid_sampling_fills_budget_without_duplicates_and_is_reproducible(
    tmp_path,
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    predictions: dict[str, list[float] | Exception] = {}
    for index, value in enumerate((8, 64, 128, 192, 248)):
        name = f"{index}.jpg"
        _image(images / name, value)
        predictions[name] = [0.2 + index * 0.15]

    first = ActiveSampler(
        str(images),
        cfg=DictConfig(),
        model=DetectionModel(predictions),
    ).hybrid_sampling(budget=4)
    second = ActiveSampler(
        str(images),
        cfg=DictConfig(),
        model=DetectionModel(predictions),
    ).hybrid_sampling(budget=4)

    assert first["status"] == "ok"
    assert len(first["sampled_paths"]) == 4
    assert len(set(first["sampled_paths"])) == 4
    assert first["sampled_paths"] == second["sampled_paths"]
    assert first["weights"] == pytest.approx(
        {"uncertainty": 0.6, "diversity": 0.4}
    )
    assert all(
        {"uncertainty", "diversity", "selection_score"} <= evidence.keys()
        for evidence in first["evidence"]
    )


def test_data_flywheel_records_native_hybrid_sampling_evidence(
    monkeypatch,
    tmp_path,
) -> None:
    candidates = tmp_path / "candidates"
    candidates.mkdir()
    selected = candidates / "selected.jpg"
    selected.write_bytes(b"candidate")
    calls: list[dict[str, object]] = []
    closed: list[bool] = []
    module = ModuleType("yolov8.data.active_sampler")

    class FakeActiveSampler:
        def __init__(self, images_dir, cfg=None) -> None:
            assert images_dir == str(candidates)
            assert cfg is not None

        def hybrid_sampling(self, **kwargs):
            calls.append(kwargs)
            return {
                "sampled_paths": [str(selected)],
                "strategy": "hybrid",
                "status": "partial",
                "total_candidates": 2,
                "evaluated_count": 1,
                "failed_count": 1,
                "coverage": 0.5,
                "evidence": [{"path": str(selected), "selection_score": 0.8}],
                "failures": [
                    {
                        "path": str(candidates / "failed.jpg"),
                        "stage": "prediction",
                        "error": "failed",
                    }
                ],
            }

        def close(self) -> None:
            closed.append(True)

    module.ActiveSampler = FakeActiveSampler
    monkeypatch.setitem(sys.modules, "yolov8.data.active_sampler", module)
    flywheel = DataFlywheel(
        DictConfig(
            {
                "active_learning.budget": 2,
                "paths.runs_dir": str(tmp_path / "runs"),
            }
        )
    )
    report = FlywheelReport()

    paths = flywheel._step1_mine(
        str(candidates),
        None,
        "hybrid",
        report,
    )

    assert paths == [str(selected)]
    assert calls == [
        {
            "labeled_images_dir": None,
            "budget": 2,
            "conf_low": 0.25,
            "conf_high": 0.6,
        }
    ]
    assert closed == [True]
    assert report.sampling_status == "partial"
    assert report.sampling_evaluated == 1
    assert report.sampling_failed == 1
    assert report.sampling_coverage == pytest.approx(0.5)
    assert report.sampling_evidence[0]["selection_score"] == pytest.approx(0.8)
    assert report.errors == [
        f"step1_prediction ({candidates / 'failed.jpg'}): failed"
    ]


def test_active_learning_system_keeps_failed_labels_in_unlabeled_pool() -> None:
    def adapter(_model, _path, _device):
        return np.asarray([0.5, 0.5], dtype=np.float32)

    system = ActiveLearningSystem(
        model=object(),
        initial_labeled_data=[],
        unlabeled_pool=["a.jpg", "b.jpg"],
        strategy=SamplingStrategy.UNCERTAINTY,
        budget_per_round=2,
        prediction_adapter=adapter,
    )

    report = system.run_active_learning_round(
        labeling_func=lambda path: 1 if path == "a.jpg" else None,
        retrain=False,
    )

    assert report["status"] == "completed"
    assert report["labeled"] == 1
    assert system.unlabeled_pool == ["b.jpg"]
    assert system.current_round == 1
    assert [record["image_path"] for record in system.labeling_history] == [
        "a.jpg"
    ]


def test_active_learning_system_supports_detector_evidence_and_no_detection() -> None:
    system = ActiveLearningSystem(
        model=DetectionModel({"a.jpg": [0.5], "b.jpg": []}),
        initial_labeled_data=[],
        unlabeled_pool=["a.jpg", "b.jpg"],
        budget_per_round=2,
    )

    samples = system.compute_uncertainty(
        [Sample("a.jpg"), Sample("b.jpg")]
    )

    assert samples[0].metadata["task"] == "detection"
    assert samples[0].uncertainty == pytest.approx(1.0)
    assert samples[1].metadata["detection_count"] == 0
    assert samples[1].uncertainty == pytest.approx(0.5)


def test_diverse_selection_keeps_feature_to_sample_mapping() -> None:
    system = ActiveLearningSystem(
        model=object(),
        initial_labeled_data=[],
        unlabeled_pool=[],
        strategy=SamplingStrategy.DIVERSE,
        budget_per_round=2,
    )
    samples = [
        Sample("missing.jpg"),
        Sample("x.jpg", features=np.asarray([1.0, 0.0])),
        Sample("y.jpg", features=np.asarray([0.0, 1.0])),
    ]

    selected = system.select_samples(samples)

    assert {sample.image_path for sample in selected} == {"x.jpg", "y.jpg"}


def test_dataset_update_failure_is_transactional() -> None:
    def adapter(_model, _path, _device):
        return np.asarray([0.5, 0.5], dtype=np.float32)

    system = ActiveLearningSystem(
        model=object(),
        initial_labeled_data=[],
        unlabeled_pool=["a.jpg"],
        budget_per_round=1,
        prediction_adapter=adapter,
        dataset_update_callback=lambda _samples: False,
    )

    with pytest.raises(RuntimeError, match="拒绝"):
        system.run_active_learning_round(
            labeling_func=lambda _path: 1,
            retrain=False,
        )

    assert system.unlabeled_pool == ["a.jpg"]
    assert system.current_round == 0
    assert system.labeling_history == []


def test_active_learning_history_is_json_safe_and_atomic(tmp_path) -> None:
    system = ActiveLearningSystem(
        model=object(),
        initial_labeled_data=[],
        unlabeled_pool=[],
        budget_per_round=1,
    )
    system.add_to_labeled_pool(
        [Sample("a.jpg", label=np.int64(2))],
        round_id=1,
    )
    target = tmp_path / "nested" / "history.json"

    system.save_history(str(target))

    assert json.loads(target.read_text(encoding="utf-8")) == [
        {
            "round": 1,
            "image_path": "a.jpg",
            "label": 2,
            "uncertainty": 0.0,
            "confidence": 0.0,
        }
    ]


def test_selector_resets_pool_and_matches_nested_labels_by_relative_path(
    tmp_path,
) -> None:
    from yolov8.utils.data.active_learning import ActiveLearningSelector

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    (images / "left").mkdir(parents=True)
    (images / "right").mkdir(parents=True)
    (labels / "left").mkdir(parents=True)
    _image(images / "left" / "same.jpg", 32)
    _image(images / "right" / "same.jpg", 224)
    (labels / "left" / "same.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )
    selector = ActiveLearningSelector(str(tmp_path / "missing.pt"))

    selector.initialize_pool(str(images), str(labels))
    selector.initialize_pool(str(images), str(labels))

    assert selector.labeled_samples == [str(images / "left" / "same.jpg")]
    assert selector.unlabeled_pool == [str(images / "right" / "same.jpg")]


def test_selector_diversity_does_not_require_detection_model(tmp_path) -> None:
    from yolov8.utils.data.active_learning import ActiveLearningSelector

    images = tmp_path / "images"
    images.mkdir()
    _image(images / "a.jpg", 16)
    _image(images / "b.jpg", 224)
    selector = ActiveLearningSelector(str(tmp_path / "missing.pt"))
    selector.initialize_pool(str(images))

    selected = selector.select_samples(2, strategy="diversity")

    assert len(selected) == 2
    assert selector.model is None
    assert all(sample.metadata["strategy"] == "diversity" for sample in selected)


def test_selector_uncertainty_exposes_model_load_failure(tmp_path) -> None:
    from yolov8.utils.data.active_learning import ActiveLearningSelector

    images = tmp_path / "images"
    images.mkdir()
    _image(images / "a.jpg", 64)
    selector = ActiveLearningSelector(str(tmp_path / "missing.pt"))
    selector.initialize_pool(str(images))

    with pytest.raises(FileNotFoundError, match="模型文件不存在"):
        selector.select_samples(1, strategy="uncertainty")


def test_selector_hybrid_and_report_keep_all_score_evidence(tmp_path) -> None:
    from yolov8.utils.data.active_learning import ActiveLearningSelector

    images = tmp_path / "images"
    images.mkdir()
    predictions: dict[str, list[float] | Exception] = {}
    for index, value in enumerate((24, 128, 232)):
        name = f"{index}.jpg"
        _image(images / name, value)
        predictions[name] = [0.35 + index * 0.1]
    selector = ActiveLearningSelector(
        str(tmp_path / "unused.pt"),
        model=DetectionModel(predictions),
    )
    selector.initialize_pool(str(images))

    selected = selector.select_samples(2, strategy="hybrid")
    report = tmp_path / "reports" / "selection.json"
    selector.export_selection_report(selected, str(report))
    payload = json.loads(report.read_text(encoding="utf-8"))

    assert len(selected) == 2
    assert all(0.0 <= sample.score <= 1.0 for sample in selected)
    assert all(
        {"uncertainty", "diversity", "representativeness"}
        <= set(payload["samples"][index])
        for index in range(2)
    )
    assert payload["num_selected"] == 2
    assert payload["failures"] == []


def test_active_learning_round_uses_retrain_callback_with_committed_samples() -> None:
    callback_calls: list[list[str]] = []

    def adapter(_model, _path, _device):
        return np.asarray([0.5, 0.5], dtype=np.float32)

    def retrain_callback(_model, _data, samples):
        callback_calls.append([sample.image_path for sample in samples])
        return {"job_id": "job-1"}

    system = ActiveLearningSystem(
        model=object(),
        initial_labeled_data=None,
        unlabeled_pool=["a.jpg"],
        budget_per_round=1,
        prediction_adapter=adapter,
        retrain_callback=retrain_callback,
    )

    report = system.run_active_learning_round(
        labeling_func=lambda _path: 3,
        retrain=True,
    )

    assert report["status"] == "completed"
    assert report["retrained"] is True
    assert callback_calls == [["a.jpg"]]


def test_pseudo_labeler_preserves_nested_paths_for_duplicate_stems(
    monkeypatch,
    tmp_path,
) -> None:
    from yolov8.data import pseudo_labeler as module

    class Scalar:
        def __init__(self, value: float) -> None:
            self.value = value

        def item(self) -> float:
            return self.value

    class Coordinates:
        def cpu(self):
            return self

        def numpy(self):
            return np.asarray([20.0, 20.0, 80.0, 80.0])

    class Box:
        conf = Scalar(0.99)
        cls = Scalar(0)
        xyxy = [Coordinates()]

    class ResultBoxes:
        def __len__(self) -> int:
            return 1

        def __getitem__(self, _index):
            return Box()

    class Model:
        def __call__(self, _image, **_kwargs):
            return [SimpleNamespace(boxes=ResultBoxes())]

    monkeypatch.setattr(
        module.cv2,
        "imread",
        lambda _path: np.zeros((100, 100, 3), dtype=np.uint8),
    )
    images = tmp_path / "images"
    (images / "left").mkdir(parents=True)
    (images / "right").mkdir(parents=True)
    (images / "left" / "same.jpg").write_bytes(b"left")
    (images / "right" / "same.jpg").write_bytes(b"right")
    labels = tmp_path / "labels"
    labeler = object.__new__(module.PseudoLabeler)
    labeler.model = Model()

    result = labeler.generate_yolo_labels(str(images), str(labels))

    assert result["success"] == 2
    assert (labels / "left" / "same.txt").is_file()
    assert (labels / "right" / "same.txt").is_file()


def test_pseudo_labeler_honors_cancellation_after_current_inference(
    monkeypatch,
    tmp_path,
) -> None:
    from yolov8.data import pseudo_labeler as module

    state = {"stop": False}

    class Model:
        calls = 0

        def __call__(self, _image, **_kwargs):
            self.calls += 1
            state["stop"] = True
            return []

    monkeypatch.setattr(
        module.cv2,
        "imread",
        lambda _path: np.zeros((32, 32, 3), dtype=np.uint8),
    )
    images = tmp_path / "images"
    images.mkdir()
    for name in ("a.jpg", "b.jpg"):
        (images / name).write_bytes(b"candidate")
    labeler = object.__new__(module.PseudoLabeler)
    labeler.model = Model()

    result = labeler.generate_yolo_labels(
        str(images),
        str(tmp_path / "labels"),
        should_cancel=lambda: state["stop"],
    )

    assert labeler.model.calls == 1
    assert result["cancelled"] is True
    assert result["success"] == 0


def test_flywheel_stages_commits_and_cleans_nested_duplicate_names(
    monkeypatch,
    tmp_path,
) -> None:
    candidates = tmp_path / "candidates"
    (candidates / "left").mkdir(parents=True)
    (candidates / "right").mkdir(parents=True)
    left = candidates / "left" / "same.jpg"
    right = candidates / "right" / "same.jpg"
    left.write_bytes(b"left")
    right.write_bytes(b"right")

    pseudo_module = ModuleType("yolov8.data.pseudo_labeler")
    pseudo_closed: list[bool] = []

    class FakePseudoLabeler:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def generate_yolo_labels(
            self,
            unlabeled_dir,
            output_labels_dir,
            **_kwargs,
        ) -> None:
            image_root = Path(unlabeled_dir)
            output_root = Path(output_labels_dir)
            for image_path in image_root.rglob("*.jpg"):
                relative = image_path.relative_to(image_root).with_suffix(".txt")
                label = output_root / relative
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text(
                    "0 0.5 0.5 0.2 0.2\n",
                    encoding="utf-8",
                )

        def close(self) -> None:
            pseudo_closed.append(True)

    pseudo_module.PseudoLabeler = FakePseudoLabeler
    monkeypatch.setitem(sys.modules, "yolov8.data.pseudo_labeler", pseudo_module)

    validator_module = ModuleType("yolov8.data.dataset_validator")

    class FakeValidator:
        def __init__(self, _cfg=None) -> None:
            pass

        def validate_label_file(self, _path):
            return []

    validator_module.DatasetPurityValidator = FakeValidator
    monkeypatch.setitem(
        sys.modules,
        "yolov8.data.dataset_validator",
        validator_module,
    )
    flywheel = DataFlywheel(
        DictConfig({"paths.runs_dir": str(tmp_path / "runs")})
    )
    report = FlywheelReport()

    verified = flywheel._step2_label_and_verify(
        [str(left), str(right)],
        report,
        source_root=str(candidates),
    )
    staging_dirs = list(flywheel._staging_dirs)
    output = tmp_path / "curated"
    try:
        flywheel._step3_validate_and_commit(
            verified,
            str(output),
            report,
        )
    finally:
        flywheel._cleanup_staging_dirs()

    assert report.pseudo_labeled == 2
    assert pseudo_closed == [True]
    assert report.passed_validation == 2
    assert (output / "images" / "left" / "same.jpg").read_bytes() == b"left"
    assert (output / "images" / "right" / "same.jpg").read_bytes() == b"right"
    assert (output / "labels" / "left" / "same.txt").is_file()
    assert (output / "labels" / "right" / "same.txt").is_file()
    assert staging_dirs
    assert all(not path.exists() for path in staging_dirs)
    assert flywheel._staging_dirs == set()


def test_flywheel_commit_refuses_to_overwrite_existing_pair(
    monkeypatch,
    tmp_path,
) -> None:
    validator_module = ModuleType("yolov8.data.dataset_validator")

    class FakeValidator:
        def __init__(self, _cfg=None) -> None:
            pass

        def validate_label_file(self, _path):
            return []

    validator_module.DatasetPurityValidator = FakeValidator
    monkeypatch.setitem(
        sys.modules,
        "yolov8.data.dataset_validator",
        validator_module,
    )
    image = tmp_path / "source.jpg"
    label = tmp_path / "source.txt"
    image.write_bytes(b"new-image")
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    output = tmp_path / "curated"
    (output / "images").mkdir(parents=True)
    (output / "labels").mkdir(parents=True)
    (output / "images" / "source.jpg").write_bytes(b"existing-image")
    (output / "labels" / "source.txt").write_text(
        "existing-label\n",
        encoding="utf-8",
    )
    flywheel = DataFlywheel(
        DictConfig({"paths.runs_dir": str(tmp_path / "runs")})
    )
    report = FlywheelReport()

    flywheel._step3_validate_and_commit(
        [{"image_path": str(image), "label_path": str(label)}],
        str(output),
        report,
    )

    assert report.passed_validation == 0
    assert report.failed_validation == 1
    assert report.errors
    assert (output / "images" / "source.jpg").read_bytes() == b"existing-image"
    assert (
        output / "labels" / "source.txt"
    ).read_text(encoding="utf-8") == "existing-label\n"


def test_flywheel_pair_commit_retries_transient_label_conflict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from yolov8.data import data_flywheel as module

    image_source = tmp_path / "source.jpg"
    label_source = tmp_path / "source.txt"
    image_destination = tmp_path / "output" / "images" / "source.jpg"
    label_destination = tmp_path / "output" / "labels" / "source.txt"
    image_source.write_bytes(b"new-image")
    label_source.write_bytes(b"new-label")
    flywheel = module.DataFlywheel(
        DictConfig(
            {
                "active_learning.commit.retry_attempts": 2,
                "active_learning.commit.retry_delay_seconds": 0,
            }
        )
    )
    real_replace = module.os.replace
    attempts = 0

    def transient_replace(source: object, destination: object) -> None:
        nonlocal attempts
        if Path(destination) == label_destination:
            attempts += 1
            if attempts == 1:
                raise PermissionError("simulated transient label conflict")
        real_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", transient_replace)

    flywheel._commit_sample_pair(
        image_source,
        label_source,
        image_destination,
        label_destination,
    )

    assert attempts == 2
    assert image_destination.read_bytes() == b"new-image"
    assert label_destination.read_bytes() == b"new-label"
    assert not list((tmp_path / "output").rglob("*.tmp"))


def test_flywheel_pair_commit_preserves_backups_when_rollback_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from yolov8.data import data_flywheel as module

    image_source = tmp_path / "source.jpg"
    label_source = tmp_path / "source.txt"
    image_destination = tmp_path / "output" / "images" / "source.jpg"
    label_destination = tmp_path / "output" / "labels" / "source.txt"
    image_source.write_bytes(b"new-image")
    label_source.write_bytes(b"new-label")
    image_destination.parent.mkdir(parents=True)
    label_destination.parent.mkdir(parents=True)
    image_destination.write_bytes(b"old-image")
    label_destination.write_bytes(b"old-label")
    flywheel = module.DataFlywheel(
        DictConfig(
            {
                "active_learning.commit.allow_overwrite": True,
                "active_learning.commit.retry_attempts": 2,
                "active_learning.commit.retry_delay_seconds": 0,
            }
        )
    )
    real_replace = module.os.replace
    restore_attempts = 0

    def fail_commit_and_restore(source: object, destination: object) -> None:
        nonlocal restore_attempts
        source_path = Path(source)
        destination_path = Path(destination)
        payload = source_path.read_bytes()
        if destination_path == label_destination and payload == b"new-label":
            raise OSError("simulated label commit failure")
        if destination_path == image_destination and payload == b"old-image":
            restore_attempts += 1
            raise PermissionError("simulated persistent rollback conflict")
        real_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", fail_commit_and_restore)

    with pytest.raises(RuntimeError, match="recovery files preserved"):
        flywheel._commit_sample_pair(
            image_source,
            label_source,
            image_destination,
            label_destination,
        )

    recovery_files = list((tmp_path / "output").rglob("*.tmp"))
    assert restore_attempts == 2
    assert image_destination.read_bytes() == b"new-image"
    assert label_destination.read_bytes() == b"old-label"
    assert {path.read_bytes() for path in recovery_files} == {
        b"old-image",
        b"old-label",
    }
    for recovery_file in recovery_files:
        recovery_file.unlink()
