from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from yolov8.optimization import backend_acceptance as acceptance_module
from yolov8.commands.benchmark_backends import _parse_artifacts
from yolov8.optimization.backend_acceptance import (
    MultiBackendAcceptanceRunner,
    _match_detections,
)
from yolov8.optimization.backend_acceptance_config import (
    BackendAcceptanceSettings,
)
from yolov8.utils.system.model_artifact_contract import ModelArtifactContract


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)


def _settings(**overrides) -> BackendAcceptanceSettings:
    values = {
        "benchmark_runs": 2,
        "warmup_runs": 1,
        "imgsz": 64,
        "conf": 0.25,
        "iou": 0.7,
        "reference_backend": "pytorch",
        "devices": {"pytorch": "cpu", "onnx": "cpu"},
        "maximum_images": 4,
        "image_selection_strategy": "evenly_spaced",
        "rectangular_inference": False,
        "parity_confidence_margin": 0.02,
        "strict_class_counts": True,
        "minimum_match_ratio": 1.0,
        "minimum_box_iou": 0.8,
        "maximum_confidence_delta": 0.1,
        "measure_gpu_memory": False,
        "isolate_model_cache": True,
        "clear_cuda_cache_between_backends": True,
    }
    values.update(overrides)
    return BackendAcceptanceSettings(**values)


def _detection(
    class_id: int,
    confidence: float,
    box: tuple[float, float, float, float],
):
    return SimpleNamespace(
        class_id=class_id,
        confidence=confidence,
        x1=box[0],
        y1=box[1],
        x2=box[2],
        y2=box[3],
    )


class _FakeEngine:
    def __init__(self, outputs, releases, predict_calls, load_calls):
        self.outputs = outputs
        self.releases = releases
        self.predict_calls = predict_calls
        self.load_calls = load_calls
        self.artifact = None

    def load_model(self, path, *, runtime_device=None):
        self.artifact = Path(path).suffix.casefold()
        self.load_calls.append((self.artifact, runtime_device))

    def predict(self, source, **kwargs):
        self.predict_calls.append(kwargs)
        return SimpleNamespace(
            detections=self.outputs[(self.artifact, Path(source).name)]
        )

    def release(self):
        self.releases.append(self.artifact)


def _runner(
    tmp_path,
    *,
    reference_outputs=None,
    candidate_outputs=None,
    settings=None,
):
    images = [tmp_path / "first.jpg", tmp_path / "second.jpg"]
    for image in images:
        image.write_bytes(b"image")
    artifacts = {
        "pytorch": tmp_path / "model.pt",
        "onnx": tmp_path / "model.onnx",
    }
    for artifact in artifacts.values():
        artifact.write_bytes(b"artifact")

    reference = reference_outputs or (
        _detection(0, 0.90, (10.0, 10.0, 30.0, 30.0)),
        _detection(5, 0.80, (40.0, 40.0, 80.0, 80.0)),
    )
    candidate = candidate_outputs or (
        _detection(0, 0.88, (10.5, 10.0, 30.5, 30.0)),
        _detection(5, 0.82, (40.0, 40.5, 80.0, 80.5)),
    )
    outputs = {
        (".pt", image.name): reference for image in images
    } | {
        (".onnx", image.name): candidate for image in images
    }
    releases = []
    predict_calls = []
    load_calls = []
    current_time = 0.0

    def clock():
        nonlocal current_time
        current_time += 0.01
        return current_time

    def inspect(path):
        backend = "pytorch" if Path(path).suffix == ".pt" else "onnx"
        return ModelArtifactContract(
            path=Path(path),
            backend=backend,
            task="detect",
            input_size=(64, 64),
            class_names=("person", "bus"),
        )

    runner = MultiBackendAcceptanceRunner(
        config=SimpleNamespace(get=lambda _key, default=None: default),
        settings=settings or _settings(),
        engine_factory=lambda _config: _FakeEngine(
            outputs,
            releases,
            predict_calls,
            load_calls,
        ),
        clock=clock,
        contract_inspector=inspect,
        memory_reader=lambda _device: None,
        synchronizer=lambda _device: None,
    )
    return runner, artifacts, images, releases, predict_calls, load_calls


def test_multi_backend_acceptance_reports_parity_and_latency(tmp_path) -> None:
    runner, artifacts, images, releases, predict_calls, load_calls = _runner(
        tmp_path
    )

    report = runner.run(artifacts, images)

    assert report.accepted is True
    assert report.fastest_backend in {"pytorch", "onnx"}
    assert releases == [".pt", ".onnx"]
    assert load_calls == [(".pt", "cpu"), (".onnx", "cpu")]
    assert predict_calls
    assert all(call["rect"] is False for call in predict_calls)
    assert len(report.performance) == 2
    assert all(result.latency_ms_mean == pytest.approx(10.0) for result in report.performance)
    onnx_parity = next(result for result in report.parity if result.backend == "onnx")
    assert onnx_parity.accepted is True
    assert onnx_parity.match_ratio == 1.0
    assert onnx_parity.box_iou_min > 0.8
    assert onnx_parity.confidence_delta_max == pytest.approx(0.02)


def test_multi_backend_acceptance_rejects_class_count_drift(tmp_path) -> None:
    runner, artifacts, images, _releases, _predict_calls, _load_calls = _runner(
        tmp_path,
        candidate_outputs=(
            _detection(0, 0.88, (10.5, 10.0, 30.5, 30.0)),
        ),
    )

    report = runner.run(artifacts, images)

    assert report.accepted is False
    onnx_parity = next(result for result in report.parity if result.backend == "onnx")
    assert onnx_parity.accepted is False
    assert any("类别计数不一致" in issue for issue in onnx_parity.issues)
    assert any("检测匹配率低于阈值" in issue for issue in onnx_parity.issues)


def test_multi_backend_acceptance_never_materializes_missing_artifacts(
    tmp_path,
) -> None:
    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    runner = MultiBackendAcceptanceRunner(
        config=SimpleNamespace(get=lambda _key, default=None: default),
        settings=_settings(),
        engine_factory=lambda _config: pytest.fail("engine must not be created"),
    )

    with pytest.raises(FileNotFoundError, match="后端产物不存在"):
        runner.run(
            {
                "pytorch": tmp_path / "missing.pt",
                "onnx": tmp_path / "missing.onnx",
            },
            [image],
        )


def test_backend_acceptance_config_is_synchronized() -> None:
    sections = []
    for path in CONFIG_PATHS:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        sections.append(payload["optimization"]["backend_acceptance"])

    assert sections[1:] == [sections[0], sections[0]]
    assert sections[0]["devices"] == {
        "pytorch": "cuda:0",
        "onnx": "cuda:0",
        "openvino": "cpu",
        "tensorrt": "cuda:0",
    }


def test_backend_artifact_cli_parser_rejects_duplicates(tmp_path) -> None:
    with pytest.raises(ValueError, match="重复指定"):
        _parse_artifacts(
            ["onnx=first.onnx", "ONNX=second.onnx"],
            tmp_path,
        )


def test_large_image_directory_is_sampled_evenly_and_deterministically(
    tmp_path,
) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    images = []
    for index in range(10):
        image = image_dir / f"{index:02d}.jpg"
        image.write_bytes(b"image")
        images.append(image.resolve())
    runner = MultiBackendAcceptanceRunner(
        config=SimpleNamespace(get=lambda _key, default=None: default),
        settings=_settings(maximum_images=4),
        engine_factory=lambda _config: pytest.fail("engine must not be created"),
    )

    selected = runner._resolve_images([image_dir])

    assert selected == (images[0], images[3], images[6], images[9])


def test_parity_confidence_margin_ignores_threshold_edge_detections(
    tmp_path,
) -> None:
    high_confidence = _detection(0, 0.90, (10.0, 10.0, 30.0, 30.0))
    threshold_edge = _detection(5, 0.265, (40.0, 40.0, 80.0, 80.0))
    runner, artifacts, images, _releases, _predict_calls, _load_calls = _runner(
        tmp_path,
        reference_outputs=(high_confidence, threshold_edge),
        candidate_outputs=(high_confidence,),
    )

    report = runner.run(artifacts, images)

    assert report.accepted is True
    assert all(result.reference_detections == 2 for result in report.parity)


def test_detection_matching_uses_global_iou_assignment(monkeypatch) -> None:
    expected = (
        acceptance_module._Detection(0, 0.9, (1.0, 0.0, 0.0, 0.0)),
        acceptance_module._Detection(0, 0.8, (2.0, 0.0, 0.0, 0.0)),
    )
    actual = (
        acceptance_module._Detection(0, 0.9, (10.0, 0.0, 0.0, 0.0)),
        acceptance_module._Detection(0, 0.8, (20.0, 0.0, 0.0, 0.0)),
    )
    ious = {
        (1.0, 10.0): 0.80,
        (1.0, 20.0): 0.79,
        (2.0, 10.0): 0.99,
        (2.0, 20.0): 0.10,
    }
    monkeypatch.setattr(
        acceptance_module,
        "_box_iou",
        lambda first, second: ious[(first[0], second[0])],
    )

    matches = _match_detections(expected, actual, minimum_iou=0.75)

    assert {(expected_index, actual_index) for expected_index, actual_index, _ in matches} == {
        (0, 1),
        (1, 0),
    }
