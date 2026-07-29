from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

import yolov8.utils.model.performance_prediction_history as history_module
from yolov8.core.trainer_utils import setup_performance_predictor
from yolov8.utils.model.model_performance_predictor import (
    ModelPerformancePredictor,
)
from yolov8.utils.model.performance_prediction_config import (
    PerformancePredictionSettings,
)
from yolov8.utils.model.performance_prediction_dataset import (
    resolve_training_image_count,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DictConfig:
    def __init__(self, data: dict[str, object]) -> None:
        self.data = data

    def get(self, key: str, default: object = None) -> object:
        value: object = self.data
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return default if value is None else value


class Logger:
    def __init__(self) -> None:
        self.infos: list[str] = []
        self.warnings: list[str] = []

    @staticmethod
    def _format(message: object, args: tuple[object, ...]) -> str:
        return str(message) % args if args else str(message)

    def info(self, message: object, *args: object) -> None:
        self.infos.append(self._format(message, args))

    def warning(self, message: object, *args: object) -> None:
        self.warnings.append(self._format(message, args))

    def debug(self, *_args: object, **_kwargs: object) -> None:
        return None


def _base_data() -> dict[str, object]:
    return yaml.safe_load(
        (PROJECT_ROOT / "yolov8/config/default_config.yaml").read_text(
            encoding="utf-8"
        )
    )


def _config(
    tmp_path: Path,
    *,
    enabled: bool = False,
) -> DictConfig:
    data = copy.deepcopy(_base_data())
    policy = data["training"]["performance_prediction"]
    policy["enabled"] = enabled
    policy["history_file"] = str(tmp_path / "performance_history.json")
    return DictConfig(data)


def _predictor(
    tmp_path: Path,
    *,
    clock=lambda: 1_000_000.0,
) -> ModelPerformancePredictor:
    config = _config(tmp_path)
    return ModelPerformancePredictor(
        config=config,
        clock=clock,
    )


def _write_image(path: Path, value: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(
        str(path),
        np.full((16, 16, 3), value, dtype=np.uint8),
    )


@pytest.mark.parametrize(
    "relative_path",
    [
        "yolov8/config/default_config.yaml",
        "yolov8/config.yaml",
        "config.example.yaml",
    ],
)
def test_canonical_configs_define_valid_prediction_policy(
    relative_path: str,
) -> None:
    data = yaml.safe_load(
        (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
    )
    settings = PerformancePredictionSettings.from_config(DictConfig(data))
    assert settings.default_model_profile == "yolov8n"
    assert settings.default_device == "auto"
    assert set(settings.model_profiles) == {
        "yolov8n",
        "yolov8s",
        "yolov8m",
        "yolov8l",
        "yolov8x",
    }


def test_dataset_count_resolves_directory_manifest_and_declared_count(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    dataset = tmp_path / "dataset"
    _write_image(dataset / "images" / "a.jpg")
    _write_image(dataset / "images" / "nested" / "b.PNG")
    (dataset / "images" / "ignore.txt").write_text("x", encoding="utf-8")
    directory_yaml = dataset / "directory.yaml"
    directory_yaml.write_text(
        "path: .\ntrain: images\n",
        encoding="utf-8",
    )
    assert resolve_training_image_count(directory_yaml, config=config) == 2

    manifest = dataset / "train.txt"
    manifest.write_text(
        "images/a.jpg\nimages/nested/b.PNG\nimages/a.jpg\n",
        encoding="utf-8",
    )
    manifest_yaml = dataset / "manifest.yaml"
    manifest_yaml.write_text("train: train.txt\n", encoding="utf-8")
    assert resolve_training_image_count(manifest_yaml, config=config) == 2

    declared_yaml = dataset / "declared.yaml"
    declared_yaml.write_text("train_count: 123\n", encoding="utf-8")
    assert resolve_training_image_count(declared_yaml, config=config) == 123


def test_dataset_count_rejects_missing_or_partial_evidence(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    missing_yaml = tmp_path / "missing.yaml"
    missing_yaml.write_text("train: absent\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="无法解析"):
        resolve_training_image_count(missing_yaml, config=config)

    manifest = tmp_path / "train.txt"
    _write_image(tmp_path / "valid.jpg")
    manifest.write_text("valid.jpg\nabsent.jpg\n", encoding="utf-8")
    manifest_yaml = tmp_path / "manifest.yaml"
    manifest_yaml.write_text("train: train.txt\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="清单条目无效"):
        resolve_training_image_count(manifest_yaml, config=config)


def test_baseline_prediction_validates_inputs_and_exposes_evidence(
    tmp_path: Path,
) -> None:
    predictor = _predictor(tmp_path)
    prediction = predictor.predict_training_time(
        dataset_size=101,
        epochs=2,
        batch_size=10,
        model_size="yolov8n.pt",
        device="cpu",
        input_size=640,
    )
    assert prediction["source"] == "configured_baseline"
    assert prediction["confidence"] == "low"
    assert prediction["history_samples_used"] == 0
    assert prediction["batches_per_epoch"] == 11
    assert prediction["total_minutes"] == pytest.approx(
        prediction["total_seconds"] / 60.0
    )
    with pytest.raises(ValueError, match="batch_size"):
        predictor.predict_training_time(100, 1, 0)
    with pytest.raises(ValueError, match="模型性能档案"):
        predictor.predict_training_time(100, 1, 1, "unknown")


def test_completed_runs_are_atomic_and_calibrate_future_predictions(
    tmp_path: Path,
) -> None:
    predictor = _predictor(tmp_path)
    baseline = predictor.begin_training_run(
        100,
        2,
        10,
        "yolov8n",
        "cpu",
        640,
    )
    predictor.complete_training_run(400.0, batch_size=8)
    payload = json.loads(
        predictor.history_file.read_text(encoding="utf-8")
    )
    assert payload["schema_version"] == 1
    assert payload["records"][0]["batch_size"] == 8
    assert predictor.get_statistics()["active_training_request"] is None

    calibrated = _predictor(tmp_path).predict_training_time(
        100,
        2,
        10,
        "yolov8n",
        "cpu",
        640,
    )
    assert calibrated["source"] == "history_blend"
    assert calibrated["history_samples_used"] == 1
    assert calibrated["total_seconds"] > baseline["total_seconds"]
    with pytest.raises(RuntimeError, match="没有待完成"):
        predictor.complete_training_run(1.0)
    restarted = predictor.restart_training_run(epochs=3, batch_size=4)
    assert restarted["epochs"] == 3
    assert restarted["batch_size"] == 4


def test_history_confidence_requires_configured_sample_count(
    tmp_path: Path,
) -> None:
    predictor = _predictor(tmp_path)
    for index in range(5):
        predictor.record_training_run(
            dataset_size=100 + index,
            epochs=2,
            batch_size=10,
            model_size="yolov8n",
            device="cpu",
            input_size=640,
            total_seconds=100.0 + index,
        )
    prediction = _predictor(tmp_path).predict_training_time(
        100,
        2,
        10,
        "yolov8n",
        "cpu",
        640,
    )
    assert prediction["confidence"] == "high"
    assert prediction["history_samples_used"] == 5
    assert prediction["history_weight"] == pytest.approx(0.85)


def test_corrupt_history_is_reported_and_does_not_fake_confidence(
    tmp_path: Path,
) -> None:
    history = tmp_path / "performance_history.json"
    history.write_text(
        json.dumps(
            {
                "records": [
                    {"bad": "record"},
                    {
                        "timestamp": 1,
                        "dataset_size": 10,
                        "epochs": 1,
                        "batch_size": 1,
                        "model_size": "yolov8n",
                        "device": "cpu",
                        "input_size": 640,
                        "total_seconds": 10,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    predictor = _predictor(tmp_path)
    assert predictor.get_statistics()["valid_records"] == 1
    assert predictor.get_statistics()["invalid_records"] == 1
    assert predictor.predict_training_time(10, 1, 1)["confidence"] == "low"


def test_model_size_does_not_scale_with_input_and_uses_real_artifact(
    tmp_path: Path,
) -> None:
    predictor = _predictor(tmp_path)
    small_input = predictor.predict_model_size("yolov8n", 320)
    large_input = predictor.predict_model_size("yolov8n", 1280)
    assert small_input["size_mb"] == large_input["size_mb"]
    assert small_input["input_size_affects_weights"] is False

    artifact = tmp_path / "custom.pt"
    artifact.write_bytes(b"x" * 2048)
    actual = predictor.predict_model_size(artifact, 640)
    assert actual["source"] == "model_artifact"
    assert actual["size_mb"] == pytest.approx(2048 / (1024**2))


def test_inference_throughput_and_resource_units_are_consistent(
    tmp_path: Path,
) -> None:
    predictor = _predictor(tmp_path)
    single = predictor.predict_inference_speed(
        "yolov8n",
        "cuda",
        640,
        1,
    )
    batched = predictor.predict_inference_speed(
        "yolov8n",
        "cuda",
        640,
        4,
    )
    assert single["fps"] == single["throughput_images_per_second"]
    assert batched["fps"] == batched["throughput_images_per_second"]
    assert batched["batch_latency_ms"] > single["batch_latency_ms"]
    assert batched["latency_ms"] < single["latency_ms"]

    cpu_resources = predictor.predict_resource_requirements(
        100,
        20,
        16,
        "yolov8n",
        "cpu",
        640,
    )
    assert cpu_resources["gpu_memory_gb"] == 0.0
    assert cpu_resources["recommended_gpu"] == "无需 GPU"
    assert cpu_resources["estimated_cost"]["estimated_hours"] > 0.0
    assert cpu_resources["estimated_cost"]["estimated_cost_usd"] == 0.0
    expected_disk = 6.2 * 4 / 1024 + 0.1
    assert cpu_resources["disk_space_gb"] == pytest.approx(expected_disk)


def test_history_atomic_write_failure_is_not_silently_accepted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    predictor = _predictor(tmp_path)
    monkeypatch.setattr(history_module, "atomic_write", lambda *_a, **_k: False)
    with pytest.raises(OSError, match="原子写入失败"):
        predictor.record_training_run(
            dataset_size=10,
            epochs=1,
            batch_size=1,
            model_size="yolov8n",
            device="cpu",
            input_size=640,
            total_seconds=1.0,
        )
    assert predictor.history_data == []


def test_setup_predictor_counts_real_images_and_keeps_completion_context(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, enabled=True)
    images = tmp_path / "images"
    _write_image(images / "a.jpg")
    _write_image(images / "b.png")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("train: images\n", encoding="utf-8")
    logger = Logger()

    predictor = setup_performance_predictor(
        config,
        logger,
        data_yaml,
        "yolov8n.pt",
        {
            "epochs": 2,
            "batch": 1,
            "imgsz": 640,
            "device": "cpu",
        },
    )
    assert predictor is not None
    active = predictor.get_statistics()["active_training_request"]
    assert active["dataset_size"] == 2
    assert any("Dataset Images: 2" in message for message in logger.infos)


def test_setup_predictor_refuses_unverifiable_dataset_size(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, enabled=True)
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("train: missing\n", encoding="utf-8")
    logger = Logger()
    predictor = setup_performance_predictor(
        config,
        logger,
        data_yaml,
        "yolov8n.pt",
        {
            "epochs": 2,
            "batch": 1,
            "imgsz": 640,
            "device": "cpu",
        },
    )
    assert predictor is None
    assert any("Performance prediction failed" in item for item in logger.warnings)
