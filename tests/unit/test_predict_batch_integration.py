from __future__ import annotations

from types import SimpleNamespace

import torch

from yolov8.core import predict
from yolov8.utils.model.batch_optimizer import BatchConfig, BatchOptimizer


class Config:
    def __init__(self, values=None) -> None:
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_directory_prediction_uses_real_optimizer_without_losing_images(
    monkeypatch,
    tmp_path,
) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for name in ("c.jpg", "a.PNG", "b.jpeg"):
        (image_dir / name).write_bytes(b"test")
    (image_dir / "ignored.txt").write_text("not an image", encoding="utf-8")

    config = Config(
        {
            "data_pipeline.image.extensions": [".jpg", ".jpeg", ".png"],
            "prediction.backend": "auto",
            "prediction.auto_batch": False,
            "prediction.save": False,
            "prediction.cache.enabled": False,
            "prediction.enable_cache": False,
            "progress.enabled": False,
            "progress.resume": False,
            "tts.enabled": False,
            "detection_recorder.enabled": False,
            "prediction.export_format": None,
        }
    )
    optimizer = BatchOptimizer(
        device=torch.device("cpu"),
        config=BatchConfig(
            enabled=True,
            initial_batch_size=2,
            min_batch_size=1,
            max_batch_size=2,
            auto_adjust=False,
        ),
    )
    model_calls: list[list[str]] = []

    runtime_state = SimpleNamespace(released=False, load_calls=[])

    class FakeRuntime:
        active_model_path = str(tmp_path / "model.pt")
        active_backend = "pytorch"
        active_device = None

        def __init__(self, _config) -> None:
            pass

        def load(self, model_path) -> None:
            runtime_state.load_calls.append(model_path)

        def predict(self, sources, **_kwargs):
            batch = list(sources) if isinstance(sources, list) else [sources]
            model_calls.append(batch)
            return [SimpleNamespace(source=item, boxes=[]) for item in batch]

        def release(self) -> None:
            runtime_state.released = True

    path_helper = SimpleNamespace(
        get_predict_output_dir=lambda: tmp_path / "output",
    )
    stat_updates: list[tuple[str, float]] = []

    monkeypatch.setattr(predict, "config", config)
    monkeypatch.setattr(predict, "_get_config", lambda: config)
    monkeypatch.setattr(predict, "_get_path_helper", lambda: path_helper)
    monkeypatch.setattr(predict, "ensure_file_exists", lambda *_args: None)
    monkeypatch.setattr(predict, "RawInferenceRuntime", FakeRuntime)
    monkeypatch.setattr(
        predict,
        "build_inference_params",
        lambda *_args, **_kwargs: {
            "conf": 0.25,
            "iou": 0.7,
            "device": "cuda:0",
            "imgsz": 640,
        },
    )
    monkeypatch.setattr(
        predict,
        "_create_prediction_cache_from_config",
        lambda *_args: None,
    )
    monkeypatch.setattr(
        predict,
        "create_input_validator",
        lambda **_kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        predict,
        "init_batch_optimizer",
        lambda *_args: optimizer,
    )
    monkeypatch.setattr(
        predict,
        "update_prediction_stat",
        lambda name, value: stat_updates.append((name, value)),
    )
    monkeypatch.setattr(
        predict,
        "get_prediction_stats_snapshot",
        lambda: {
            "total_predictions": 0,
            "successful_predictions": 0,
            "failed_predictions": 0,
            "total_prediction_time": 0,
            "total_images_processed": 0,
            "total_detections": 0,
            "cache_hits": 0,
            "cache_misses": 0,
        },
    )

    predict.main(source=str(image_dir), model=str(tmp_path / "model.pt"))

    expected = [
        str(image_dir / "a.PNG"),
        str(image_dir / "b.jpeg"),
        str(image_dir / "c.jpg"),
    ]
    assert model_calls == [expected[:2], expected[2:]]
    assert runtime_state.load_calls == [str(tmp_path / "model.pt")]
    assert runtime_state.released is True
    assert ("successful_predictions", 1) in stat_updates
    assert ("total_images_processed", 3) in stat_updates
