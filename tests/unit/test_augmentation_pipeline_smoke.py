import numpy as np

from yolov8.utils.data import augmentation_pipeline
from yolov8.utils.data.augmentation_pipeline import (
    AugmentationPipeline,
    NoiseStrategy,
    create_augmentation_pipeline,
)


def test_create_augmentation_pipeline_accepts_none_config():
    pipeline = create_augmentation_pipeline()

    assert isinstance(pipeline, AugmentationPipeline)
    assert len(pipeline.pipeline) == 4
    assert pipeline.to_json_config()["strategies"] == ["flip", "brightness", "noise", "blur"]


def test_augmentation_pipeline_exported_config_round_trips_strategy_params():
    pipeline = AugmentationPipeline(
        {
            "strategies": ["noise"],
            "noise_params": {"std_dev": 7.0, "prob": 0.8},
        }
    )

    rebuilt = AugmentationPipeline(pipeline.to_json_config())
    [strategy] = rebuilt.pipeline

    assert isinstance(strategy, NoiseStrategy)
    assert strategy.std_dev == 7.0
    assert strategy.prob == 0.8


def test_augmentation_pipeline_process_none_and_feedback_defaults():
    pipeline = AugmentationPipeline()

    assert pipeline.process(None) is None

    for _ in range(12):
        pipeline.update_feedback(0.8)

    assert pipeline._intensity_multiplier >= 1.0

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    result = pipeline.realtime_preview(frame)
    assert result.shape == frame.shape


def test_noise_strategy_keeps_negative_noise_from_wrapping(monkeypatch):
    monkeypatch.setattr(augmentation_pipeline.random, "random", lambda: 0.0)
    monkeypatch.setattr(
        augmentation_pipeline.np.random,
        "normal",
        lambda _mean, _std_dev, shape: np.full(shape, -12.0, dtype=np.float32),
    )

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    result = NoiseStrategy(std_dev=12.0, prob=1.0).apply(frame)

    assert result.dtype == np.uint8
    assert result.max() == 0


def test_prefetch_empty_source_does_not_start_worker():
    pipeline = AugmentationPipeline()

    pipeline.start_prefetch([])

    assert pipeline._is_prefetching is False
    assert pipeline.get_next(block=False) is None
