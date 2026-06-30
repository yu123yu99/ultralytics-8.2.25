from __future__ import annotations

from types import SimpleNamespace

import pytest

from yolov8.core import incremental_train


class _Logger:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str]] = []

    def debug(self, message, *args, **_kwargs) -> None:
        self.messages.append(("debug", str(message) % args if args else str(message)))

    def info(self, message, *args, **_kwargs) -> None:
        self.messages.append(("info", str(message) % args if args else str(message)))

    def warning(self, message, *args, **_kwargs) -> None:
        self.messages.append(("warning", str(message) % args if args else str(message)))

    def error(self, message, *args, **_kwargs) -> None:
        self.messages.append(("error", str(message) % args if args else str(message)))


class _FakeYOLO:
    def __init__(
        self,
        *,
        train_metrics: dict[str, float] | None = None,
        val_metrics: dict[str, float] | None = None,
    ) -> None:
        self.ckpt_path = "trained.pt"
        self.model = SimpleNamespace(eval=lambda: None)
        self.train_metrics = train_metrics or {"metrics/mAP50(B)": 0.80}
        self.val_metrics = val_metrics or {"metrics/mAP50(B)": 0.80}
        self.train_kwargs: dict | None = None
        self.saved_path: str | None = None

    def train(self, **kwargs):
        self.train_kwargs = kwargs
        return SimpleNamespace(results_dict=self.train_metrics)

    def val(self, **_kwargs):
        return SimpleNamespace(results_dict=self.val_metrics)

    def save(self, path: str) -> None:
        self.saved_path = path


class _EmptyConfig:
    def get(self, _key: str, default=None):
        return default


def _install_fake_yolo(monkeypatch, instances: list[_FakeYOLO]) -> None:
    created = iter(instances)

    def factory(_model_path: str):
        return next(created)

    monkeypatch.setattr(incremental_train, "YOLO_AVAILABLE", True)
    monkeypatch.setattr(incremental_train, "YOLO", factory)


def test_train_incremental_uses_internal_baseline_state(monkeypatch):
    base_model = _FakeYOLO()
    current_model = _FakeYOLO(train_metrics={"metrics/mAP50(B)": 0.73})
    _install_fake_yolo(monkeypatch, [base_model, current_model])

    trainer = incremental_train.IncrementalTrainer(
        "base.pt",
        use_knowledge_distillation=False,
        logger=_Logger(),
    )

    result = trainer.train_incremental(
        "data.yaml",
        epochs=3,
        batch_size=2,
        learning_rate=0.02,
        freeze=4,
        save_path="updated.pt",
    )

    assert result["success"] is True
    assert result["metrics"] == {"metrics/mAP50(B)": 0.73}
    assert result["model_path"] == "updated.pt"
    assert "forgetting_detected" not in result
    assert current_model.saved_path == "updated.pt"
    assert current_model.train_kwargs == {
        "data": "data.yaml",
        "epochs": 3,
        "batch": 2,
        "lr0": pytest.approx(0.002),
        "resume": True,
        "verbose": True,
        "freeze": 4,
    }
    assert trainer.get_statistics()["total_incremental_trains"] == 1
    assert trainer.get_statistics()["has_baseline_performance"] is False


def test_evaluate_forgetting_updates_baseline_statistics(monkeypatch):
    base_model = _FakeYOLO(val_metrics={"metrics/mAP50(B)": 0.80})
    current_model = _FakeYOLO(val_metrics={"metrics/mAP50(B)": 0.72})
    _install_fake_yolo(monkeypatch, [base_model, current_model])

    trainer = incremental_train.IncrementalTrainer(
        "base.pt",
        use_knowledge_distillation=False,
        logger=_Logger(),
    )

    result = trainer.evaluate_forgetting("old-data.yaml")

    assert result["base_map50"] == 0.80
    assert result["current_map50"] == 0.72
    assert result["forgetting_rate"] == pytest.approx(10.0)
    assert result["performance_maintained"] is False
    assert trainer.get_statistics()["has_baseline_performance"] is True

    trainer.reset_statistics()

    assert trainer.get_statistics()["has_baseline_performance"] is False


def test_train_incremental_detects_forgetting_from_stored_baseline(monkeypatch):
    base_model = _FakeYOLO()
    current_model = _FakeYOLO(train_metrics={"metrics/mAP50(B)": 0.70})
    _install_fake_yolo(monkeypatch, [base_model, current_model])

    trainer = incremental_train.IncrementalTrainer(
        "base.pt",
        use_knowledge_distillation=False,
        logger=_Logger(),
    )
    trainer._baseline_performance = {"mAP50": 0.80}

    result = trainer.train_incremental("data.yaml", epochs=1)

    assert result["success"] is True
    assert result["forgetting_detected"] is True
    stats = trainer.get_statistics()
    assert stats["forgetting_detected_count"] == 1
    assert stats["has_baseline_performance"] is True


def test_missing_threshold_config_does_not_mark_equal_metrics_as_forgetting(monkeypatch):
    base_model = _FakeYOLO()
    current_model = _FakeYOLO(train_metrics={"metrics/mAP50(B)": 0.80})
    _install_fake_yolo(monkeypatch, [base_model, current_model])

    trainer = incremental_train.IncrementalTrainer(
        "base.pt",
        use_knowledge_distillation=False,
        logger=_Logger(),
        config_manager=_EmptyConfig(),
    )
    trainer._baseline_performance = {"mAP50": 0.80}

    result = trainer.train_incremental("data.yaml", epochs=1)

    assert result["success"] is True
    assert result["forgetting_detected"] is False
    assert trainer.get_statistics()["forgetting_detected_count"] == 0
