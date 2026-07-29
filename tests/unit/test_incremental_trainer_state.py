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
        task: str = "detect",
        val_error: Exception | None = None,
        distillation_summary: dict | None = None,
    ) -> None:
        self.ckpt_path = "trained.pt"
        self.task = task
        self.model = SimpleNamespace(eval=lambda: None, task=task)
        self.train_metrics = train_metrics or {"metrics/mAP50(B)": 0.80}
        self.val_metrics = val_metrics or {"metrics/mAP50(B)": 0.80}
        self.val_error = val_error
        self.train_kwargs: dict | None = None
        self.saved_path: str | None = None
        self.val_calls: list[dict] = []
        self.trainer = SimpleNamespace(
            model=SimpleNamespace(
                distillation_summary=lambda: distillation_summary
                or {"applied": False, "batches": 0}
            ),
            best="best.pt",
            last="last.pt",
        )

    def train(self, **kwargs):
        self.train_kwargs = kwargs
        return SimpleNamespace(results_dict=self.train_metrics)

    def val(self, **kwargs):
        self.val_calls.append(kwargs)
        if self.val_error is not None:
            raise self.val_error
        return SimpleNamespace(results_dict=self.val_metrics)

    def save(self, path: str) -> None:
        self.saved_path = path


class _Config:
    _values = {
        "incremental_training.forgetting_threshold_pct": 5.0,
        "incremental_training.learning_rate_scale": 0.1,
        "incremental_training.require_baseline_evaluation": True,
        "incremental_training.training_verbose": True,
        "incremental_training.validation_verbose": False,
        "incremental_training.device": "cpu",
        "incremental_training.imgsz": 320,
        "incremental_training.workers": 0,
        "incremental_training.plots": False,
        "incremental_training.validation_batch": 4,
        "incremental_training.project": "runs/test-incremental",
        "incremental_training.run_name": "test-run",
        "incremental_training.exist_ok": False,
        "incremental_training.optimizer": "SGD",
        "incremental_training.distillation.temperature": 4.0,
        "incremental_training.distillation.feature_matching": True,
    }

    def __init__(self, **overrides) -> None:
        self._configured = {**self._values, **overrides}

    def get(self, key: str, default=None):
        return self._configured.get(key, default)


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
        config_manager=_Config(),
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
    assert result["metrics"]["metrics/mAP50(B)"] == 0.73
    assert result["metrics"]["primary_metric_value"] == 0.73
    assert result["model_path"] == "updated.pt"
    assert result["new_weights_path"] == "updated.pt"
    assert result["forgetting_detected"] is True
    assert base_model.val_calls == [
        {
            "data": "data.yaml",
            "verbose": False,
            "device": "cpu",
            "imgsz": 320,
            "batch": 4,
            "workers": 0,
            "plots": False,
        }
    ]
    assert current_model.saved_path == "updated.pt"
    assert current_model.train_kwargs == {
        "data": "data.yaml",
        "epochs": 3,
        "batch": 2,
        "lr0": pytest.approx(0.002),
        "verbose": True,
        "device": "cpu",
        "imgsz": 320,
        "workers": 0,
        "plots": False,
        "project": str(incremental_train.path_helper.project_root / "runs/test-incremental"),
        "name": "test-run",
        "exist_ok": False,
        "optimizer": "SGD",
        "freeze": 4,
    }
    assert trainer.get_statistics()["total_incremental_trains"] == 1
    assert trainer.get_statistics()["has_baseline_performance"] is True


def test_evaluate_forgetting_updates_baseline_statistics(monkeypatch):
    base_model = _FakeYOLO(val_metrics={"metrics/mAP50(B)": 0.80})
    current_model = _FakeYOLO(val_metrics={"metrics/mAP50(B)": 0.72})
    _install_fake_yolo(monkeypatch, [base_model, current_model])

    trainer = incremental_train.IncrementalTrainer(
        "base.pt",
        use_knowledge_distillation=False,
        logger=_Logger(),
        config_manager=_Config(),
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
        config_manager=_Config(),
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
        config_manager=_Config(**{"incremental_training.forgetting_threshold_pct": None}),
    )
    trainer._baseline_performance = {"mAP50": 0.80}

    result = trainer.train_incremental("data.yaml", epochs=1)

    assert result["success"] is True
    assert result["forgetting_detected"] is False
    assert trainer.get_statistics()["forgetting_detected_count"] == 0


def test_baseline_evaluation_failure_stops_training(monkeypatch):
    base_model = _FakeYOLO(val_error=RuntimeError("invalid dataset"))
    current_model = _FakeYOLO()
    _install_fake_yolo(monkeypatch, [base_model, current_model])
    trainer = incremental_train.IncrementalTrainer(
        "base.pt",
        use_knowledge_distillation=False,
        logger=_Logger(),
        config_manager=_Config(),
    )

    result = trainer.train_incremental("data.yaml", epochs=1)

    assert result["success"] is False
    assert "baseline model evaluation failed" in result["error"]
    assert current_model.train_kwargs is None
    assert trainer.get_statistics()["total_incremental_trains"] == 0


def test_incremental_distillation_requires_and_reports_applied_batches(monkeypatch):
    base_model = _FakeYOLO()
    current_model = _FakeYOLO(
        train_metrics={"metrics/mAP50(B)": 0.81},
        distillation_summary={"applied": True, "batches": 3, "average_loss": 0.2},
    )
    teacher_model = _FakeYOLO()
    _install_fake_yolo(monkeypatch, [base_model, current_model, teacher_model])
    trainer = incremental_train.IncrementalTrainer(
        "base.pt",
        use_knowledge_distillation=True,
        distillation_weight=0.4,
        logger=_Logger(),
        config_manager=_Config(),
    )
    trainer_factory = object()
    monkeypatch.setattr(trainer, "_distillation_trainer_factory", lambda: trainer_factory)

    result = trainer.train_incremental("data.yaml", epochs=1)

    assert result["success"] is True
    assert result["distillation"]["batches"] == 3
    assert current_model.train_kwargs["trainer"] is trainer_factory


def test_forgetting_evaluation_uses_classification_primary_metric(monkeypatch):
    base_model = _FakeYOLO(
        task="classify",
        val_metrics={"metrics/accuracy_top1": 0.90},
    )
    current_model = _FakeYOLO(
        task="classify",
        val_metrics={"metrics/accuracy_top1": 0.81},
    )
    _install_fake_yolo(monkeypatch, [base_model, current_model])
    trainer = incremental_train.IncrementalTrainer(
        "base-cls.pt",
        use_knowledge_distillation=False,
        logger=_Logger(),
        config_manager=_Config(),
    )

    result = trainer.evaluate_forgetting("classify-data")

    assert result["metric_label"] == "Top1"
    assert result["base_metric"] == pytest.approx(0.90)
    assert result["current_metric"] == pytest.approx(0.81)
    assert result["forgetting_rate"] == pytest.approx(10.0)
