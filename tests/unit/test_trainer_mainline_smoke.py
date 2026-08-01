from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace


class DummyConfig:
    def __init__(self, values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


def test_canonical_trainer_uses_unified_training_mainline(monkeypatch):
    module = importlib.import_module("yolov8.core.training.yolo_trainer")

    calls = {}

    class FakeYOLO:
        def __init__(self, model_path):
            calls["model_path"] = model_path

        def train(self, **kwargs):
            calls["train_kwargs"] = kwargs
            return SimpleNamespace(results_dict={"metrics/mAP50(B)": 0.5})

    path_helper = SimpleNamespace(
        project_root=Path.cwd(),
        resolve_model_path=lambda model_path: Path("resolved") / model_path,
        get_model_dir=lambda: Path("weights"),
        get_dataset_config=lambda: Path("fallback_dataset.yaml"),
        get_train_output_dir=lambda: Path("runs/default-train"),
    )

    monkeypatch.setattr(module, "get_path_helper", lambda: path_helper)
    monkeypatch.setattr(module, "load_yolo_module_with_retry", lambda logger=None: (None, FakeYOLO))
    monkeypatch.setattr(module, "setup_distributed", lambda cfg, logger: (False, "cpu"))
    monkeypatch.setattr(module, "setup_training_monitor", lambda *args, **kwargs: None)

    starts = []
    successes = []
    failures = []
    stats_updates = []
    monkeypatch.setattr(module, "record_training_start", lambda: starts.append(True))
    monkeypatch.setattr(module, "record_training_success", lambda: successes.append(True))
    monkeypatch.setattr(module, "record_training_failure", lambda: failures.append(True))
    monkeypatch.setattr(
        module,
        "update_training_stats",
        lambda training_time, train_params, results: stats_updates.append(
            {
                "training_time": training_time,
                "train_params": train_params,
                "results": results,
            }
        ),
    )

    cfg = DummyConfig(
        {
            "model.weights_path": "legacy-train.pt",
            "data.dataset_path": "datasets/legacy.yaml",
            "training.epochs": 3,
            "training.batch_size": 12,
            "training.learning_rate": 0.02,
            "training.resume": True,
            "model.export_dir": "runs/legacy-train",
            "training.name": "smoke-run",
        }
    )

    trainer = module.YOLOTrainer(cfg)
    results = trainer.run()

    assert isinstance(results, SimpleNamespace)
    assert str(calls["model_path"]).endswith(str(Path("resolved") / "legacy-train.pt"))
    assert calls["train_kwargs"]["data"] == "datasets/legacy.yaml"
    assert calls["train_kwargs"]["epochs"] == 3
    assert calls["train_kwargs"]["batch"] == 12
    assert calls["train_kwargs"]["lr0"] == 0.02
    assert calls["train_kwargs"]["resume"] is True
    assert calls["train_kwargs"]["project"] == str(
        (Path.cwd() / "runs/legacy-train").resolve()
    )
    assert calls["train_kwargs"]["name"] == "smoke-run"
    assert starts == [True]
    assert successes == [True]
    assert failures == []
    assert len(stats_updates) == 1


def test_trainer_stop_forwards_to_model_stop_hook():
    module = importlib.import_module("yolov8.core.training.yolo_trainer")
    trainer = module.YOLOTrainer(DummyConfig({}))
    stop_calls = []

    trainer.model = SimpleNamespace(stop=lambda: stop_calls.append("stop"))

    trainer.stop()

    assert trainer._is_stopped is True
    assert stop_calls == ["stop"]


def test_trainer_normalizes_relative_project_override_after_parameter_merge(
    monkeypatch,
    tmp_path,
):
    module = importlib.import_module("yolov8.core.training.yolo_trainer")
    calls = {}
    trainer = module.YOLOTrainer(DummyConfig({}))
    trainer.path_helper = SimpleNamespace(project_root=tmp_path)
    trainer.model = SimpleNamespace(
        train=lambda **kwargs: calls.setdefault("train_kwargs", kwargs)
    )
    trainer.train_params = {
        "epochs": 1,
        "project": str(tmp_path / "configured"),
    }

    monkeypatch.setattr(module, "record_training_start", lambda: None)
    monkeypatch.setattr(module, "record_training_success", lambda: None)
    monkeypatch.setattr(module, "update_training_stats", lambda *args: None)

    trainer.train(project="runs/custom")

    assert calls["train_kwargs"]["project"] == str(
        (tmp_path / "runs/custom").resolve()
    )
