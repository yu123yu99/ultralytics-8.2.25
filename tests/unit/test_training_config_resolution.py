from yolov8.core.train import (
    build_training_params,
    resolve_training_evolution_config,
    resolve_training_retry_policy,
    resolve_training_workers,
)


class _Config:
    def __init__(self, values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


class _PathHelper:
    def __init__(self, train_output_dir="runs/train"):
        self._train_output_dir = train_output_dir

    def get_train_output_dir(self):
        return self._train_output_dir


def _training_values(**overrides):
    values = {
        "training.epochs": 30,
        "training.batch_size": 12,
        "training.batch": 99,
        "training.imgsz": 512,
        "training.workers": 8,
        "training.max_workers": 4,
        "training.max_workers_windows": 2,
        "training.cpu_count_fallback": 4,
        "training.optimizer": "AdamW",
        "training.learning_rate": 0.004,
        "training.name": "cfg-run",
        "training.save": False,
        "training.save_period": 3,
        "training.amp": False,
        "training.early_stopping.enabled": True,
        "training.early_stopping.patience": 9,
        "training.oom_retry.max_retries": 4,
        "training.oom_retry.release_delay_sec": 0.25,
        "training.evolution.generations": 2,
        "training.evolution.population_size": 6,
        "training.evolution.trial_epochs": 1,
    }
    values.update(overrides)
    return values


def test_resolve_training_workers_clamps_platform_limits():
    cfg = _Config(_training_values())

    assert resolve_training_workers(cfg, platform_name="linux", cpu_total=16) == 4
    assert resolve_training_workers(cfg, platform_name="win32", cpu_total=16) == 2
    assert resolve_training_workers(cfg, workers_override=1, platform_name="linux", cpu_total=16) == 1


def test_build_training_params_prefers_config_and_canonical_batch_size():
    cfg = _Config(_training_values())

    params = build_training_params(
        cfg,
        _PathHelper("runs/configured"),
        data_config="data.yaml",
        device="cpu",
    )

    assert params["data"] == "data.yaml"
    assert params["epochs"] == 30
    assert params["batch"] == 12
    assert params["imgsz"] == 512
    assert params["workers"] == 2
    assert params["device"] == "cpu"
    assert params["optimizer"] == "AdamW"
    assert params["project"] == "runs/configured"
    assert params["name"] == "cfg-run"
    assert params["patience"] == 9
    assert params["save"] is False
    assert params["save_period"] == 3
    assert params["amp"] is False
    assert params["lr0"] == 0.004


def test_build_training_params_allows_explicit_overrides():
    cfg = _Config(_training_values())

    params = build_training_params(
        cfg,
        _PathHelper("runs/configured"),
        data_config="data.yaml",
        device="cuda:0",
        epochs=5,
        batch=2,
        imgsz=320,
        workers=1,
        lr0=0.02,
        project="runs/override",
        name="manual",
        save=True,
    )

    assert params["epochs"] == 5
    assert params["batch"] == 2
    assert params["imgsz"] == 320
    assert params["workers"] == 1
    assert params["lr0"] == 0.02
    assert params["project"] == "runs/override"
    assert params["name"] == "manual"
    assert params["save"] is True


def test_retry_and_evolution_policies_are_config_driven():
    cfg = _Config(_training_values())

    assert resolve_training_retry_policy(cfg) == (4, 0.25)
    assert resolve_training_evolution_config(cfg) == {
        "generations": 2,
        "population_size": 6,
        "trial_epochs": 1,
    }
