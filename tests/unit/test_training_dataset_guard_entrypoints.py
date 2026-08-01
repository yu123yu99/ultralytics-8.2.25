from __future__ import annotations

from types import SimpleNamespace

import pytest

from yolov8.core import incremental_train as incremental_module
from yolov8.core import knowledge_distillation as distillation_module
from yolov8.core import unified_yolo
from yolov8.core.experimental import private_trainer as private_module
from yolov8.optimization import automl as automl_module
from yolov8.utils.training_dataset_guard import TrainingDatasetGuardError


SMOKE_DATASET = "datasets/industrial_defect_smoke/data.yaml"


def _guard_config() -> dict:
    return {
        "training": {
            "epochs": 100,
            "dataset_guard": {
                "enabled": True,
                "smoke_markers": ["smoke"],
                "industrial_markers": ["industrial_defect"],
                "max_smoke_epochs": 5,
                "require_manifest": False,
                "manifest_filename": "manifest.yaml",
                "minimum_total_images": 0,
                "minimum_split_images": {},
                "minimum_images_per_class": 0,
                "maximum_label_errors": 0,
            },
        }
    }


def test_unified_function_blocks_before_model_load(monkeypatch) -> None:
    monkeypatch.setattr(
        unified_yolo,
        "load_model",
        lambda **_kwargs: pytest.fail("blocked training must not load a model"),
    )

    with pytest.raises(TrainingDatasetGuardError):
        unified_yolo.train(
            data=SMOKE_DATASET,
            model="model.pt",
            epochs=6,
            config_manager=_guard_config(),
        )


def test_unified_wrapper_blocks_before_model_train() -> None:
    wrapper = unified_yolo.UnifiedYOLO.__new__(unified_yolo.UnifiedYOLO)
    wrapper.config = _guard_config()
    wrapper.model_path = "model.pt"
    wrapper.model = None
    wrapper._ensure_loaded = lambda: pytest.fail(
        "blocked training must not load a model"
    )

    with pytest.raises(TrainingDatasetGuardError):
        wrapper.train(data=SMOKE_DATASET, epochs=6)


def test_incremental_training_blocks_before_baseline_or_train() -> None:
    trainer = incremental_module.IncrementalTrainer.__new__(
        incremental_module.IncrementalTrainer
    )
    trainer.config = _guard_config()
    trainer.logger = SimpleNamespace(
        info=lambda *_args, **_kwargs: None,
        warning=lambda *_args, **_kwargs: None,
        error=lambda *_args, **_kwargs: None,
    )
    trainer.current_model = SimpleNamespace(
        train=lambda **_kwargs: pytest.fail(
            "blocked incremental training must not invoke the model"
        )
    )

    result = trainer.train_incremental(SMOKE_DATASET, epochs=6)

    assert result["success"] is False
    assert "最多允许训练 5 轮" in result["error"]


def test_automl_blocks_before_search_trials() -> None:
    tuner = automl_module.AutoMLTuner.__new__(automl_module.AutoMLTuner)
    tuner.data_config = SMOKE_DATASET
    tuner.cfg = _guard_config()

    with pytest.raises(TrainingDatasetGuardError):
        tuner.grid_search(max_trials=1, epochs_per_trial=6)
    with pytest.raises(TrainingDatasetGuardError):
        tuner.bayesian_search(n_calls=1, epochs_per_trial=6)


def test_distillation_blocks_before_output_or_student_train(tmp_path) -> None:
    trainer = distillation_module.KnowledgeDistillationTrainer.__new__(
        distillation_module.KnowledgeDistillationTrainer
    )
    trainer._config_manager = _guard_config()

    output = tmp_path / "distillation"
    with pytest.raises(TrainingDatasetGuardError):
        trainer.train_with_distillation(
            SMOKE_DATASET,
            epochs=6,
            save_dir=str(output),
        )

    assert not output.exists()


def test_private_finetune_blocks_before_background_thread() -> None:
    trainer = private_module.PrivateTrainer(
        "model.pt",
        SMOKE_DATASET,
        config_manager=_guard_config(),
    )

    with pytest.raises(TrainingDatasetGuardError):
        trainer.start_finetune(epochs=6)

    assert trainer.is_training is False
    assert trainer._thread is None


def test_canonical_trainer_blocks_before_setup(monkeypatch) -> None:
    from yolov8.core.training import yolo_trainer as trainer_module

    trainer = trainer_module.YOLOTrainer(_guard_config())
    monkeypatch.setattr(
        trainer,
        "setup",
        lambda *_args, **_kwargs: pytest.fail(
            "blocked training must not initialize a model"
        ),
    )

    with pytest.raises(TrainingDatasetGuardError):
        trainer.train(data=SMOKE_DATASET, epochs=6)


def test_core_training_preflight_checks_evolution_epochs() -> None:
    from yolov8.core import train as train_module

    config = _guard_config()
    config["training"]["epochs"] = 1
    config["training"]["evolution"] = {
        "generations": 1,
        "population_size": 1,
        "trial_epochs": 6,
    }

    with pytest.raises(TrainingDatasetGuardError):
        train_module.enforce_training_request_guard(
            config,
            data_config=SMOKE_DATASET,
            epochs=None,
            evolve=True,
        )
