from __future__ import annotations

import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from yolov8.utils import experiment_manager as manager_module
from yolov8.utils.experiment_manager import (
    Experiment,
    ExperimentManager,
    create_experiment_manager,
)


def test_create_update_reload_statistics_and_unique_ids(tmp_path) -> None:
    manager = ExperimentManager(str(tmp_path))
    hyperparameters = {"optimizer": {"lr": 0.01}}
    tags = ["baseline", "baseline", " "]

    first_id = manager.create_experiment(
        "baseline",
        description="first",
        hyperparameters=hyperparameters,
        tags=tags,
    )
    second_id = manager.create_experiment("baseline")
    hyperparameters["optimizer"]["lr"] = 9.0
    tags.append("mutated")

    assert first_id != second_id
    first = manager.get_experiment(first_id)
    assert first is not None
    assert first.hyperparameters == {"optimizer": {"lr": 0.01}}
    assert first.tags == ["baseline"]
    assert Path(first.artifact_dir).is_dir()

    assert manager.complete_experiment(
        first_id,
        metrics={"map50": 0.8, "loss": 0.2},
        model_path="best.pt",
    )
    assert manager.update_experiment(
        first_id,
        status="completed",
        notes="",
        config_path="train.yaml",
    )
    assert manager.fail_experiment(second_id, notes="training failed")

    stats = manager.get_statistics()
    assert stats == {
        "total_experiments": 2,
        "completed_experiments": 1,
        "failed_experiments": 1,
        "running_experiments": 0,
        "cancelled_experiments": 0,
        "success_rate": 0.5,
        "session_created": 2,
        "session_completed": 1,
        "session_failed": 1,
    }

    reloaded = ExperimentManager(str(tmp_path))
    reloaded_stats = reloaded.get_statistics()
    assert reloaded_stats["total_experiments"] == 2
    assert reloaded_stats["completed_experiments"] == 1
    assert reloaded_stats["session_created"] == 0
    reloaded_first = reloaded.get_experiment(first_id)
    assert reloaded_first.model_path == "best.pt"
    assert reloaded_first.config_path == "train.yaml"
    assert reloaded_first.notes == ""


def test_listing_returns_copies_and_supports_filters(tmp_path) -> None:
    manager = ExperimentManager(str(tmp_path))
    first_id = manager.create_experiment("first", tags=["vision", "fast"])
    second_id = manager.create_experiment("second", tags=["vision"])
    manager.complete_experiment(first_id, {"score": 0.9})
    manager.update_experiment(second_id, status="cancelled")

    completed = manager.list_experiments(status="completed", tags=["fast"])
    vision = manager.list_experiments(tags=["vision"])
    completed[0].name = "mutated"

    assert [item.experiment_id for item in completed] == [first_id]
    assert {item.experiment_id for item in vision} == {first_id, second_id}
    assert manager.get_experiment(first_id).name == "first"
    stats = manager.get_statistics()
    assert stats["cancelled_experiments"] == 1
    assert stats["success_rate"] == 1.0


def test_compare_and_best_experiment_ignore_missing_metrics(tmp_path) -> None:
    manager = ExperimentManager(str(tmp_path))
    first_id = manager.create_experiment("first")
    second_id = manager.create_experiment("second")
    third_id = manager.create_experiment("third")
    manager.complete_experiment(first_id, {"score": 0.8, "loss": 0.3})
    manager.complete_experiment(second_id, {"score": 0.9})
    manager.complete_experiment(third_id, {"loss": 0.1})

    comparison = manager.compare_experiments([first_id, second_id, third_id, "missing"])

    assert list(comparison["metrics_comparison"]) == ["loss", "score"]
    assert comparison["metrics_comparison"]["score"] == {
        "values": [0.8, 0.9, None],
        "best": 0.9,
        "worst": 0.8,
        "average": pytest.approx(0.85),
    }
    assert manager.get_best_experiment("score").experiment_id == second_id
    assert manager.get_best_experiment("loss", mode="min").experiment_id == third_id
    assert manager.get_best_experiment("missing") is None
    assert manager.compare_experiments(["missing"]) == {}
    empty_metric = manager.compare_experiments(
        [first_id],
        metrics=["not-recorded", "not-recorded"],
    )
    assert empty_metric["metrics_comparison"]["not-recorded"]["average"] is None


def test_two_managers_and_threads_merge_concurrent_creates(tmp_path) -> None:
    managers = [ExperimentManager(str(tmp_path)), ExperimentManager(str(tmp_path))]

    def create(index: int) -> str:
        return managers[index % 2].create_experiment(f"experiment-{index}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        identifiers = list(pool.map(create, range(24)))

    reloaded = ExperimentManager(str(tmp_path))
    assert len(set(identifiers)) == 24
    assert len(reloaded.list_experiments()) == 24
    payload = json.loads((tmp_path / "experiments_metadata.json").read_text(encoding="utf-8"))
    assert len(payload["experiments"]) == 24


def test_corrupt_metadata_is_preserved_and_valid_records_are_recovered(tmp_path) -> None:
    metadata = tmp_path / "experiments_metadata.json"
    tmp_path.mkdir(exist_ok=True)
    metadata.write_text("{broken", encoding="utf-8")

    manager = ExperimentManager(str(tmp_path))
    assert manager.list_experiments() == []
    created_id = manager.create_experiment("recovered")

    quarantined = list(tmp_path.glob("experiments_metadata.corrupt-*.json"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text(encoding="utf-8") == "{broken"
    assert ExperimentManager(str(tmp_path)).get_experiment(created_id) is not None


def test_invalid_individual_records_do_not_hide_valid_records(tmp_path) -> None:
    valid = {
        "experiment_id": "valid",
        "name": "valid",
        "description": "",
        "created_at": "2026-01-01T00:00:00+00:00",
        "status": "running",
        "hyperparameters": {},
        "metrics": {},
    }
    payload = {
        "experiments": [
            valid,
            {"experiment_id": "invalid"},
            {**valid, "experiment_id": "duplicate"},
            {**valid, "experiment_id": "duplicate"},
            "not-an-object",
        ]
    }
    metadata = tmp_path / "experiments_metadata.json"
    tmp_path.mkdir(exist_ok=True)
    metadata.write_text(json.dumps(payload), encoding="utf-8")

    manager = ExperimentManager(str(tmp_path))

    assert {item.experiment_id for item in manager.list_experiments()} == {
        "valid",
        "duplicate",
    }
    manager.create_experiment("repair")
    assert len(list(tmp_path.glob("experiments_metadata.corrupt-*.json"))) == 1


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"experiments": {}},
    ],
)
def test_invalid_metadata_container_shapes_are_rejected(tmp_path, payload) -> None:
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "experiments_metadata.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    manager = ExperimentManager(str(tmp_path))

    assert manager.list_experiments() == []


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("experiment_id", 1, "id and name"),
        ("name", 1, "id and name"),
        ("status", "unknown", "status"),
        ("hyperparameters", [], "hyperparameters"),
        ("metrics", [], "metrics"),
    ],
)
def test_loaded_experiment_field_contracts(field_name, value, message) -> None:
    experiment = Experiment(
        experiment_id="valid",
        name="valid",
        description="",
        created_at="2026-01-01T00:00:00+00:00",
        status="running",
        hyperparameters={},
        metrics={},
    )
    setattr(experiment, field_name, value)

    with pytest.raises(ValueError, match=message):
        ExperimentManager._validate_experiment(experiment)

    with pytest.raises(TypeError, match="metrics"):
        ExperimentManager._normalize_metrics([])


def test_atomic_write_failures_roll_back_create_update_and_delete(tmp_path, monkeypatch) -> None:
    manager = ExperimentManager(str(tmp_path))
    experiment_id = manager.create_experiment("baseline")
    artifact_dir = Path(manager.get_experiment(experiment_id).artifact_dir)

    monkeypatch.setattr(manager_module, "atomic_write", lambda *args, **kwargs: False)
    with pytest.raises(OSError, match="atomically write"):
        manager.create_experiment("will-fail")
    assert len(list((tmp_path / "artifacts").iterdir())) == 1

    with pytest.raises(OSError, match="atomically write"):
        manager.update_experiment(experiment_id, metrics={"score": 0.5})
    assert manager.experiments[experiment_id].metrics == {}

    with pytest.raises(OSError, match="atomically write"):
        manager.delete_experiment(experiment_id, delete_artifacts=True)
    assert experiment_id in manager.experiments
    assert artifact_dir.is_dir()


def test_delete_artifact_safety_and_cleanup(tmp_path) -> None:
    manager = ExperimentManager(str(tmp_path))
    keep_id = manager.create_experiment("keep-artifacts")
    keep_artifacts = Path(manager.get_experiment(keep_id).artifact_dir)
    assert manager.delete_experiment(keep_id)
    assert keep_artifacts.is_dir()
    assert manager.delete_experiment("missing") is False

    remove_id = manager.create_experiment("remove-artifacts")
    remove_artifacts = Path(manager.get_experiment(remove_id).artifact_dir)
    assert manager.delete_experiment(remove_id, delete_artifacts=True)
    assert not remove_artifacts.exists()

    unsafe_id = manager.create_experiment("unsafe")
    outside = tmp_path / "outside"
    outside.mkdir()
    manager.experiments[unsafe_id].artifact_dir = str(outside)
    manager._save_metadata()
    with pytest.raises(ValueError, match="outside"):
        manager.delete_experiment(unsafe_id, delete_artifacts=True)
    assert manager.get_experiment(unsafe_id) is not None
    assert outside.is_dir()


def test_artifact_cleanup_failure_does_not_restore_deleted_record(
    tmp_path,
    monkeypatch,
    caplog,
) -> None:
    manager = ExperimentManager(str(tmp_path))
    experiment_id = manager.create_experiment("cleanup-warning")
    original_rmtree = manager_module.shutil.rmtree
    monkeypatch.setattr(
        manager_module.shutil,
        "rmtree",
        lambda path, ignore_errors=False: (_ for _ in ()).throw(OSError("busy")),
    )

    assert manager.delete_experiment(experiment_id, delete_artifacts=True)
    assert manager.get_experiment(experiment_id) is None
    assert "busy" in caplog.text
    monkeypatch.setattr(manager_module.shutil, "rmtree", original_rmtree)


def test_csv_export_is_atomic_sorted_and_reports_failure(tmp_path, monkeypatch) -> None:
    manager = ExperimentManager(str(tmp_path / "repository"))
    first_id = manager.create_experiment("first", hyperparameters={"lr": 0.01})
    manager.complete_experiment(first_id, {"score": 0.875})
    destination = tmp_path / "exports" / "experiments.csv"

    exported = manager.export_experiment_csv(str(destination))

    content = exported.read_text(encoding="utf-8-sig")
    assert "Experiment ID,Name,Status" in content
    assert "score:0.8750" in content
    assert "lr:0.01" in content

    monkeypatch.setattr(manager_module, "atomic_write", lambda *args, **kwargs: False)
    with pytest.raises(OSError, match="export"):
        manager.export_experiment_csv(str(tmp_path / "failed.csv"))


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        (lambda manager: manager.create_experiment(" "), "name"),
        (lambda manager: manager.create_experiment("x", hyperparameters=[]), "hyperparameters"),
        (lambda manager: manager.create_experiment("x", tags="tag"), "tags"),
        (
            lambda manager: manager.update_experiment("missing", metrics={"score": True}),
            "numeric",
        ),
        (
            lambda manager: manager.update_experiment(
                "missing", metrics={"score": float("nan")}
            ),
            "finite",
        ),
        (
            lambda manager: manager.update_experiment("missing", metrics={" ": 1.0}),
            "names",
        ),
        (
            lambda manager: manager.update_experiment("missing", status="unknown"),
            "status",
        ),
        (lambda manager: manager.list_experiments(status="unknown"), "status"),
        (lambda manager: manager.get_best_experiment(" "), "metric"),
        (lambda manager: manager.get_best_experiment("score", mode="middle"), "mode"),
    ],
)
def test_public_validation_contracts(tmp_path, operation, message) -> None:
    manager = ExperimentManager(str(tmp_path))
    with pytest.raises((TypeError, ValueError), match=message):
        operation(manager)


def test_missing_update_reset_factory_default_and_context_contracts(tmp_path, monkeypatch) -> None:
    with pytest.raises(ValueError, match="experiments_dir"):
        ExperimentManager(" ")

    manager = create_experiment_manager(str(tmp_path / "explicit"))
    assert manager.update_experiment("missing") is False
    manager.create_experiment("session")
    manager.reset_statistics()
    assert manager.get_statistics()["session_created"] == 0

    with manager as entered:
        assert entered is manager

    config_module = importlib.import_module("yolov8.utils.config")

    monkeypatch.setattr(
        config_module,
        "get_config",
        lambda: type("Config", (), {"get": lambda self, key, default=None: str(tmp_path / "default")})(),
    )
    default_manager = create_experiment_manager()
    assert default_manager.experiments_dir == (tmp_path / "default").resolve()

    monkeypatch.setattr(
        config_module,
        "get_config",
        lambda: type("Config", (), {"get": lambda self, key, default=None: None})(),
    )
    with pytest.raises(KeyError, match="experiments.manager_dir"):
        create_experiment_manager()
