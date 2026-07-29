from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
import yaml

import yolov8.utils.experiment_comparison_tool as comparison_module
from yolov8.utils.experiment_comparison_config import ExperimentComparisonSettings
from yolov8.utils.experiment_comparison_models import ComparisonResult, ExperimentResult
from yolov8.utils.experiment_comparison_reporting import render_comparison_report
from yolov8.utils.experiment_comparison_storage import ExperimentResultLoader
from yolov8.utils.experiment_comparison_tool import (
    ExperimentComparisonTool,
    create_experiment_comparison_tool,
)
from yolov8.utils.experiment_manager import ExperimentManager


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)
BASE_CONFIG = {
    "experiment_comparison": {
        "experiments_dir": "runs/experiments",
        "primary_metric": "map50",
        "repository_filename": "experiments_metadata.json",
        "legacy_metadata_filename": "experiment_metadata.json",
        "legacy_results_filename": "results.json",
        "model_patterns": ["weights/best*.pt", "best*.pt", "**/best*.pt"],
        "minimize_metric_tokens": [
            "loss",
            "error",
            "latency",
            "time",
            "duration",
            "size",
            "memory",
        ],
        "metric_directions": {},
        "report_precision": 4,
    }
}


def _config(**overrides):
    section = dict(BASE_CONFIG["experiment_comparison"])
    section.update(overrides)
    return {"experiment_comparison": section}


def _experiment(
    experiment_id: str,
    *,
    name: str | None = None,
    metrics: dict | None = None,
    config: dict | None = None,
    training_time: float = 1.0,
    timestamp: str = "",
    model_path: str | None = None,
) -> ExperimentResult:
    return ExperimentResult(
        experiment_id=experiment_id,
        experiment_name=name or experiment_id,
        config={} if config is None else config,
        metrics={} if metrics is None else metrics,
        training_time=training_time,
        timestamp=timestamp,
        model_path=model_path,
    )


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_configuration_is_synchronized_and_default_factory_loads(tmp_path, monkeypatch) -> None:
    sections = [
        yaml.safe_load((PROJECT_ROOT / relative).read_text(encoding="utf-8"))[
            "experiment_comparison"
        ]
        for relative in CONFIG_FILES
    ]
    assert all(section == sections[0] for section in sections[1:])

    settings = ExperimentComparisonSettings.from_config()
    assert settings.primary_metric == "map50"
    assert settings.direction_for("metrics/mAP50(B)") == "maximize"
    assert settings.direction_for("train/box_loss") == "minimize"

    monkeypatch.chdir(tmp_path)
    tool = create_experiment_comparison_tool(config=BASE_CONFIG)
    assert tool.experiments_dir == (tmp_path / "runs/experiments").resolve()


def test_configuration_supports_flat_and_getter_sources() -> None:
    flat = {
        f"experiment_comparison.{name}": value
        for name, value in BASE_CONFIG["experiment_comparison"].items()
    }
    flat["experiment_comparison.metric_directions"] = {
        "accuracy": "minimize",
        "LOSS": "maximize",
    }
    settings = ExperimentComparisonSettings.from_config(flat)
    assert settings.direction_for("accuracy") == "minimize"
    assert settings.direction_for("loss") == "maximize"

    class KeywordGetter:
        def get(self, key, *, default):
            return flat.get(key, default)

    assert ExperimentComparisonSettings.from_config(KeywordGetter()) == settings

    class PositionalGetter:
        def get(self, key, default):
            return flat.get(key, default)

    assert ExperimentComparisonSettings.from_config(PositionalGetter()) == settings


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"experiments_dir": ""}, "non-empty string"),
        ({"repository_filename": "../records.json"}, "plain filename"),
        ({"repository_filename": "/records.json"}, "plain filename"),
        ({"model_patterns": "best.pt"}, "string sequence"),
        ({"model_patterns": []}, "unique values"),
        ({"model_patterns": ["best.pt", "best.pt"]}, "unique values"),
        ({"model_patterns": ["../best.pt"]}, "stay inside"),
        ({"report_precision": True}, "integer from 0 to 10"),
        ({"report_precision": 2.5}, "integer from 0 to 10"),
        ({"report_precision": 11}, "integer from 0 to 10"),
        ({"metric_directions": []}, "mapping"),
        ({"metric_directions": {"loss": "small"}}, "maximize or minimize"),
        (
            {"metric_directions": {"loss": "minimize", "LOSS": "maximize"}},
            "duplicate metric",
        ),
        ({"minimize_metric_tokens": [1]}, "non-empty string"),
        (
            {"minimize_metric_tokens": ["loss", "LOSS"]},
            "unique after normalization",
        ),
    ],
)
def test_configuration_rejects_invalid_values(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        ExperimentComparisonSettings.from_config(_config(**overrides))


def test_configuration_rejects_missing_and_invalid_sources() -> None:
    with pytest.raises(ValueError, match="Missing experiment comparison config"):
        ExperimentComparisonSettings.from_config({})
    with pytest.raises(TypeError, match=r"provide get\(\)"):
        ExperimentComparisonSettings.from_config(object())
    with pytest.raises(ValueError, match="non-empty string"):
        ExperimentComparisonSettings.from_config(
            _config(metric_directions={1: "maximize"})
        )
    settings = ExperimentComparisonSettings.from_config(BASE_CONFIG)
    with pytest.raises(ValueError, match="non-empty string"):
        settings.direction_for("")


def test_experiment_result_normalizes_and_defensively_copies() -> None:
    config = {"nested": {"value": 1}}
    metrics = {" map50 ": 1}
    experiment = ExperimentResult(
        " id ",
        " name ",
        config,
        metrics,
        2,
        " 2026-01-01 ",
        " model.pt ",
    )
    config["nested"]["value"] = 2
    metrics["map50"] = 0
    assert experiment.experiment_id == "id"
    assert experiment.experiment_name == "name"
    assert experiment.config == {"nested": {"value": 1}}
    assert experiment.metrics == {"map50": 1.0}
    assert experiment.training_time == 2.0
    assert experiment.timestamp == "2026-01-01"
    assert experiment.model_path == "model.pt"


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        ("experiment_id", "", ValueError, "experiment_id"),
        ("experiment_name", None, ValueError, "experiment_name"),
        ("config", [], TypeError, "config"),
        ("metrics", [], TypeError, "metrics"),
        ("metrics", {"": 1}, ValueError, "metric name"),
        ("metrics", {"x": True}, ValueError, "finite number"),
        ("metrics", {"x": "1"}, ValueError, "finite number"),
        ("metrics", {"x": float("nan")}, ValueError, "finite number"),
        (
            "metrics",
            {" x ": 1, "x": 2},
            ValueError,
            "Duplicate metric name",
        ),
        ("training_time", True, ValueError, "training_time"),
        ("training_time", "1", ValueError, "training_time"),
        ("training_time", float("inf"), ValueError, "training_time"),
        ("training_time", -1, ValueError, "training_time"),
        ("timestamp", 1, TypeError, "timestamp"),
        ("model_path", "", ValueError, "model_path"),
    ],
)
def test_experiment_result_rejects_invalid_fields(field, value, error, message) -> None:
    kwargs = {
        "experiment_id": "id",
        "experiment_name": "name",
        "config": {},
        "metrics": {},
        "training_time": 1,
        "timestamp": "",
        "model_path": None,
    }
    kwargs[field] = value
    with pytest.raises(error, match=message):
        ExperimentResult(**kwargs)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("experiments", (), "experiments"),
        ("experiments", [object()], "experiments"),
        ("best_by_metric", [], "best_by_metric"),
        ("best_by_metric", {"x": object()}, "best_by_metric"),
        ("best_overall", object(), "best_overall"),
        ("comparison_table", {}, "comparison_table"),
        ("comparison_table", [object()], "comparison_table"),
        ("recommendations", (), "recommendations"),
        ("recommendations", [1], "recommendations"),
    ],
)
def test_comparison_result_rejects_invalid_fields(field, value, message) -> None:
    experiment = _experiment("id")
    kwargs = {
        "experiments": [experiment],
        "best_by_metric": {},
        "best_overall": None,
        "comparison_table": [],
        "recommendations": [],
    }
    kwargs[field] = value
    with pytest.raises(TypeError, match=message):
        ComparisonResult(**kwargs)


def test_comparison_result_copies_mutable_containers() -> None:
    experiment = _experiment("id")
    rows = [{"experiment_name": "id"}]
    recommendations = ["one"]
    result = ComparisonResult([experiment], {}, None, rows, recommendations)
    rows[0]["experiment_name"] = "changed"
    recommendations.append("two")
    assert result.comparison_table == [{"experiment_name": "id"}]
    assert result.recommendations == ["one"]


def test_loader_supports_experiment_manager_repository(tmp_path) -> None:
    manager = ExperimentManager(str(tmp_path))
    experiment_id = manager.create_experiment(
        "canonical",
        hyperparameters={"lr0": 0.01},
    )
    manager.complete_experiment(experiment_id, {"map50": 0.8, "box_loss": 0.2})

    tool = ExperimentComparisonTool(str(tmp_path), config=BASE_CONFIG)
    loaded = tool.load_experiments()
    assert [item.experiment_id for item in loaded] == [experiment_id]
    assert loaded[0].experiment_name == "canonical"
    assert loaded[0].config == {"lr0": 0.01}
    assert loaded[0].metrics == {"map50": 0.8, "box_loss": 0.2}


def test_loader_combines_repository_and_legacy_layouts_deterministically(tmp_path) -> None:
    canonical_artifacts = tmp_path / "artifacts" / "canonical" / "weights"
    canonical_artifacts.mkdir(parents=True)
    canonical_model = canonical_artifacts / "best-z.pt"
    canonical_model.write_bytes(b"model")
    _write_json(
        tmp_path / "experiments_metadata.json",
        {
            "experiments": [
                {
                    "experiment_id": "canonical",
                    "name": "Canonical",
                    "created_at": "2026-01-02",
                    "hyperparameters": {"batch": 8},
                    "metrics": {"map50": 0.8},
                    "artifact_dir": str(canonical_artifacts.parent),
                },
                {
                    "experiment_id": "outside",
                    "name": "Outside",
                    "created_at": "2026-01-03",
                    "hyperparameters": {},
                    "metrics": {},
                    "artifact_dir": str(tmp_path.parent),
                    "model_path": "explicit.pt",
                },
                {"experiment_id": "", "name": "invalid"},
                {
                    "experiment_id": "canonical",
                    "name": "duplicate",
                    "metrics": {},
                },
                "invalid",
            ]
        },
    )
    legacy = tmp_path / "legacy"
    _write_json(
        legacy / "experiment_metadata.json",
        {
            "name": "Legacy",
            "config": {"lr0": 0.001},
            "training_time": 2,
            "timestamp": "2026-01-01",
        },
    )
    _write_json(
        legacy / "results.json",
        {"metrics": {"map50": 0.7}, "training_time": 99},
    )
    nested_model = legacy / "weights" / "best-a.pt"
    nested_model.parent.mkdir()
    nested_model.write_bytes(b"model")
    (tmp_path / "ignored.txt").write_text("ignored", encoding="utf-8")
    (tmp_path / "no-metadata").mkdir()
    _write_json(tmp_path / "broken" / "experiment_metadata.json", [])

    tool = ExperimentComparisonTool(str(tmp_path), config=BASE_CONFIG)
    loaded = tool.load_experiments()
    assert [item.experiment_id for item in loaded] == [
        "legacy",
        "canonical",
        "outside",
    ]
    by_id = {item.experiment_id: item for item in loaded}
    assert by_id["canonical"].model_path == str(canonical_model)
    assert by_id["outside"].model_path == "explicit.pt"
    assert by_id["legacy"].model_path == str(nested_model)
    assert by_id["legacy"].training_time == 2.0

    requested = tool.load_experiments(["outside", "legacy", "outside", "missing"])
    assert [item.experiment_id for item in requested] == ["outside", "legacy"]
    assert tool.load_experiments([]) == []


@pytest.mark.parametrize("payload", ["{", [], {"experiments": {}}])
def test_loader_ignores_invalid_repository_and_loads_legacy(tmp_path, payload) -> None:
    repository = tmp_path / "experiments_metadata.json"
    if isinstance(payload, str):
        repository.write_text(payload, encoding="utf-8")
    else:
        _write_json(repository, payload)
    _write_json(
        tmp_path / "legacy" / "experiment_metadata.json",
        {"name": "Legacy", "metrics": {"map50": 0.5}},
    )
    tool = ExperimentComparisonTool(str(tmp_path), config=BASE_CONFIG)
    assert [item.experiment_id for item in tool.load_experiments()] == ["legacy"]


def test_loader_handles_missing_non_directory_and_invalid_ids(tmp_path) -> None:
    missing = ExperimentComparisonTool(str(tmp_path / "missing"), config=BASE_CONFIG)
    assert missing.load_experiments() == []
    file_path = tmp_path / "file"
    file_path.write_text("x", encoding="utf-8")
    assert ExperimentComparisonTool(str(file_path), config=BASE_CONFIG).load_experiments() == []
    tool = ExperimentComparisonTool(str(tmp_path), config=BASE_CONFIG)
    with pytest.raises(TypeError, match="sequence"):
        tool.load_experiments("id")
    with pytest.raises(TypeError, match="sequence"):
        tool.load_experiments(1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        tool.load_experiments([""])


def test_loader_legacy_fallback_fields_and_model_validation(tmp_path) -> None:
    legacy = tmp_path / "legacy"
    _write_json(
        legacy / "experiment_metadata.json",
        {
            "hyperparameters": {"batch_size": 4},
            "metrics": {"map50": 0.4},
            "created_at": "2026-01-01",
            "model_path": "provided.pt",
        },
    )
    experiment = ExperimentComparisonTool(
        str(tmp_path),
        config=BASE_CONFIG,
    ).load_experiments()[0]
    assert experiment.experiment_name == "legacy"
    assert experiment.config == {"batch_size": 4}
    assert experiment.model_path == "provided.pt"

    _write_json(
        tmp_path / "bad-model" / "experiment_metadata.json",
        {"metrics": {}, "model_path": ""},
    )
    loaded = ExperimentComparisonTool(str(tmp_path), config=BASE_CONFIG).load_experiments()
    assert [item.experiment_id for item in loaded] == ["legacy"]


def test_storage_private_boundary_helpers(tmp_path, monkeypatch) -> None:
    settings = ExperimentComparisonSettings.from_config(BASE_CONFIG)
    loader = ExperimentResultLoader(settings, logging.getLogger("test"))
    root = tmp_path / "root"
    artifact = root / "artifacts" / "id"
    artifact.mkdir(parents=True)

    assert loader._artifact_directory(root, None) is None
    assert loader._artifact_directory(root, "") is None
    with pytest.raises(TypeError, match="artifact_dir"):
        loader._artifact_directory(root, 1)
    assert loader._artifact_directory(root, artifact) == artifact.resolve()
    assert loader._artifact_directory(root, tmp_path.parent) is None

    monkeypatch.chdir(tmp_path)
    assert loader._artifact_directory(root, "root/artifacts/id") == artifact.resolve()
    assert loader._artifact_directory(root, "artifacts/id") == artifact.resolve()
    assert loader._model_path(None, [None, tmp_path / "missing"]) is None
    with pytest.raises(ValueError, match="model_path"):
        loader._model_path("", [])
    with pytest.raises(TypeError, match="JSON root"):
        loader._json_object(_write_json_return(tmp_path / "list.json", []))


def test_storage_handles_directory_enumeration_failure(tmp_path, monkeypatch) -> None:
    settings = ExperimentComparisonSettings.from_config(BASE_CONFIG)
    loader = ExperimentResultLoader(settings, logging.getLogger("test"))
    original_iterdir = Path.iterdir

    def failing_iterdir(path):
        if path == tmp_path:
            raise OSError("denied")
        return original_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", failing_iterdir)
    assert loader.load(tmp_path, None) == []


def _write_json_return(path: Path, payload) -> Path:
    _write_json(path, payload)
    return path


def test_compare_ranks_metric_directions_missing_values_and_ties(tmp_path) -> None:
    tool = ExperimentComparisonTool(str(tmp_path), config=BASE_CONFIG)
    first = _experiment(
        "b",
        name="First",
        metrics={"map50": 0.8, "box_loss": 0.2},
        config={"lr0": 0, "batch": 16},
        training_time=2,
    )
    second = _experiment(
        "a",
        name="Second",
        metrics={"map50": 0.8, "box_loss": 0.3, "precision": 0.9},
        training_time=1,
    )
    missing = _experiment(
        "c",
        name="Missing",
        metrics={"box_loss": -1.0},
        training_time=0,
    )
    result = tool.compare_experiments([first, second, missing])
    assert result.best_overall is second
    assert result.best_by_metric["map50"] is second
    assert result.best_by_metric["box_loss"] is missing
    assert result.best_by_metric["precision"] is second
    assert result.comparison_table[2]["map50"] is None
    assert result.comparison_table[0]["precision"] is None
    assert any("最佳学习率: 0" in item for item in result.recommendations) is False
    assert any("最快训练" in item for item in result.recommendations) is False
    assert any("不同指标" in item for item in result.recommendations)


def test_compare_recommendations_and_metric_override(tmp_path) -> None:
    config = _config(metric_directions={"score": "minimize"})
    tool = ExperimentComparisonTool(str(tmp_path), config=config)
    best = _experiment(
        "best",
        name="Best",
        metrics={"score": 1},
        config={"learning_rate": 0.01, "batch_size": 8},
        training_time=3,
    )
    fast = _experiment("fast", name="Fast", metrics={"score": 2}, training_time=1)
    result = tool.compare_experiments([best, fast], primary_metric="score")
    assert result.best_overall is best
    assert result.recommendations == [
        "最佳学习率: 0.01 (来自实验 Best)",
        "最佳批次大小: 8 (来自实验 Best)",
        "最快训练: Fast (1.0小时)",
    ]

    no_primary = tool.compare_experiments([fast], primary_metric="map50")
    assert no_primary.best_overall is None
    assert no_primary.recommendations == [
        "未找到主指标 map50，无法选出总体最佳实验"
    ]


def test_compare_empty_and_validation_paths(tmp_path) -> None:
    tool = ExperimentComparisonTool(str(tmp_path), config=BASE_CONFIG)
    assert tool.compare_experiments([]) == ComparisonResult([], {}, None, [], [])
    assert tool._generate_recommendations([], {}, None) == []
    assert tool._first_config_value({"x": None, "y": 0}, ("x", "y")) == 0
    assert tool._first_config_value({}, ("x",)) is None

    with pytest.raises(TypeError, match="sequence"):
        tool.compare_experiments("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="sequence"):
        tool.compare_experiments(1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="only ExperimentResult"):
        tool.compare_experiments([object()])  # type: ignore[list-item]
    duplicate = _experiment("same")
    with pytest.raises(ValueError, match="unique"):
        tool.compare_experiments([duplicate, duplicate])
    with pytest.raises(ValueError, match="primary_metric"):
        tool.compare_experiments([duplicate], "")
    with pytest.raises(ValueError, match="primary_metric"):
        tool.compare_experiments([duplicate], 1)  # type: ignore[arg-type]


def test_tool_rejects_invalid_directory(tmp_path) -> None:
    with pytest.raises(ValueError, match="experiments_dir"):
        ExperimentComparisonTool("", config=BASE_CONFIG)
    with pytest.raises(ValueError, match="experiments_dir"):
        ExperimentComparisonTool(1, config=BASE_CONFIG)  # type: ignore[arg-type]
    tool = create_experiment_comparison_tool(
        str(tmp_path),
        logging.getLogger("factory"),
        config=BASE_CONFIG,
    )
    assert isinstance(tool, ExperimentComparisonTool)


def test_report_is_deterministic_marks_missing_and_writes_atomically(tmp_path) -> None:
    tool = ExperimentComparisonTool(str(tmp_path), config=BASE_CONFIG)
    result = tool.compare_experiments(
        [
            _experiment("one", name="One", metrics={"z": 1, "a": 0.5}, training_time=0),
            _experiment("two", name="Two", metrics={"a": 0.6}, training_time=1),
        ],
        primary_metric="a",
    )
    output = tmp_path / "reports" / "comparison.txt"
    report = tool.generate_comparison_report(result, str(output))
    assert output.read_text(encoding="utf-8") == report
    assert tool.generate_comparison_report(result) == report
    assert tool.generate_comparison_report(result, str(output)) == report
    assert report.index("a:") < report.index("z:")
    assert "One | 未记录 | 0.5000 | 1.0000" in report
    assert "Two | 1.00 小时 | 0.6000 | -" in report
    assert "  - 不同指标" in report


def test_empty_report_and_report_validation(tmp_path, monkeypatch) -> None:
    empty = ComparisonResult([], {}, None, [], [])
    report = render_comparison_report(empty, precision=0)
    assert "无可用指标" in report
    assert "无实验" in report
    with pytest.raises(TypeError, match="ComparisonResult"):
        render_comparison_report(object(), precision=4)  # type: ignore[arg-type]
    for precision in (True, 1.5, -1, 11):
        with pytest.raises(ValueError, match="precision"):
            render_comparison_report(empty, precision=precision)  # type: ignore[arg-type]

    tool = ExperimentComparisonTool(str(tmp_path), config=BASE_CONFIG)
    with pytest.raises(ValueError, match="output_path"):
        tool.generate_comparison_report(empty, "")
    with pytest.raises(ValueError, match="output_path"):
        tool.generate_comparison_report(empty, 1)  # type: ignore[arg-type]
    with pytest.raises(IsADirectoryError, match="directory"):
        tool.generate_comparison_report(empty, str(tmp_path))
    monkeypatch.setattr(comparison_module, "atomic_write", lambda *args, **kwargs: False)
    with pytest.raises(OSError, match="atomically write"):
        tool.generate_comparison_report(empty, str(tmp_path / "failed.txt"))
