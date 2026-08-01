from pathlib import Path
from types import SimpleNamespace

import pytest

from runtime_isolation import TEST_PYTEST_TEMP_ROOT
from yolov8.adapters import yolo_ecosystem_bridge_runtime_helpers as runtime_helpers
from yolov8.adapters.yolo_ecosystem_bridge_predict import (
    _ecosystem_predict_project_dir,
)
from yolov8.utils import ops_feature_hub_compat_paths as ops_paths
from yolov8.utils.common import path as path_module
from yolov8.utils.eval_report import EvalReportGenerator
from yolov8.utils.system.config_snapshot import ConfigSnapshotManager


def test_pytest_temp_path_stays_outside_project(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[2]

    with pytest.raises(ValueError):
        tmp_path.resolve().relative_to(project_root)

    assert tmp_path.resolve().relative_to(TEST_PYTEST_TEMP_ROOT.resolve())


def test_default_runtime_outputs_follow_configured_output_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "configured-runs"
    helper = SimpleNamespace(get_output_root=lambda *, create=False: output_root)
    monkeypatch.setattr(path_module, "get_path_helper", lambda: helper)
    monkeypatch.setattr(runtime_helpers, "get_path_helper", lambda: helper)

    assert Path(runtime_helpers._ecosystem_project_dir("train")) == output_root / "train"
    assert Path(runtime_helpers._ecosystem_project_dir("val")) == output_root / "val"
    assert Path(_ecosystem_predict_project_dir()) == output_root / "predict"
    assert EvalReportGenerator().eval_results_dir == output_root / "eval_results"
    assert ConfigSnapshotManager().snapshots_dir == output_root / "config_snapshots"
    assert ops_paths._ops_center_dir() == output_root / "ops_center"


def test_runtime_output_paths_preserve_explicit_overrides(
    tmp_path: Path,
) -> None:
    explicit_eval = tmp_path / "eval"
    explicit_snapshots = tmp_path / "snapshots"

    assert EvalReportGenerator(explicit_eval).eval_results_dir == explicit_eval
    assert ConfigSnapshotManager(explicit_snapshots).snapshots_dir == explicit_snapshots
    assert ops_paths._ops_center_dir(tmp_path) == tmp_path / "runs" / "ops_center"


def test_ecosystem_project_dir_rejects_unknown_output_kind() -> None:
    with pytest.raises(ValueError, match="Unsupported ecosystem output kind"):
        runtime_helpers._ecosystem_project_dir("export")
