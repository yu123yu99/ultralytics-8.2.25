import importlib
from pathlib import Path

from support.tools import end_to_end_check as check_module
from support.tools.end_to_end_check import resolve_repo_root


def test_end_to_end_check_resolves_repository_root() -> None:
    expected_root = Path(__file__).resolve().parents[2]

    assert resolve_repo_root() == expected_root


def test_end_to_end_check_resolves_root_from_equivalent_script_path(
    tmp_path: Path,
) -> None:
    script_path = tmp_path / "repo" / "support" / "tools" / "check.py"

    assert resolve_repo_root(script_path) == tmp_path / "repo"


def test_end_to_end_check_allows_interactive_dataset_selection(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    config_module = importlib.import_module("yolov8.utils.config")
    dataset_registry = importlib.import_module("yolov8.utils.dataset_registry")

    config_path = tmp_path / "config.yaml"
    model_path = tmp_path / "weights" / "model.pt"
    config_path.write_text("{}\n", encoding="utf-8")
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"weights")

    class _Config:
        values = {
            "paths.output": "runs",
            "model.type": "weights/model.pt",
            "model.paths.train": "weights/model.pt",
            "training.epochs": 1,
            "training.batch_size": 1,
            "training.learning_rate": 0.01,
        }

        def __init__(self, selected_path):
            assert Path(selected_path) == config_path
            self.config_path = str(config_path)

        def get(self, key, default=None):
            return self.values.get(key, default)

    monkeypatch.setattr(check_module, "resolve_repo_root", lambda: tmp_path)
    monkeypatch.setattr(config_module, "ConfigManager", _Config)
    monkeypatch.setattr(
        dataset_registry,
        "resolve_active_dataset_config",
        lambda **_kwargs: "",
    )

    assert check_module.main() == 0
    output = capsys.readouterr().out
    assert "PASS (WITH WARNINGS)" in output
    assert "No active dataset configured" in output
