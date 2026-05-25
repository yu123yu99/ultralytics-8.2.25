from pathlib import Path

from tools.traffic_intersection import run_train_profile


def test_train_profile_model_resolution_uses_project_weight_dirs(tmp_path, monkeypatch):
    weights_dir = tmp_path / "yolov8" / "weights"
    weights_dir.mkdir(parents=True)
    model_path = weights_dir / "demo.pt"
    model_path.write_text("fake", encoding="utf-8")

    monkeypatch.setattr(run_train_profile, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(run_train_profile, "WEIGHT_SEARCH_DIRS", (tmp_path / "weights", weights_dir))

    assert Path(run_train_profile._resolve_model_path("demo.pt")) == model_path.resolve()


def test_run_profile_resolves_relative_paths_from_project_root(tmp_path, monkeypatch):
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir(parents=True)
    model_path = weights_dir / "demo.pt"
    model_path.write_text("fake", encoding="utf-8")
    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text(
        "\n".join(
            [
                "recommended_model: demo.pt",
                "alternate_models:",
                "  - other.pt",
                "data: datasets/demo/data.yaml",
                "project: runs/demo",
                "epochs: 1",
            ]
        ),
        encoding="utf-8",
    )
    calls = {}

    class FakeYOLO:
        def __init__(self, model):
            calls["model"] = model

        def train(self, **profile):
            calls["profile"] = profile

    monkeypatch.setattr(run_train_profile, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(run_train_profile, "WEIGHT_SEARCH_DIRS", (weights_dir,))
    monkeypatch.setattr(run_train_profile, "YOLO", FakeYOLO)

    run_train_profile.run_profile(profile_path)

    assert Path(calls["model"]) == model_path.resolve()
    assert calls["profile"]["data"] == str((tmp_path / "datasets" / "demo" / "data.yaml").resolve())
    assert calls["profile"]["project"] == str((tmp_path / "runs" / "demo").resolve())
