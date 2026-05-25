from pathlib import Path

import yolov8.download_models as download_models_module


class _FakeModel:
    def __init__(self, name: str):
        self.name = name


def test_download_models_uses_env_configured_directory(monkeypatch, tmp_path):
    target_dir = tmp_path / "weights"
    seen = []
    start_cwd = Path.cwd()

    monkeypatch.setenv("YOLO_MODEL_DOWNLOAD_DIR", str(target_dir))
    monkeypatch.setattr(
        download_models_module,
        "DOWNLOAD_CONFIG",
        {"versions": ["yolov8"], "sizes": ["n"], "tasks": [""]},
    )
    monkeypatch.setattr(download_models_module, "YOLO", lambda name: seen.append((name, Path.cwd())) or _FakeModel(name))

    success, failed = download_models_module.download_models()

    assert (success, failed) == (1, 0)
    assert target_dir.exists()
    assert seen == [("yolov8n.pt", target_dir)]
    assert Path.cwd() == start_cwd


def test_download_models_accepts_explicit_relative_target(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(download_models_module, "_project_root", lambda: tmp_path)
    monkeypatch.setattr(
        download_models_module,
        "DOWNLOAD_CONFIG",
        {"versions": ["yolo11"], "sizes": ["s"], "tasks": [""]},
    )
    monkeypatch.setattr(download_models_module, "YOLO", lambda name: seen.append((name, Path.cwd())) or _FakeModel(name))

    success, failed = download_models_module.download_models("models")

    assert (success, failed) == (1, 0)
    assert seen == [("yolo11s.pt", tmp_path / "models")]
