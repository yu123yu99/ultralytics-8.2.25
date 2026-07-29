from pathlib import Path

from yolov8.gui.widgets import project_health_page_installers as installer_module
from yolov8.gui.widgets.project_health_page_installers import install_depth_model


def test_depth_model_installer_reuses_cached_checkpoint(tmp_path):
    (tmp_path / "config.yaml").write_text(
        """
vision:
  depth:
    model_path: models/midas_v31.pt
""".strip(),
        encoding="utf-8",
    )
    checkpoint_dir = tmp_path / "yolov8" / "weights" / "hub" / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    cached_model = checkpoint_dir / "midas_v21_small_256.pt"
    cached_model.write_bytes(b"cached-depth-model")

    result = install_depth_model(project_root=tmp_path)

    installed_model = tmp_path / "yolov8" / "weights" / "midas_v21_small_256.pt"
    assert result.success is True
    assert result.source_path == cached_model.resolve()
    assert result.target_path == installed_model.resolve()
    assert result.stored_path == "yolov8/weights/midas_v21_small_256.pt"
    assert installed_model.read_bytes() == b"cached-depth-model"
    assert "model_path: yolov8/weights/midas_v21_small_256.pt" in (tmp_path / "config.yaml").read_text(
        encoding="utf-8"
    )


def test_depth_model_installer_can_trigger_loader_when_cache_missing(tmp_path):
    (tmp_path / "config.yaml").write_text(
        """
vision:
  depth:
    model_path: models/missing_midas.pt
""".strip(),
        encoding="utf-8",
    )
    created_configs = []

    class FakeDepthEstimator:
        def __init__(self, config):
            self.config = config
            created_configs.append(config)

        def load(self):
            checkpoint_dir = tmp_path / "yolov8" / "weights" / "hub" / "checkpoints"
            checkpoint_dir.mkdir(parents=True)
            (checkpoint_dir / "midas_v21_small_256.pt").write_bytes(b"downloaded-depth-model")

    result = install_depth_model(
        project_root=tmp_path,
        target_path=tmp_path / "models" / "missing_midas.pt",
        loader_cls=FakeDepthEstimator,
    )

    installed_model = tmp_path / "yolov8" / "weights" / "midas_v21_small_256.pt"
    assert result.success is True
    assert created_configs[0].get("vision.depth.model") == "midas"
    assert created_configs[0].get("vision.depth.device") == "cpu"
    assert installed_model.read_bytes() == b"downloaded-depth-model"
    assert result.stored_path == "yolov8/weights/midas_v21_small_256.pt"


def test_depth_model_installer_replaces_zero_byte_target_atomically(tmp_path):
    target = tmp_path / "yolov8" / "weights" / "midas_v21_small_256.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"")
    (tmp_path / "config.yaml").write_text(
        "vision:\n  depth:\n    model_path: yolov8/weights/midas_v21_small_256.pt\n",
        encoding="utf-8",
    )
    checkpoint_dir = target.parent / "hub" / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    cached_model = checkpoint_dir / target.name
    cached_model.write_bytes(b"valid-checkpoint")

    result = install_depth_model(project_root=tmp_path)

    assert result.success is True
    assert target.read_bytes() == b"valid-checkpoint"
    assert not list(target.parent.glob(f".{target.name}.staging-*"))


def test_depth_model_installer_ignores_zero_byte_cache(tmp_path):
    (tmp_path / "config.yaml").write_text(
        "vision:\n  depth:\n    model_path: models/missing.pt\n",
        encoding="utf-8",
    )
    checkpoint_dir = tmp_path / "yolov8" / "weights" / "hub" / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "midas_v21_small_256.pt"
    checkpoint.write_bytes(b"")
    load_calls = []

    class FakeDepthEstimator:
        def __init__(self, config):
            self.config = config

        def load(self):
            load_calls.append(True)
            checkpoint.write_bytes(b"downloaded-checkpoint")

    result = install_depth_model(
        project_root=tmp_path,
        loader_cls=FakeDepthEstimator,
    )

    assert result.success is True
    assert load_calls == [True]
    assert result.target_path.read_bytes() == b"downloaded-checkpoint"


def test_depth_model_installer_cleans_partial_copy_on_failure(
    tmp_path,
    monkeypatch,
):
    (tmp_path / "config.yaml").write_text(
        "vision:\n  depth:\n    model_path: models/missing.pt\n",
        encoding="utf-8",
    )
    checkpoint_dir = tmp_path / "yolov8" / "weights" / "hub" / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    cached_model = checkpoint_dir / "midas_v21_small_256.pt"
    cached_model.write_bytes(b"valid-checkpoint")

    def fail_after_partial_copy(source, target):
        Path(target).write_bytes(b"partial")
        raise OSError("copy interrupted")

    monkeypatch.setattr(installer_module.shutil, "copy2", fail_after_partial_copy)

    result = install_depth_model(project_root=tmp_path)

    install_target = tmp_path / "yolov8" / "weights" / cached_model.name
    assert result.success is False
    assert "copy interrupted" in result.message
    assert install_target.exists() is False
    assert not list(install_target.parent.glob(f".{install_target.name}.staging-*"))
    assert "model_path: models/missing.pt" in (
        tmp_path / "config.yaml"
    ).read_text(encoding="utf-8")
