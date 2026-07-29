from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)

    def save(self, path: str | Path) -> None:
        Path(path).write_text("deployment: {}\n", encoding="utf-8")


class TestLogger:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.infos: list[str] = []
        self.warnings: list[str] = []

    def error(self, message, *args, **_kwargs) -> None:
        self.errors.append(str(message) % args if args else str(message))

    def info(self, message, *args, **_kwargs) -> None:
        self.infos.append(str(message) % args if args else str(message))

    def warning(self, message, *args, **_kwargs) -> None:
        self.warnings.append(str(message) % args if args else str(message))


def _import_script(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_dataset_validators_coerce_config_strings_and_nonfinite_values(
    tmp_path,
) -> None:
    from yolov8.data.dataset_validator import DatasetPurityValidator
    from yolov8.data.validators.dataset_validator import DatasetValidator

    root = tmp_path / "dataset"
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    (images / "frame.jpg").write_bytes(b"x" * 32)
    (labels / "frame.txt").write_text("0 1.5 0.5 0.2 0.2\n", encoding="utf-8")

    validator = DatasetValidator(
        DictConfig(
            {
                "data_pipeline.dataset_validation.check_label_bounds": "false",
                "data_pipeline.dataset_validation.check_empty_images": "off",
                "data_pipeline.dataset_validation.check_orphan_files": "no",
                "data_pipeline.dataset_validation.max_workers": "inf",
                "data_pipeline.image.extensions": (
                    "jpg,png;webp"
                ),
                "data_pipeline.dataset_validation.min_image_size_bytes": "1",
                "data.num_classes": "inf",
            }
        )
    )
    report = validator.validate(str(root))

    assert validator._max_workers == 4
    assert validator._img_exts == {".jpg", ".png", ".webp"}
    assert report["total_images"] == 1
    assert report["errors"] == []

    (labels / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    purity = DatasetPurityValidator(
        cfg=DictConfig(
            {
                "data.num_classes": "nan",
                "data_pipeline.dataset_validation.min_image_size_bytes": "8",
                "data_pipeline.image.extensions": "jpg png",
            }
        )
    )
    purity_report = purity.validate_strict(str(root))

    assert purity._num_classes == 80
    assert purity._min_img_bytes == 8
    assert purity_report["total_images"] == 1
    assert purity_report["has_critical_errors"] is False


def test_packager_generated_script_accepts_model_directories(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    from yolov8.deployment.packaging_utils import DeploymentPackager

    monkeypatch.chdir(tmp_path)
    model_dir = tmp_path / "openvino_model"
    model_dir.mkdir()
    (model_dir / "model.xml").write_text("<net />", encoding="utf-8")
    package_root = tmp_path / "deploy_package"
    packager = DeploymentPackager(
        DictConfig({"deployment.package_dir": str(package_root)}),
        TestLogger(),
    )

    package_dir = Path(
        packager.create_package(
            model_dir,
            package_name="ov_pkg",
            include_dependencies=False,
        )
    )
    module = _import_script(
        package_dir / "scripts" / "run_deployment.py",
        "generated_directory_deployment_script",
    )

    loaded_paths: list[str] = []

    class FakeYOLO:
        def __init__(self, model_path: str) -> None:
            loaded_paths.append(model_path)

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(__version__="test"),
    )
    module.load_yolo = lambda: FakeYOLO

    assert package_dir.resolve() == package_root / "ov_pkg"
    assert (
        module.model_path_exists(
            package_dir / "models" / "model_openvino_model",
        )
        is True
    )
    assert module.main(["--verify-only"]) == 0
    assert Path(loaded_paths[0]).name == "model_openvino_model"
    assert "Model load verification succeeded" in capsys.readouterr().out


def test_deployer_positive_int_rejects_nonfinite_config_values() -> None:
    from yolov8.deployment.deployer import _positive_int

    assert _positive_int("inf", 7) == 7
    assert _positive_int("nan", 7) == 7
    assert _positive_int("3.9", 7) == 3
    assert _positive_int(0, 7) == 7
