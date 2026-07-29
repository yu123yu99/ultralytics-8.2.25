from __future__ import annotations

import os

import pytest


class BadPathLike(os.PathLike):
    def __fspath__(self):
        raise TypeError("bad path")


class Logger:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.infos: list[str] = []
        self.warnings: list[str] = []

    def debug(self, *_args, **_kwargs) -> None:
        return None

    def error(self, message, *args, **_kwargs) -> None:
        self.errors.append(str(message) % args if args else str(message))

    def info(self, message, *args, **_kwargs) -> None:
        self.infos.append(str(message) % args if args else str(message))

    def warning(self, message, *args, **_kwargs) -> None:
        self.warnings.append(str(message) % args if args else str(message))


class CallableBackend:
    def __init__(self) -> None:
        self.was_called_as_provider = False

    def __call__(self):
        self.was_called_as_provider = True
        raise RuntimeError("backend object must not be invoked as provider")

    def analyze_image(self, image_path: str, prompt: str) -> str:
        assert image_path == "image.jpg"
        assert "scene risk" in prompt
        return '{"level":"low","reason":"clear","threat_type":"none"}'


def test_packager_rejects_bad_or_empty_package_root() -> None:
    from yolov8.deployment.packaging_utils import DeploymentPackager

    with pytest.raises(ValueError, match="deployment.package_dir"):
        DeploymentPackager._resolve_package_root(BadPathLike())
    with pytest.raises(ValueError, match="deployment.package_dir"):
        DeploymentPackager._resolve_package_root("")


def test_workflow_utils_reject_empty_and_bad_paths(monkeypatch, tmp_path):
    from yolov8.core.experimental import workflow_utils

    logger = Logger()
    workflow_utils._CTX = (None, logger, None)
    assert workflow_utils.create_directory("") is False
    assert logger.errors
    assert workflow_utils.check_file_exists(None) is False

    def boom(*_args, **_kwargs):
        raise RuntimeError("fs helper failed")

    helper_module = type(
        "Helper",
        (),
        {"ensure_file_exists": staticmethod(boom)},
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "yolov8.utils.common.file",
        helper_module,
    )
    assert workflow_utils.check_file_exists(tmp_path / "missing.txt") is False


def test_vlm_structured_uses_callable_backend_without_invoking_it() -> None:
    from yolov8.vlm.vlm_manager import VLMManager
    from yolov8.vlm.vlm_schema import RiskAssessment

    backend = CallableBackend()
    manager = object.__new__(VLMManager)
    manager.backend = backend
    manager.logger = Logger()
    manager._get_backend_instance = lambda _backend_type: None

    result = manager.analyze_structured(
        "image.jpg",
        "scene risk",
        model_class=RiskAssessment,
    )

    assert result.level == "low"
    assert backend.was_called_as_provider is False
