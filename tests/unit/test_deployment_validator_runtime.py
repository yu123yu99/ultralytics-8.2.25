from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from yolov8.utils.deployment_validator import DeploymentValidator


def _model_file(tmp_path, suffix=".pt"):
    model = tmp_path / f"model{suffix}"
    model.write_bytes(b"x" * (128 * 1024))
    return model


def _preflight_config(minimum=0.1, maximum=1000.0):
    return {
        "deployment": {
            "preflight": {
                "min_model_size_mb": minimum,
                "max_model_size_mb": maximum,
            }
        }
    }


def test_unknown_platform_is_warning_instead_of_false_pass(tmp_path):
    model = _model_file(tmp_path)
    with patch("ultralytics.YOLO", return_value=SimpleNamespace(model=None)):
        result = DeploymentValidator().validate_for_deployment(
            str(model),
            target_platform="mystery",
        )

    platform = next(check for check in result.checks if check.name == "平台兼容性")
    assert platform.status == "warning"
    assert "未知目标平台" in platform.message
    assert result.overall_status == "warning"


def test_platform_name_is_normalized_and_checked(tmp_path):
    model = _model_file(tmp_path, ".onnx")
    with patch("ultralytics.YOLO", return_value=SimpleNamespace(model=None)):
        result = DeploymentValidator().validate_for_deployment(
            str(model),
            target_platform=" CPU ",
        )

    platform = next(check for check in result.checks if check.name == "平台兼容性")
    assert platform.status == "pass"


def test_empty_and_invalid_deployment_configs_are_validated(tmp_path):
    model = _model_file(tmp_path)
    with patch("ultralytics.YOLO", return_value=SimpleNamespace(model=None)):
        empty = DeploymentValidator().validate_for_deployment(
            str(model),
            config={},
        )
        invalid = DeploymentValidator().validate_for_deployment(
            str(model),
            config=["not", "a", "mapping"],
        )

    assert {"缺少配置项: model_path", "缺少配置项: device"}.issubset(
        set(empty.warnings)
    )
    assert "部署配置必须是键值映射" in invalid.warnings


def test_openvino_directory_is_sized_and_recognized(tmp_path):
    model = tmp_path / "model_openvino_model"
    model.mkdir()
    (model / "model.xml").write_text("<net />", encoding="utf-8")
    (model / "model.bin").write_bytes(b"weights")
    validator = DeploymentValidator(
        config_manager=_preflight_config(minimum=0.000001, maximum=10)
    )

    with patch("ultralytics.YOLO", return_value=SimpleNamespace(model=None)):
        result = validator.validate_for_deployment(
            str(model),
            target_platform="edge",
        )

    format_check = next(check for check in result.checks if check.name == "模型格式")
    platform_check = next(
        check for check in result.checks if check.name == "平台兼容性"
    )
    assert format_check.status == "pass"
    assert ".openvino" in format_check.message
    assert platform_check.status == "pass"
    assert result.overall_status == "ready"


def test_empty_directory_returns_structured_not_ready_result(tmp_path):
    model = tmp_path / "empty_openvino_model"
    model.mkdir()

    result = DeploymentValidator().validate_for_deployment(str(model))

    assert result.overall_status == "not_ready"
    assert result.critical_issues
    assert "模型目录为空" in result.critical_issues[0]


def test_parameter_introspection_failure_does_not_negate_successful_load(tmp_path):
    model = _model_file(tmp_path)

    class BrokenModel:
        def parameters(self):
            raise RuntimeError("parameters unavailable")

    with patch(
        "ultralytics.YOLO",
        return_value=SimpleNamespace(model=BrokenModel()),
    ):
        result = DeploymentValidator().validate_for_deployment(str(model))

    load_check = next(check for check in result.checks if check.name == "模型可加载性")
    parameter_check = next(
        check for check in result.checks if check.name == "模型参数数量"
    )
    assert load_check.status == "pass"
    assert parameter_check.status == "warning"
    assert result.critical_issues == []


def test_unknown_format_and_incompatible_platform_are_warnings(tmp_path):
    model = _model_file(tmp_path, ".blob")
    with patch("ultralytics.YOLO", return_value=SimpleNamespace(model=None)):
        result = DeploymentValidator().validate_for_deployment(
            str(model),
            target_platform="edge",
            config={"model_path": str(model), "device": "cpu"},
        )

    format_check = next(check for check in result.checks if check.name == "模型格式")
    platform_check = next(
        check for check in result.checks if check.name == "平台兼容性"
    )
    assert format_check.status == "warning"
    assert platform_check.status == "warning"
    assert not any("缺少配置项" in warning for warning in result.warnings)
    assert any("量化模型" in item for item in result.recommendations)


def test_generic_directory_is_reported_without_crashing(tmp_path):
    model = tmp_path / "generic_backend"
    model.mkdir()
    (model / "weights.bin").write_bytes(b"weights")
    validator = DeploymentValidator(
        config_manager=_preflight_config(minimum=0.000001, maximum=10)
    )

    with patch("ultralytics.YOLO", return_value=SimpleNamespace(model=None)):
        result = validator.validate_for_deployment(str(model), "mobile")

    format_check = next(check for check in result.checks if check.name == "模型格式")
    assert format_check.status == "warning"
    assert ".directory" in format_check.message
    assert any("TFLite" in item for item in result.recommendations)


def test_model_load_failure_is_critical_and_generates_fix_recommendation(tmp_path):
    model = _model_file(tmp_path)
    with patch("ultralytics.YOLO", side_effect=RuntimeError("corrupt model")):
        result = DeploymentValidator().validate_for_deployment(str(model))

    assert result.overall_status == "not_ready"
    assert any("corrupt model" in issue for issue in result.critical_issues)
    assert "修复所有失败的检查项后再部署" in result.recommendations


def test_large_model_threshold_generates_compression_recommendation(tmp_path):
    model = _model_file(tmp_path)
    validator = DeploymentValidator(
        config_manager=_preflight_config(minimum=0.01, maximum=0.1)
    )
    with patch("ultralytics.YOLO", return_value=SimpleNamespace(model=None)):
        result = validator.validate_for_deployment(str(model))

    assert any("文件较大" in warning for warning in result.warnings)
    assert "考虑使用模型压缩技术减小模型大小" in result.recommendations


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        (0, 1000),
        (float("nan"), 1000),
        (1000, 1000),
        (1001, 1000),
        (True, 1000),
    ],
)
def test_invalid_preflight_thresholds_return_structured_failure(
    tmp_path,
    minimum,
    maximum,
):
    model = _model_file(tmp_path)
    validator = DeploymentValidator(
        config_manager=_preflight_config(minimum, maximum)
    )

    result = validator.validate_for_deployment(str(model))

    assert result.overall_status == "not_ready"
    assert any("模型产物不可用" in issue for issue in result.critical_issues)


def test_validation_report_uses_console_safe_status_markers(tmp_path):
    model = _model_file(tmp_path)
    with patch("ultralytics.YOLO", return_value=SimpleNamespace(model=None)):
        result = DeploymentValidator().validate_for_deployment(str(model))

    report = DeploymentValidator().generate_validation_report(result)

    assert "[READY]" in report
    assert not {"✅", "⚠️", "❌", "💡"}.intersection(report)


def test_validation_report_writes_all_sections_and_factory_returns_validator(
    tmp_path,
):
    from yolov8.utils.deployment_validator import (
        DeploymentValidationResult,
        ValidationCheck,
        create_deployment_validator,
    )

    result = DeploymentValidationResult(
        model_path="model.pt",
        checks=[
            ValidationCheck("load", "fail", "broken", "critical"),
            ValidationCheck("size", "warning", "large", "medium"),
        ],
        overall_status="not_ready",
        critical_issues=["broken"],
        warnings=["large"],
        recommendations=["fix it"],
    )
    output = tmp_path / "reports" / "deployment.txt"
    validator = create_deployment_validator()

    report = validator.generate_validation_report(result, str(output))

    assert isinstance(validator, DeploymentValidator)
    assert output.read_text(encoding="utf-8") == report
    assert "[FAIL] broken" in report
    assert "[WARNING] large" in report
    assert "[RECOMMENDATION] fix it" in report


def test_validator_uses_runtime_and_releases_after_introspection(tmp_path):
    model = _model_file(tmp_path)

    class Parameter:
        @staticmethod
        def numel():
            return 7

    class TorchModel:
        @staticmethod
        def parameters():
            return [Parameter()]

    class Runtime:
        def __init__(self):
            self.model = SimpleNamespace(model=TorchModel())
            self.loaded = []
            self.closed = False

        def load(self, path):
            self.loaded.append(path)

        def close(self):
            self.closed = True

    runtime = Runtime()
    validator = DeploymentValidator(
        runtime_factory=lambda _config: runtime,
    )

    result = validator.validate_for_deployment(str(model))

    assert runtime.loaded == [str(model)]
    assert runtime.closed is True
    assert any(
        check.name == "模型参数数量" and "7" in check.message
        for check in result.checks
    )


def test_validator_releases_runtime_after_load_failure(tmp_path):
    model = _model_file(tmp_path)

    class Runtime:
        def __init__(self):
            self.released = False

        def load(self, _path):
            raise RuntimeError("injected load failure")

        def release(self):
            self.released = True

    runtime = Runtime()
    result = DeploymentValidator(
        runtime_factory=lambda _config: runtime,
    ).validate_for_deployment(str(model))

    assert runtime.released is True
    assert result.overall_status == "not_ready"
    assert any("injected load failure" in issue for issue in result.critical_issues)
